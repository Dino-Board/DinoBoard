import json
import random
from pathlib import Path

import dinoboard_engine as eng
from training.model import (
    create_model_from_config,
    create_belief_model_from_config,
    export_onnx,
    export_belief_onnx,
)


def test_brass_metadata_and_layout():
    meta = eng.game_metadata("brass")
    assert meta["num_players"] == 2
    assert meta["action_space"] == 128
    assert meta["has_belief_extractor"] is True
    assert meta["belief_feature_dim"] == 530
    assert meta["belief_logit_count"] == 40
    assert meta["belief_sequence_layout"]["classes"] == 40
    assert meta["belief_sequence_layout"]["segments"] == 1
    assert meta["score_breakdown_categories"] == 5

    tl = meta["token_layout"]
    assert tl["variable_tokens"] is True
    assert tl["token_dim"] == 48
    assert tl["graph_sparse_mask"] is True
    assert tl["global_token_types"] == 3
    assert tl["relation_key_column"] == 44
    assert tl["relation_link_column"] == 45
    assert tl["relation_link_count"] == 3
    assert tl["relation_max_id"] == 34

    assert "brass" in eng.available_games()


def test_brass_random_and_heuristic_rollouts():
    for seed in range(20):
        s = eng.GameSession("brass", 100 + seed)
        rng = random.Random(seed)
        steps = 0
        while not s.is_terminal:
            leg = s.get_legal_actions()
            assert len(leg) > 0, f"Deadlock at seed={seed}, step={steps}, state={s.get_state_dict()}"
            s.apply_action(rng.choice(leg))
            steps += 1
            assert steps < 2500, f"Infinite loop at seed={seed}"
        st = s.get_state_dict()
        assert st["era"] == 1
        assert st["is_terminal"] is True
        assert st["winner"] in (0, 1, -1)

    rule_vps = []
    for seed in range(10):
        s = eng.GameSession("brass", 500 + seed)
        steps = 0
        while not s.is_terminal:
            res = s.get_heuristic_action("rule_v1", 0.0)
            s.apply_action(int(res["action"]))
            steps += 1
            assert steps < 2500
        st = s.get_state_dict()
        rule_vps.extend(st["scores"])
    avg_vp = sum(rule_vps) / len(rule_vps)
    print(f"\n[Brass rule_v1 self-play 10 games] mean VP = {avg_vp:.1f}, min={min(rule_vps)}, max={max(rule_vps)}")
    assert avg_vp > 55.0, f"rule_v1 mean VP unexpectedly low: {avg_vp}"


def test_brass_pv_and_belief_onnx_roundtrip(tmp_path: Path):
    meta = eng.game_metadata("brass")
    cfg = json.loads((Path(__file__).resolve().parents[2] / "games/brass/config/train.json").read_text())
    bcfg = json.loads((Path(__file__).resolve().parents[2] / "games/brass/config/belief.json").read_text())

    pv = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    ).eval()
    pv_onnx = tmp_path / "brass_pv.onnx"
    export_onnx(pv, pv_onnx, 0)

    bm = create_belief_model_from_config(
        bcfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()
    belief_onnx = tmp_path / "brass_belief.onnx"
    export_belief_onnx(bm, belief_onnx, meta["belief_feature_dim"])

    out = eng.run_selfplay_episode(
        "brass",
        seed=42,
        model_path=str(pv_onnx),
        simulations=16,
        world_cap=4,
        c_puct=1.5,
        temperature=1.0,
        belief_model_path=str(belief_onnx),
    )
    assert len(out["samples"]) > 40
    assert len(out.get("belief_samples", [])) > 10
    print(
        f"\n[Brass PV + AR-Belief ONNX selfplay 1 ep] "
        f"pv_samples={len(out['samples'])}, belief_samples={len(out['belief_samples'])}"
    )
