"""Differential parity (1,050 games) & battle bridge tests vs DeepStruggle."""

from __future__ import annotations

import json
import random
from pathlib import Path

import dinoboard_engine as eng
from games.twilightstruggle.bridge.deepstruggle_bridge import (
    MT19937_64,
    DinoBoardTSAgent,
    assert_engine_sync,
    ensure_deepstruggle_on_path,
    run_paired_arena,
)
from training.model import (
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)


def _run_sync_rollout(seed: int, mode: str, ts: object) -> tuple[int, int, str]:
    """Run one full game in both engines and assert 0 divergences at every ply."""
    gs = eng.GameSession("twilightstruggle", seed)
    ds = ts.GameState()
    ts.Engine.init_game(ds, seed)
    ts.Engine.auto_advance_step(ds)
    ds.rng_state = 0
    step_rng = MT19937_64(seed)
    py_rng = random.Random(seed ^ 0x5A5A5A5A)

    plies = 0
    while not gs.is_terminal:
        assert_engine_sync(gs, ds, ts, seed=seed, ply=plies, check_countries=True)
        cp = int(gs.current_player)
        if mode == "random":
            action = py_rng.choice(gs.get_legal_actions())
        elif mode == "heuristic":
            action = int(gs.get_heuristic_action("rule_v1", 0.25)["action"])
        elif mode == "mixed":
            if (cp == 0 and (seed % 2 == 0)) or (cp == 1 and (seed % 2 == 1)):
                action = int(gs.get_heuristic_action("rule_v1", 0.15)["action"])
            else:
                action = py_rng.choice(gs.get_legal_actions())
        else:
            raise ValueError(mode)

        gs.apply_action(action)
        ds.rng_state = step_rng()
        ts.Engine.step_flat(ds, action, True, False, False)
        ds.rng_state = 0
        plies += 1
        assert plies < 1500, f"Runaway game at seed={seed}"

    assert_engine_sync(gs, ds, ts, seed=seed, ply=plies, check_countries=True)
    st = gs.get_state_dict()
    phase_tag = "late" if int(st["turn"]) >= 8 else ("mid" if int(st["turn"]) >= 4 else "early")
    return plies, int(st["turn"]), phase_tag


def test_1000_games_zero_divergence_against_deepstruggle():
    """Verify 1,050 complete games across random, mixed, and heuristic play with 0 divergences."""
    ts, _ = ensure_deepstruggle_on_path()
    total_games = 0
    total_plies = 0
    max_turn_seen = 0
    phase_counts = {"early": 0, "mid": 0, "late": 0}

    # 550 random + 250 mixed + 250 heuristic = 1,050 complete games
    schedule = (
        [(10_000 + i, "random") for i in range(550)]
        + [(20_000 + i, "mixed") for i in range(250)]
        + [(30_000 + i, "heuristic") for i in range(250)]
    )
    for seed, mode in schedule:
        plies, turn, tag = _run_sync_rollout(seed, mode, ts)
        total_games += 1
        total_plies += plies
        max_turn_seen = max(max_turn_seen, turn)
        phase_counts[tag] += 1

    assert total_games == 1050
    assert max_turn_seen >= 10, f"Expected Turn 10 Late War coverage, max_turn={max_turn_seen}"
    assert phase_counts["mid"] > 0 and phase_counts["late"] > 0
    print(
        f"\n[Differential 1050] games={total_games}, total_plies={total_plies}, "
        f"divergences=0, max_turn={max_turn_seen}, eras={phase_counts}"
    )


def test_bridge_arena_vs_deepstruggle_bots_strict_info_barrier(tmp_path: Path):
    """Run paired A-B-B-A bridge matches + MCTS/Belief ONNX end-to-end check."""
    # 1. Verify strict info barrier on an observer agent
    gt = eng.GameSession("twilightstruggle", 777)
    dino = DinoBoardTSAgent.from_spec("heuristic:rule_v1")
    dino.reset(0, gt.extract_initial_observation(0), game_seed=777)
    assert dino.observer_session is not None
    gt_st = gt.get_state_dict()
    obs_st = dino.observer_session.get_state_dict()
    assert obs_st["p0_hand_visible"] == gt_st["p0_hand_visible"]
    assert obs_st["p1_hand_visible"] == []
    assert obs_st["unknown_hand_counts"] == [8, 8]
    dino2 = DinoBoardTSAgent.from_spec("heuristic:rule_v1", observer_seed_base=0x12345678)
    dino2.reset(0, gt.extract_initial_observation(0), game_seed=777)
    assert dino2.observer_session is not None
    assert (
        dino.observer_session.state_hash_for_perspective(0)
        == dino2.observer_session.state_hash_for_perspective(0)
    )

    # 2. Paired A-B-B-A matches: rule_v1 vs random, heuristic, strategic
    res_rand = run_paired_arena(4, 5000, "heuristic:rule_v1", "random", verify_sync=True)
    res_heur = run_paired_arena(4, 6000, "heuristic:rule_v1", "heuristic", verify_sync=True)
    res_strat = run_paired_arena(4, 7000, "heuristic:rule_v1", "strategic", verify_sync=True)
    assert res_rand["divergences"] == 0 and res_rand["dino_win_rate"] >= 0.75
    assert res_heur["divergences"] == 0
    assert res_strat["divergences"] == 0

    # 3. Export temporary dummy PV + Belief ONNX models and run 2 paired games (1 pair)
    meta = eng.game_metadata("twilightstruggle")
    cfg_dir = Path(__file__).resolve().parents[2] / "games" / "twilightstruggle" / "config"
    train_cfg = json.loads((cfg_dir / "train_12m_stage0_warmstart.json").read_text(encoding="utf-8"))
    belief_cfg = json.loads((cfg_dir / "belief.json").read_text(encoding="utf-8"))

    # Use lightweight layer dims for fast test export while preserving exact token/belief layout
    light_net_cfg = dict(train_cfg["network"])
    light_net_cfg.update({"d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128})
    pv = create_model_from_config(
        light_net_cfg,
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    ).eval()
    pv_onnx = tmp_path / "ts_dummy_pv.onnx"
    export_onnx(pv, pv_onnx, 0)

    light_belief_cfg = dict(belief_cfg)
    light_belief_cfg.update({"d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128, "head": [64]})
    bm = create_belief_model_from_config(
        light_belief_cfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()
    belief_onnx = tmp_path / "ts_dummy_belief.onnx"
    export_belief_onnx(bm, belief_onnx, meta["belief_feature_dim"])

    mcts_agent = DinoBoardTSAgent(
        mode="mcts",
        model_path=str(pv_onnx),
        belief_model_path=str(belief_onnx),
        simulations=16,
        time_limit_ms=0.0,
        world_cap=8,
        opponent_selection="mmd:0.20:4.0",
        leaf_batch_size=4,
    )
    res_mcts = run_paired_arena(1, 8000, mcts_agent, "heuristic", verify_sync=True)
    assert res_mcts["games"] == 2 and res_mcts["divergences"] == 0
    print(
        f"\n[Bridge Arena] vs random={res_rand['dino_wins']}/{res_rand['games']}, "
        f"vs heuristic={res_heur['dino_wins']}/{res_heur['games']}, "
        f"vs strategic={res_strat['dino_wins']}/{res_strat['games']}, "
        f"MCTS+Belief(16 sims) vs heuristic={res_mcts['dino_wins']}/{res_mcts['games']}"
    )
