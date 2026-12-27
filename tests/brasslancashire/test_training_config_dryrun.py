from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "platform") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "platform"))

import dinoboard_engine as eng
from training.config import (
    parse_algorithm,
    parse_compact_replay,
    parse_klent_q_warmstart,
    parse_midgame_start,
    parse_opening_exploration,
    parse_replay_schedule,
    parse_selfplay_search,
)
from training.klent import KlentQHead, parse_klent_config
from training.cpo import CpoFollowerHeads
from training.mcts_profile import apply_profile_overrides, resolve_profile
from training.model import (
    AuxHead,
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
    validate_belief_config,
)
from training.optimizer import MuonAdamW, build_optimizer, parse_optimizer_config
from training.pipeline import pad_token_rows
from training.search_schema import validate_search_dict

CFG_DIR = REPO_ROOT / "games" / "brasslancashire" / "config"
MODEL_DIR = REPO_ROOT / "games" / "brasslancashire" / "model"


def _load_json(name: str) -> dict:
    return json.loads((CFG_DIR / name).read_text(encoding="utf-8"))


def test_all_brasslancashire_training_and_belief_configs_valid():
    game_cfg = _load_json("game.json")
    belief_cfg = _load_json("belief.json")
    online_cfg = _load_json("online_search.json")
    heur_cfg = _load_json("heuristic.json")
    max_plies = int(game_cfg["max_game_plies"])

    assert set(game_cfg["variants"]) == {
        "brasslancashire", "brasslancashire_2p", "brasslancashire_3p", "brasslancashire_4p"
    }
    validate_belief_config(belief_cfg)
    assert "temperature" not in belief_cfg

    for prof_name, prof in online_cfg["profiles"].items():
        if prof["search"]:
            validate_search_dict(prof["search"], where=prof_name, require_algorithm=True, for_selfplay=False)

    # Validate all four train configs.
    loaded_train_cfgs: dict[str, dict] = {}
    for fname in ("train_klent.json", "train_puct_warmstart.json", "train_puct800_finetune.json", "train.json"):
        cfg = _load_json(fname)
        loaded_train_cfgs[fname] = cfg
        assert "belief" not in cfg, f"{fname} must not retain top-level 'belief'"
        assert cfg["network"].get("value_pool") == "type_pool", f"{fname} must keep value_pool='type_pool'"
        tcfg = cfg["training"]
        algo = parse_algorithm(tcfg)
        parse_opening_exploration(tcfg, max_plies)
        mid_cfg = parse_midgame_start(tcfg, max_plies)
        assert mid_cfg is not None, f"{fname} must configure midgame_start"
        assert mid_cfg["min_plies"] == 30, f"{fname} midgame_start.min_plies expected 30, got {mid_cfg['min_plies']}"
        assert 240 <= mid_cfg["max_plies"] < max_plies, (
            f"{fname} midgame_start.max_plies={mid_cfg['max_plies']} must satisfy 240 <= max_plies < {max_plies}"
        )
        parse_compact_replay(tcfg)
        parse_optimizer_config(tcfg)
        parse_selfplay_search(tcfg)
        assert cfg["heuristic_guidance"]["name"] in heur_cfg["named"]

        if algo == "klent":
            kcfg = parse_klent_config(tcfg)
            assert kcfg is not None and kcfg.cpo is not None
            assert 1.0 not in kcfg.cpo.follower_scales()
            parse_replay_schedule(tcfg, require_pv=False, require_belief=True)
            assert "score_breakdown_head" not in tcfg
            ep = apply_profile_overrides("brasslancashire", resolve_profile("brasslancashire", "eval"), tcfg["mcts_eval_overrides"])
            assert ep.simulations == 3000 and ep.world_cap == 64 and ep.search == {}
        else:
            parse_replay_schedule(tcfg, require_pv=True, require_belief=True)
            assert int(tcfg["replay_buffer_size"]) >= 100
            if fname == "train.json":
                assert float(tcfg["target_replay_ratio"]) < 1.0
                sp = resolve_profile("brasslancashire", "selfplay")
                assert sp.search == {}
            else:
                sp = apply_profile_overrides(
                    "brasslancashire",
                    resolve_profile("brasslancashire", "selfplay"),
                    tcfg["mcts_selfplay_overrides"],
                )
                assert sp.search == {}
            if fname == "train_puct_warmstart.json":
                assert parse_klent_q_warmstart(tcfg) is not None

    # Enforce 5:1 KLENT -> pure PUCT-800 finetune step schedule and forbid gumbel in finetune.
    klent_tcfg = loaded_train_cfgs["train_klent.json"]["training"]
    ft_cfg = loaded_train_cfgs["train_puct800_finetune.json"]
    ft_tcfg = ft_cfg["training"]
    klent_steps = int(klent_tcfg["steps"])
    ft_steps = int(ft_tcfg["steps"])
    assert klent_steps == 8000
    assert ft_steps == 9600
    assert klent_steps == 5 * (ft_steps - klent_steps)
    assert ft_tcfg["algorithm"] == "alphazero"
    assert ft_tcfg["lr_schedule"]["start_step"] == klent_steps
    assert ft_tcfg["lr_schedule"]["end_step"] == ft_steps
    assert int(ft_tcfg["mcts_selfplay_overrides"]["simulations"]) == 800
    assert ft_tcfg["mcts_selfplay_overrides"]["search"] == {}
    assert "gumbel" not in json.dumps(ft_cfg).lower()


def test_onnx_fp32_and_fp16_artifacts_present_and_fresh():
    expected = [
        "brasslancashire_2p.onnx",
        "brasslancashire_3p.onnx",
        "brasslancashire_4p.onnx",
        "brasslancashire_belief_2p.onnx",
        "brasslancashire_belief_3p.onnx",
        "brasslancashire_belief_4p.onnx",
    ]
    if MODEL_DIR.exists():
        assert not list(MODEL_DIR.rglob("*.bak"))
    if not (MODEL_DIR / "brasslancashire_2p.onnx").is_file():
        pytest.skip("no trained brasslancashire models deployed yet")
    for name in expected:
        fp32 = MODEL_DIR / name
        fp16 = MODEL_DIR / "fp16" / name
        assert fp32.is_file() and fp32.stat().st_size > 0
        assert fp16.is_file() and fp16.stat().st_size > 0
        assert fp16.stat().st_mtime >= fp32.stat().st_mtime


@pytest.mark.parametrize(
    ("variant", "model_name", "belief_name"),
    [
        ("brasslancashire", "brasslancashire_2p.onnx", "brasslancashire_belief_2p.onnx"),
        ("brasslancashire_3p", "brasslancashire_3p.onnx", "brasslancashire_belief_3p.onnx"),
        ("brasslancashire_4p", "brasslancashire_4p.onnx", "brasslancashire_belief_4p.onnx"),
    ],
)
def test_cpo_klent_and_belief_dryrun_and_onnx_session(
    variant: str, model_name: str, belief_name: str, tmp_path: Path
):
    torch.manual_seed(1234)
    train_cfg = _load_json("train_klent.json")
    belief_cfg = _load_json("belief.json")
    tcfg = train_cfg["training"]
    kcfg = parse_klent_config(tcfg)
    assert kcfg is not None and kcfg.cpo is not None

    meta = eng.game_metadata(variant)
    num_players = int(meta["num_players"])
    action_space = int(meta["action_space"])
    token_dim = int(meta["token_layout"]["token_dim"])

    sess = eng.GameSession(variant, 42)
    raw0 = sess._encode(0)
    f0 = raw0["features"] if isinstance(raw0, dict) else raw0
    legal0 = sess.get_legal_actions()
    sess.apply_action(legal0[0])
    raw1 = sess._encode(sess.current_player)
    f1 = raw1["features"] if isinstance(raw1, dict) else raw1
    batch_np = pad_token_rows([f0, f1], token_dim)
    x = torch.from_numpy(batch_np)

    pv = create_model_from_config(
        train_cfg["network"],
        input_dim=meta["feature_dim"],
        policy_dim=action_space,
        num_players=num_players,
        token_layout=meta["token_layout"],
    )
    q_head = KlentQHead(pv, action_space, zero_init=kcfg.zero_init_q)
    cpo_heads = CpoFollowerHeads(
        pv,
        num_followers=kcfg.cpo.num_followers,
        action_space=action_space,
        num_players=num_players,
        with_q_heads=True,
        zero_init_q=kcfg.zero_init_q,
        init_noise_std=kcfg.cpo.init_noise_std,
        leader_q_head=q_head,
    )
    score_head = AuxHead(pv.embedding_dim, num_players)
    opt = build_optimizer(
        pv,
        {"score_head": score_head, "klent_q_head": q_head, "cpo_heads": cpo_heads},
        float(tcfg["learning_rate"]),
        float(tcfg["weight_decay"]),
        None,
        parse_optimizer_config(tcfg),
    )
    assert isinstance(opt, MuonAdamW)

    pv.train()
    q_head.train()
    cpo_heads.train()
    score_head.train()

    logits, val, emb, q_vals = q_head.forward_all(pv, x)
    _, _, f_logits, f_q = cpo_heads.forward_single_follower_klent(pv, x, 0)
    scores = score_head(emb)
    assert logits.shape == (2, action_space)
    assert val.shape == (2, num_players)
    assert q_vals.shape == (2, action_space)
    assert f_logits.shape == (2, action_space)
    assert f_q.shape == (2, action_space)
    assert scores.shape == (2, num_players)

    loss = (
        F.cross_entropy(logits, torch.tensor([legal0[0], legal0[0]]))
        + F.mse_loss(val, torch.zeros_like(val))
        + F.mse_loss(q_vals[:, legal0[0]], torch.ones(2))
        + F.mse_loss(f_logits, logits.detach())
        + F.mse_loss(f_q, q_vals.detach())
        + 0.5 * F.mse_loss(scores, torch.zeros_like(scores))
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)

    # Belief network 1-step forward + backward.
    bnet = create_belief_model_from_config(
        belief_cfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    )
    bfeat = torch.tensor(sess.belief_features(0), dtype=torch.float32).unsqueeze(0)
    prefix = torch.zeros((2, meta["belief_sequence_layout"]["prefix_dim"]), dtype=torch.float32)
    pos = torch.zeros((2,), dtype=torch.long)
    blogits = bnet(bfeat, prefix, pos)
    assert blogits.shape == (2, meta["belief_logit_count"])
    bloss = F.cross_entropy(blogits, torch.tensor([0, 1], dtype=torch.long))
    bnet.zero_grad(set_to_none=True)
    bloss.backward()
    assert torch.isfinite(bloss)

    # FP32 ONNX inference sanity check for both PV and Belief (shipped if deployed, else exported dry-run nets).
    pv_onnx_path = MODEL_DIR / model_name
    if not pv_onnx_path.is_file():
        pv_onnx_path = tmp_path / model_name
        pv.eval()
        export_onnx(pv, pv_onnx_path, 0)
    b_onnx_path = MODEL_DIR / belief_name
    if not b_onnx_path.is_file():
        b_onnx_path = tmp_path / belief_name
        bnet.eval()
        export_belief_onnx(bnet, b_onnx_path, meta["belief_feature_dim"])

    pv_ort = ort.InferenceSession(str(pv_onnx_path), providers=["CPUExecutionProvider"])
    pv_out = pv_ort.run(None, {pv_ort.get_inputs()[0].name: batch_np})
    assert pv_out[0].shape == (2, action_space) and np.all(np.isfinite(pv_out[0]))
    assert pv_out[1].shape == (2, num_players) and np.all(np.isfinite(pv_out[1]))

    b_ort = ort.InferenceSession(str(b_onnx_path), providers=["CPUExecutionProvider"])
    b_out = b_ort.run(None, {
        "features": bfeat.numpy(),
        "prefix": prefix.numpy(),
    })
    assert b_out[0].shape == (2, meta["belief_logit_count"]) and np.all(np.isfinite(b_out[0]))
