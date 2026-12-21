#!/usr/bin/env python3
"""Phase 5 tests: GM-calibrated C++ WingspanRuleHeuristic (rule_v1) + Tier-III CPO-KLENT configs."""

from __future__ import annotations

import json
from pathlib import Path

import dinoboard_engine as eng
import pytest
import torch

from training.mcts_profile import apply_profile_overrides, max_game_plies, resolve_profile
from training.cpo import CpoFollowerHeads, FusedKlentCpoSelfplayWrapper
from training.config import (
    parse_algorithm,
    parse_compact_replay,
    parse_midgame_start,
    parse_opening_exploration,
    parse_selfplay_search,
)
from training.klent import KlentQHead, parse_klent_config
from training.model import create_belief_model_from_config, create_model_from_config, validate_belief_config
from training.opponent_pool import parse_pool_config

ROOT = Path(__file__).resolve().parents[2]
CFG_DIR = ROOT / "games" / "wingspan" / "config"


def _play_match(game_id: str, p0_heur: str, p1_heur: str, num_games: int, seed_base: int = 1000):
    wins = [0, 0]
    draws = 0
    scores_sum = [0.0, 0.0]
    names = [p0_heur, p1_heur]
    for i in range(num_games):
        sess = eng.GameSession(game_id, seed_base + i)
        while not sess.is_terminal:
            cp = sess.current_player
            act = sess.get_heuristic_action(names[cp], 0.0)["action"]
            sess.apply_action(act)
            assert sess.step_count <= 320, f"Exceeded max_game_plies=320 at seed {seed_base + i}"
        fvp = sess.get_state_dict()["final_vp"]
        scores_sum[0] += float(fvp[0])
        scores_sum[1] += float(fvp[1])
        w = sess.winner
        if w == 0:
            wins[0] += 1
        elif w == 1:
            wins[1] += 1
        else:
            draws += 1
    return wins, draws, [s / num_games for s in scores_sum]


def test_rule_v1_registered_and_crushes_random():
    for gid in ("wingspan", "wingspan_bga", "wingspan_full180"):
        s1 = eng.GameSession(gid, 42)
        s2 = eng.GameSession(gid, 42)
        assert s1.get_heuristic_action("rule_v1", 0.0) == s2.get_heuristic_action("rule_v1", 0.0)

    # 1. Fixed BGA default ("wingspan_bga", Green Goal Board): >=59/60 wins and >=70.0 mean VP.
    wb0, _, sb0 = _play_match("wingspan_bga", "rule_v1", "random", 30, seed_base=5000)
    wb1, _, sb1 = _play_match("wingspan_bga", "random", "rule_v1", 30, seed_base=6000)
    bga_wins = wb0[0] + wb1[1]
    bga_vp = 0.5 * (sb0[0] + sb1[1])
    bga_rand_vp = 0.5 * (sb0[1] + sb1[0])
    assert bga_wins >= 59, f"Expected >=98% win rate (59/60) on wingspan_bga, got {bga_wins}/60"
    assert bga_vp >= 70.0, f"Expected wingspan_bga rule_v1 mean VP >= 70, got {bga_vp:.2f} (random={bga_rand_vp:.2f})"

    # 2. 24-option domain-randomized "wingspan" (includes Blue Goal Board min(5, count) cap): >=59/60 wins & >=67.5 VP.
    w0, _, s0 = _play_match("wingspan", "rule_v1", "random", 30, seed_base=5000)
    w1, _, s1 = _play_match("wingspan", "random", "rule_v1", 30, seed_base=6000)
    rule_wins = w0[0] + w1[1]
    rule_vp = 0.5 * (s0[0] + s1[1])
    rand_vp = 0.5 * (s0[1] + s1[0])
    assert rule_wins >= 59, f"Expected >=98% win rate (59/60), got {rule_wins}/60"
    if rule_vp > 0:
        assert rule_vp >= 67.5, f"Expected 24-opt rule_v1 mean VP >= 67.5, got {rule_vp:.2f} (random={rand_vp:.2f})"


def test_wingspan_configs_schema_and_warmstart_transfer():
    game_cfg = json.loads((CFG_DIR / "game.json").read_text())
    heur_cfg = json.loads((CFG_DIR / "heuristic.json").read_text())
    belief_cfg = json.loads((CFG_DIR / "belief.json").read_text())
    klent_full = json.loads((CFG_DIR / "train_klent.json").read_text())
    warm_full = json.loads((CFG_DIR / "train.json").read_text())

    assert game_cfg["max_game_plies"] == 320
    assert heur_cfg["selectors"]["eval_vs_heuristic"]["name"] == "rule_v1"
    assert "rule_v1" in heur_cfg["named"]

    t_kl = klent_full["training"]
    assert parse_algorithm(t_kl) == "klent"
    kl_cfg = parse_klent_config(t_kl)
    assert kl_cfg is not None and kl_cfg.cpo is not None
    assert kl_cfg.cpo.num_followers == 3
    assert kl_cfg.cpo.ess_target == pytest.approx(0.88)
    assert kl_cfg.cpo.follower_scales() == pytest.approx([0.5, 1.35, 2.2])

    g_max = max_game_plies("wingspan")
    assert parse_opening_exploration(t_kl, g_max) is not None
    assert parse_midgame_start(t_kl, g_max) is not None
    max_dist = t_kl["selfplay_concurrency"]["opponent_pool_max_distinct"]
    pool_cfg = parse_pool_config(t_kl, max_dist)
    assert pool_cfg is not None and pool_cfg.target_score == pytest.approx(0.55)
    assert t_kl["selfplay_concurrency"]["evaluator"]["batch_size"] == 2048
    assert t_kl["selfplay_concurrency"]["opponent_pool_max_distinct"] == 4

    eval_prof = apply_profile_overrides("wingspan", resolve_profile("wingspan", "eval"), t_kl["mcts_eval_overrides"])
    assert eval_prof.simulations == 1000 and eval_prof.world_cap == 32

    t_wm = warm_full["training"]
    assert parse_algorithm(t_wm) == "alphazero"
    assert parse_compact_replay(t_wm) is not None
    assert warm_full["mcts"]["selfplay"]["simulations"] == 192
    assert warm_full["heuristic_guidance"]["name"] == "rule_v1"

    # Verify exact state_dict transfer from train.json warmstart -> train_klent.json + fused CPO wrapper
    meta = eng.game_metadata("wingspan")
    tl = meta["token_layout"]
    net_warm = create_model_from_config(
        warm_full["network"], input_dim=0, policy_dim=283, num_players=2, token_layout=tl
    )
    net_klent = create_model_from_config(
        klent_full["network"], input_dim=0, policy_dim=283, num_players=2, token_layout=tl
    )
    net_klent.load_state_dict(net_warm.state_dict(), strict=True)

    q_head = KlentQHead(net_klent, 283, zero_init=kl_cfg.zero_init_q)
    cpo_heads = CpoFollowerHeads(
        net_klent,
        num_followers=kl_cfg.cpo.num_followers,
        action_space=283,
        num_players=2,
        with_q_heads=True,
        zero_init_q=kl_cfg.zero_init_q,
        init_noise_std=kl_cfg.cpo.init_noise_std,
    )
    fused = FusedKlentCpoSelfplayWrapper(
        net_klent, q_head, cpo_heads, kl_cfg.alpha, kl_cfg.beta, kl_cfg.cpo.kl_to_leader, kl_cfg.cpo.follower_scales()
    )
    assert fused.num_heads == 4
    enc = eng.GameSession("wingspan", 42)._encode(0)["features"]
    tok = torch.tensor(enc, dtype=torch.float32).view(1, -1, 96)
    logits, vals = fused(tok)
    assert logits.shape == (1, 4 * 283) and vals.shape == (1, 2)

    # Verify belief.json AutoregressiveTransformerBeliefNet instantiation & forward
    validate_belief_config(belief_cfg)
    b_net = create_belief_model_from_config(
        belief_cfg, input_dim=2048, output_dim=26, sequence_layout=meta["belief_sequence_layout"]
    )
    b_out = b_net(torch.zeros((2, 2048)), torch.zeros((2, 53)), torch.tensor([0, 1], dtype=torch.long))
    assert b_out.shape == (2, 26)


def test_wingspan_deployed_models_mcts_profiles_and_gumbel_session():
    mcts_cfg = json.loads((CFG_DIR / "mcts.json").read_text())
    assert mcts_cfg["simulations"] == 54000
    assert mcts_cfg["world_cap"] == 256
    assert mcts_cfg["search"]["algorithm"] == "gumbel"
    assert mcts_cfg["search"]["gumbel_batch_slices"] is True
    assert mcts_cfg["search"]["gumbel_c_scale"] == pytest.approx(1.0)
    assert mcts_cfg["search"]["gumbel_num_considered"] == 16
    assert mcts_cfg["search"]["gumbel_noise"] is False
    assert "turn_dag_share" not in mcts_cfg["search"]

    for prof_name in ("selfplay", "eval", "web_expert", "web_casual", "analysis"):
        p = resolve_profile("wingspan", prof_name)
        if prof_name in ("web_expert", "web_casual"):
            assert p.search["algorithm"] == "gumbel"
        else:
            assert p.search == {}

    mdir = ROOT / "games" / "wingspan" / "model"
    assert not list(mdir.rglob("*.bak*"))
    for fname in ("wingspan_2p.onnx", "wingspan_belief_2p.onnx"):
        fp32 = mdir / fname
        fp16 = mdir / "fp16" / fname
        assert fp32.exists() and fp16.exists()
        assert fp16.stat().st_mtime >= fp32.stat().st_mtime

    gs = eng.GameSession(
        "wingspan",
        seed=42,
        model_path=str(mdir / "wingspan_2p.onnx"),
        belief_model_path=str(mdir / "wingspan_belief_2p.onnx"),
    )
    for _ in range(2):
        res = gs.get_ai_action(
            simulations=64,
            world_cap=16,
            c_puct=mcts_cfg["c_puct"],
            fpu_reduction=mcts_cfg["fpu_reduction"],
            temperature=mcts_cfg["temperature"],
            opponent_selection=mcts_cfg["opponent_selection"],
            time_limit_ms=0.0,
            leaf_batch_size=64,
            search=mcts_cfg["search"],
        )
        assert res["action"] in gs.get_legal_actions()
        gs.apply_action(res["action"])
