"""Tests for carcassonne_rtok_v2 (graph-sparse transformer + type_pool + score_breakdown + exact_bag)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import dinoboard_engine as eng
from training.config import parse_selfplay_search
from training.mcts_profile import apply_profile_overrides, resolve_profile
from training.model import convert_onnx_fp16, create_model_from_config, export_onnx


NET_CFG_V2 = {
    "type": "token_transformer",
    "d_model": 192,
    "num_layers": 6,
    "num_heads": 6,
    "ffn_dim": 384,
    "attention": "fused",
    "relative_position_radius": 6,
    "anchor_embedding": False,
    "value_pool": "type_pool",
}


def test_rtok_v2_layout_and_token_reduction():
    meta_v1 = eng.game_metadata("carcassonne_rtok")
    meta_v2 = eng.game_metadata("carcassonne_rtok_v2")
    tl1 = meta_v1["token_layout"]
    tl2 = meta_v2["token_layout"]

    assert tl1["graph_sparse_mask"] is False
    assert tl1["global_token_types"] == 0
    assert tl1["num_token_types"] == 8
    assert tl1["token_dim"] == 126

    assert tl2["graph_sparse_mask"] is True
    assert tl2["global_token_types"] == 2
    assert tl2["num_token_types"] == 7
    assert tl2["token_dim"] == 127
    assert meta_v2["score_breakdown_categories"] == 4
    assert meta_v1["score_breakdown_categories"] == 4

    # Compare initial-state and mid-game token counts between v1 and v2.
    # Run identical deterministic rule-heuristic episodes on v1 and v2.
    tiny_v1 = create_model_from_config(
        {**NET_CFG_V2, "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96, "value_pool": "cls"},
        input_dim=0, policy_dim=meta_v1["action_space"],
        num_players=meta_v1["num_players"], token_layout=tl1,
    ).eval()
    tiny_v2 = create_model_from_config(
        {**NET_CFG_V2, "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96},
        input_dim=0, policy_dim=meta_v2["action_space"],
        num_players=meta_v2["num_players"], token_layout=tl2,
    ).eval()
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "v1.onnx"
        p2 = Path(td) / "v2.onnx"
        export_onnx(tiny_v1, p1, 0)
        export_onnx(tiny_v2, p2, 0)
        ep1 = eng.run_concurrent_selfplay_step(
            "carcassonne_rtok", [12345], str(p1), pool_paths=[],
            num_self_threads=1, num_pool_threads=0, simulations=20,
            heuristic_guidance_ratio=1.0, heuristic_selector="rule",
            max_game_plies=160, batch_size=16, max_queue_size=64, providers=["cpu"],
        )["episodes"][0]
        ep2 = eng.run_concurrent_selfplay_step(
            "carcassonne_rtok_v2", [12345], str(p2), pool_paths=[],
            num_self_threads=1, num_pool_threads=0, simulations=20,
            heuristic_guidance_ratio=1.0, heuristic_selector="rule",
            max_game_plies=160, batch_size=16, max_queue_size=64, providers=["cpu"],
        )["episodes"][0]
        avg_tok1 = np.mean([len(sm["features"]) // tl1["token_dim"] for sm in ep1["samples"]])
        avg_tok2 = np.mean([len(sm["features"]) // tl2["token_dim"] for sm in ep2["samples"]])
        max_tok1 = max(len(sm["features"]) // tl1["token_dim"] for sm in ep1["samples"])
        max_tok2 = max(len(sm["features"]) // tl2["token_dim"] for sm in ep2["samples"])
        print(f"Token counts: v1 avg={avg_tok1:.1f} max={max_tok1}, v2 avg={avg_tok2:.1f} max={max_tok2}")
        assert avg_tok2 < avg_tok1 - 25.0
        assert max_tok2 < max_tok1 - 50
        # Verify v2 emits ONLY token types 0..6 (no placed-tile token)
        all_types = set()
        for sm in ep2["samples"][::5]:
            arr = np.asarray(sm["features"], dtype=np.float32).reshape(-1, tl2["token_dim"])
            all_types.update(int(x) for x in arr[:, 3])
        assert all_types <= {0, 1, 2, 3, 4, 5, 6}
        assert {0, 1, 2} <= all_types
        # Verify relation key/link columns align with token_layout (rel_key=110, rel_link=111..126)
        rel_key = tl2["relation_key_column"]
        rel_link = tl2["relation_link_column"]
        assert rel_key == 110 and rel_link == 111
        mid_arr = np.asarray(ep2["samples"][20]["features"], dtype=np.float32).reshape(-1, tl2["token_dim"])
        reg_rows = mid_arr[mid_arr[:, 3] >= 3]
        fr_rows = mid_arr[mid_arr[:, 3] == 2]
        assert len(reg_rows) >= 3 and len(fr_rows) >= 3
        # Region tokens carry 1-based region ids in rel_key (NOT leaked into col 109)
        assert np.allclose(reg_rows[:, rel_key], np.arange(1, len(reg_rows) + 1, dtype=np.float32))
        assert np.all(reg_rows[:, rel_key - 1] == 0.0)
        # Frontier tokens have rel_key == 0 and valid region ids in rel_link..
        assert np.all(fr_rows[:, rel_key] == 0.0)
        assert np.any(fr_rows[:, rel_link] >= 1.0)


def test_score_breakdown_and_exact_bag_pure_terminal_z():
    meta = eng.game_metadata("carcassonne_rtok_v2")
    tiny_cfg = {**NET_CFG_V2, "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96}
    net = create_model_from_config(
        tiny_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "tiny.onnx"
        export_onnx(net, onnx_path, 0)
        out = eng.run_concurrent_selfplay_step(
            "carcassonne_rtok_v2",
            [101, 102, 103, 104],
            str(onnx_path),
            pool_paths=[],
            num_self_threads=2,
            num_pool_threads=0,
            simulations=50,
            world_cap=0,
            c_puct=1.6,
            temperature=0.0,
            dirichlet_alpha=0.0,
            dirichlet_epsilon=0.0,
            dirichlet_on_first_n_plies=0,
            max_game_plies=160,
            batch_size=32,
            batch_timeout_us=100,
            max_queue_size=256,
            intra_op_num_threads=1,
            num_inference_threads=1,
            providers=["cpu"],
            leaf_batch_size=16,
            search={
                "algorithm": "exact_bag",
                "exact_bag_tile_k": 4,
                "exact_bag_bag_k": 2,
                "exact_bag_meeple_k": 2,
                "exact_bag_deep_k": 1,
                "exact_bag_reply_k": 2,
            },
        )
        eps = out["episodes"]
        assert len(eps) == 4
        for ep in eps:
            fs = ep["final_scores"]
            bd = ep["final_score_breakdown"]
            assert len(fs) == 2 and len(bd) == 8
            assert abs(sum(bd[0:4]) - fs[0]) < 1e-4, f"p0 mismatch: {bd[0:4]} vs {fs[0]}"
            assert abs(sum(bd[4:8]) - fs[1]) < 1e-4, f"p1 mismatch: {bd[4:8]} vs {fs[1]}"
            samples = ep["samples"]
            assert len(samples) > 10
            term_z = ep["terminal_z_values"]
            for sm in samples:
                zv = sm["z_values"]
                assert np.allclose(zv, term_z, atol=1e-6), f"Must use pure terminal z, got {zv} vs {term_z}"
                assert abs(zv[0] + zv[1]) < 1e-5, f"Not zero-sum: {zv}"
                assert -1.0001 <= zv[0] <= 1.0001
                assert abs(sm["z"] - zv[sm["player"]]) < 1e-5
                assert sum(sm["policy_action_visits"]) > 0


def test_rtok_v2_rotation_symmetry_and_onnx_fp16():
    meta = eng.game_metadata("carcassonne_rtok_v2")
    tl = meta["token_layout"]
    torch.manual_seed(0)
    net = create_model_from_config(
        NET_CFG_V2, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=tl,
    ).eval()

    with tempfile.TemporaryDirectory() as td:
        fp32_path = Path(td) / "v2_fp32.onnx"
        fp16_path = Path(td) / "v2_fp16.onnx"
        export_onnx(net, fp32_path, 0)
        convert_onnx_fp16(fp32_path, fp16_path)

        # Generate real mid-game samples (both tile-place & meeple stages) via rule heuristic.
        ep = eng.run_concurrent_selfplay_step(
            "carcassonne_rtok_v2", [777], str(fp32_path), pool_paths=[],
            num_self_threads=1, num_pool_threads=0, simulations=20,
            heuristic_guidance_ratio=1.0, heuristic_selector="rule",
            max_game_plies=160, batch_size=16, max_queue_size=64, providers=["cpu"],
        )["episodes"][0]

        # Test 4-fold rotation invariance on 6 mid-game samples (tile + meeple stages).
        mid_samples = [sm for sm in ep["samples"][20:60] if sum(sm["legal_mask"]) >= 3][:6]
        assert len(mid_samples) >= 4
        for sm in mid_samples:
            f = np.asarray(sm["features"], dtype=np.float32)
            m = np.asarray(sm["legal_mask"], dtype=np.float32)
            n_tok = len(f) // tl["token_dim"]
            pad_n = ((n_tok + 1 + 7) // 8) * 8 - 1
            base_f = np.zeros((1, pad_n * tl["token_dim"]), dtype=np.float32)
            base_f[0, :len(f)] = f
            with torch.no_grad():
                p0, v0 = net(torch.from_numpy(base_f))
            p0_np = p0.numpy()
            v0_np = v0.numpy()[0]
            for g in (1, 2, 3):
                fg = base_f.copy()
                mg = m[None, :].copy()
                pg_ref = p0_np * m[None, :]
                eng.apply_sample_symmetries(
                    "carcassonne_rtok_v2",
                    np.array([g], dtype=np.int64),
                    fg,
                    [mg, pg_ref],
                )
                with torch.no_grad():
                    pg, vg = net(torch.from_numpy(fg))
                assert np.allclose(vg.numpy()[0], v0_np, atol=1e-4), \
                    f"Value not rotation-invariant for g={g}: {vg.numpy()[0]} vs {v0_np}"
                legal_idx = np.where(mg[0] > 0.5)[0]
                assert np.allclose(pg.numpy()[0][legal_idx], pg_ref[0][legal_idx], atol=1e-4), \
                    f"Policy not rotation-equivariant for g={g}"

        # Test ONNX FP32 + FP16 parity across multiple dynamic sequence lengths.
        sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        sample_f = np.asarray(mid_samples[-1]["features"], dtype=np.float32)
        for n_pad in (23, 47, 79):
            n_tok = min(n_pad, len(sample_f) // tl["token_dim"])
            x = np.zeros((2, n_pad * tl["token_dim"]), dtype=np.float32)
            x[0, :n_tok * tl["token_dim"]] = sample_f[:n_tok * tl["token_dim"]]
            x[1, :n_tok * tl["token_dim"]] = sample_f[:n_tok * tl["token_dim"]]
            with torch.no_grad():
                pt_p, pt_v = net(torch.from_numpy(x))
            ort_p32, ort_v32 = sess32.run(None, {"features": x})
            ort_p16, ort_v16 = sess16.run(None, {"features": x})
            assert np.allclose(pt_v.numpy(), ort_v32, atol=1e-4)
            assert np.allclose(pt_p.numpy(), ort_p32, atol=1e-3)
            assert np.allclose(pt_v.numpy(), ort_v16.astype(np.float32), atol=2e-2)
            assert np.allclose(pt_p.numpy(), ort_p16.astype(np.float32), atol=5e-2)


def test_exact_bag_arena_and_config_valid():
    cfg = json.loads(Path("games/carcassonne/config/train_rtok_v2_15d.json").read_text())
    sp_search = parse_selfplay_search(cfg["training"])
    assert sp_search["algorithm"] == "gumbel"
    assert "value_target_td_lambda" not in sp_search
    prof = resolve_profile("carcassonne_rtok_v2", "selfplay")
    prof = apply_profile_overrides("carcassonne_rtok_v2", prof, cfg["training"]["mcts_selfplay_overrides"])
    assert prof.dirichlet_alpha == 0.0 and prof.dirichlet_total_alpha == 0.0 and prof.dirichlet_epsilon == 0.0

    meta = eng.game_metadata("carcassonne_rtok_v2")
    tiny_cfg = {**NET_CFG_V2, "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96}
    net = create_model_from_config(
        tiny_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "tiny.onnx"
        export_onnx(net, onnx_path, 0)

        out = eng.run_concurrent_selfplay_step(
            "carcassonne_rtok_v2",
            [201, 202],
            str(onnx_path),
            pool_paths=[],
            num_self_threads=2,
            num_pool_threads=0,
            simulations=50,
            world_cap=0,
            c_puct=1.6,
            temperature=0.0,
            dirichlet_alpha=0.0,
            dirichlet_epsilon=0.0,
            dirichlet_on_first_n_plies=0,
            max_game_plies=160,
            batch_size=32,
            batch_timeout_us=100,
            max_queue_size=256,
            intra_op_num_threads=1,
            num_inference_threads=1,
            providers=["cpu"],
            leaf_batch_size=16,
            search={
                "algorithm": "exact_bag",
                "exact_bag_tile_k": 4,
                "exact_bag_bag_k": 2,
                "exact_bag_meeple_k": 2,
                "exact_bag_deep_k": 0,
            },
        )
        for ep in out["episodes"]:
            for sm in ep["samples"]:
                assert np.allclose(sm["z_values"], ep["terminal_z_values"], atol=1e-6)

        seat0 = {
            "model_path": str(onnx_path),
            "simulations": 20,
            "c_puct": 1.6,
            "temperature": 0.0,
            "leaf_batch_size": 16,
            "algorithm": "exact_bag",
            "exact_bag_tile_k": 4,
            "exact_bag_bag_k": 2,
            "exact_bag_meeple_k": 2,
            "exact_bag_deep_k": 1,
            "exact_bag_reply_k": 2,
        }
        seat1 = {
            "model_path": str(onnx_path),
            "simulations": 20,
            "c_puct": 1.6,
            "temperature": 0.0,
            "leaf_batch_size": 16,
            "algorithm": "puct",
        }
        res = eng.run_concurrent_arena_batch(
            "carcassonne_rtok_v2",
            [{"seed": 301, "seat_configs": [seat0, seat1]}, {"seed": 302, "seat_configs": [seat1, seat0]}],
            num_threads=2,
            max_game_plies=160,
            batch_size=32,
            batch_timeout_us=100,
            max_queue_size=256,
            intra_op_num_threads=1,
            num_inference_threads=1,
            providers=["cpu"],
        )
        games = res["results"]
        assert len(games) == 2
        for r in games:
            assert r["total_plies"] > 10
