"""Tests for Splendor V2 (`splendor_tok_v2`) autoregressive Token-Transformer belief network
(with opponent past-turn action tracking), dense `BELIEF_SEQUENCE_LOSS` replay filtering, and
the V1 (`splendor_tok_2p.onnx`) -> V2 (`153`-action) ONNX bridge & heuristics.
"""
from __future__ import annotations

from collections import deque
import itertools
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as engine
from conftest import get_test_model
from scripts.build_splendor_v1_on_v2_onnx import RETURN2_COMBOS, RETURN3_COMBOS, reference_bridge
from training.belief_train import _train_belief_step_sequence
from training.cli import find_belief_config, find_game_config, find_heuristic_config
from training.model import (
    BELIEF_SEQUENCE_LOSS,
    TokenTransformerAutoregressiveBeliefNet,
    create_belief_model_from_config,
    export_belief_onnx,
)

ROOT = Path(__file__).resolve().parents[2]
PAY_OFF = 63


class TestSplendorV2BeliefConfigAndModel:

    def test_metadata_game_json_and_belief_json_contract(self, tmp_path):
        for variant in (
            "splendor",
            "splendor_tok",
            "splendor_3p",
            "splendor_4p",
            "splendor_v2",
            "splendor_tok_v2",
            "splendor_v2_3p",
            "splendor_v2_4p",
        ):
            cfg = find_game_config(variant)
            assert cfg["feature_dim"] > 0

        meta = engine.game_metadata("splendor_tok_v2")
        assert meta["has_belief_extractor"] is True
        assert meta["belief_feature_dim"] == 4352
        assert meta["belief_logit_count"] == 90
        seq_lay = meta["belief_sequence_layout"]
        assert seq_lay == {"classes": 90, "segments": 3, "prefix_dim": 363}

        bcfg, bpath = find_belief_config("splendor_tok_v2")
        assert bcfg is not None and bpath == ROOT / "games" / "splendor" / "config" / "belief.json"
        assert bcfg["type"] == "autoregressive"
        assert bcfg["backbone"] == "token_transformer"
        assert (bcfg["card_tokens"], bcfg["num_tokens"], bcfg["token_dim"]) == (90, 136, 32)
        assert bcfg["training"]["loss"] == BELIEF_SEQUENCE_LOSS

        torch.manual_seed(0)
        net = create_belief_model_from_config(
            bcfg,
            input_dim=meta["belief_feature_dim"],
            output_dim=meta["belief_logit_count"],
            sequence_layout=seq_lay,
        ).eval()
        assert isinstance(net, TokenTransformerAutoregressiveBeliefNet)

        # Untrained network outputs exact 0.0 residual logits.
        feats = torch.randn(2, 4352)
        prefix = torch.randn(5, 363)
        pos = torch.tensor([0, 0, 1, 1, 0], dtype=torch.long)
        with torch.no_grad():
            z0 = net(feats, prefix, pos)
        assert z0.shape == (5, 90)
        assert torch.count_nonzero(z0).item() == 0

        # Perturb output heads and verify ONNX export matches forward_one_position.
        torch.nn.init.normal_(net.head[-1].weight, std=0.2)
        torch.nn.init.normal_(net.card_bias.weight, std=0.1)
        onnx_path = tmp_path / "splendor_v2_belief.onnx"
        export_belief_onnx(net, onnx_path, meta["belief_feature_dim"])
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            want = net.forward_one_position(feats[1:2], prefix).numpy()
        got = sess.run(None, {"features": feats[1:2].numpy(), "prefix": prefix.numpy()})[0]
        np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)


class TestSplendorV2TrackerHistoryAndFeatures:

    def test_turn_merging_gold_save_slot_shift_and_midgame_bootstrap(self):
        # Drive P0 & P1 through blind reserves, >10 token return, voluntary gold save, and slot shift.
        gt = engine.GameSession("splendor_tok_v2", seed=23)
        obs0 = engine.GameSession("splendor_tok_v2", seed=1023)
        obs1 = engine.GameSession("splendor_tok_v2", seed=2023)
        obs0.apply_initial_observation(0, gt.extract_initial_observation(0))
        obs1.apply_initial_observation(1, gt.extract_initial_observation(1))

        def step(act: int) -> None:
            t0 = gt.apply_action_with_trace(act, 0)
            # Re-check perspective invariance: observer 0 and observer 1 must stay byte-equal.
            obs0.apply_observation(t0["action"], t0["events"], t0["public_snapshot"])
            # For obs1, filter private events identically to how seat 1 receives them:
            # public_action / deck_flip / reserved_card_bought are public; self_reserve_deck is owner-only.
            ev1 = [e for e in t0["events"] if e["kind"] not in ("self_reserve_deck", "opp_buy_reserved_reveal")]
            snap1 = gt.extract_initial_observation(1)["public_snapshot"]
            obs1.apply_observation(t0["action"], ev1, snap1)
            assert obs0.get_belief_snapshot() == obs1.get_belief_snapshot()

            # Mid-game bootstrap at EVERY ply (including stage 1 and stage 3) must match streamed tracker
            # AND produce byte-identical belief_features!
            for seat, streamed in ((0, obs0), (1, obs1)):
                attached = engine.GameSession("splendor_tok_v2", seed=5000 + gt.step_count + seat)
                attached.apply_initial_observation(seat, gt.extract_initial_observation(seat))
                assert attached.get_belief_snapshot() == streamed.get_belief_snapshot()
                np.testing.assert_array_equal(
                    np.asarray(attached.belief_features(seat), dtype=np.float32),
                    np.asarray(streamed.belief_features(seat), dtype=np.float32),
                )

        # P0 reserves faceup slot 0 (act 12, gets gold), P1 blind-reserves Tier 1 (act 24, slot 0),
        # P0 blind-reserves Tier 1 (act 24, slot 1), P1 blind-reserves Tier 2 (act 25, slot 1).
        for a in (12, 24, 24, 25):
            step(a)

        # Force P1 to accumulate >10 tokens so P1 executes a gem-take + kReturnTokens merged turn,
        # and P0 to buy reserved slot 0 with voluntary spare gold (pay_mode >= 1)!
        saw_p1_return_turn = False
        saw_p0_voluntary_gold = False
        saw_p1_slot0_shift = False

        for _ in range(110):
            if gt.is_terminal or (saw_p1_return_turn and saw_p0_voluntary_gold and saw_p1_slot0_shift):
                break
            st = gt.get_state_dict()
            cp = st["current_player"]
            stg = st["stage"]
            leg = gt.get_legal_actions()
            p_cp = st["players"][cp]

            if cp == 0:
                if stg == 3:
                    vol = [a for a in leg if a > PAY_OFF]
                    if vol and not saw_p0_voluntary_gold:
                        act = vol[0]
                        saw_p0_voluntary_gold = True
                    else:
                        act = leg[0]
                elif stg == 1 and not saw_p0_voluntary_gold:
                    card0 = p_cp["reserved"][0]
                    non_gold = [a for a in leg if 5 not in gt.get_action_info(a)["tokens"]]
                    act = max(
                        non_gold or leg,
                        key=lambda a: sum(
                            1 for t in gt.get_action_info(a)["tokens"]
                            if t < 5 and p_cp["gems"][t] > card0["cost"][t]
                        ),
                    )
                elif stg == 0 and not saw_p0_voluntary_gold:
                    card0 = p_cp["reserved"][0]
                    use_gem = [min(max(0, card0["cost"][c] - p_cp["bonuses"][c]), p_cp["gems"][c]) for c in range(5)]
                    mand_g = sum(max(0, card0["cost"][c] - p_cp["bonuses"][c]) - use_gem[c] for c in range(5))
                    if 27 in leg and p_cp["gems"][5] - mand_g >= 1 and any(u >= 1 for u in use_gem):
                        act = 27
                    elif p_cp["gems"][5] < 3 and 24 in leg and len(p_cp["reserved"]) < 3:
                        act = 24
                    else:
                        need_c = {c for c in range(5) if p_cp["gems"][c] < card0["cost"][c]}
                        takes = [a for a in leg if 30 <= a < 55]
                        act = max(takes, key=lambda a: sum(
                            c in need_c for c in gt.get_action_info(a).get("colors", []))) if takes else leg[0]
                else:
                    # Buy a card when possible so bank tokens stay free for P1.
                    buys = [a for a in leg if 0 <= a < 12] if stg == 0 else []
                    act = buys[0] if buys else gt.get_heuristic_action("rule_v1")["action"]
            else:
                if not saw_p0_voluntary_gold:
                    # Do not hoard P0's needed colors while P0 sets up voluntary-gold buy.
                    card0 = st["players"][0]["reserved"][0]
                    takes = [a for a in leg if 30 <= a < 55] if stg == 0 else []
                    act = min(
                        takes,
                        key=lambda a: sum(card0["cost"][c] for c in gt.get_action_info(a).get("colors", [])),
                    ) if takes else leg[0]
                elif stg == 1:
                    c0 = p_cp["reserved"][0]["cost"]
                    non_gold = [a for a in leg if 5 not in gt.get_action_info(a)["tokens"]]
                    act = max(
                        non_gold or leg,
                        key=lambda a: sum(
                            1 for t in gt.get_action_info(a)["tokens"]
                            if t < 5 and p_cp["gems"][t] > c0[t]
                        ),
                    )
                    saw_p1_return_turn = True
                elif stg == 0 and not saw_p1_return_turn:
                    takes = [a for a in leg if 30 <= a < 55]
                    act = takes[0] if takes else leg[0]
                elif stg == 0 and saw_p1_return_turn and not saw_p1_slot0_shift:
                    if 27 in leg:
                        act = 27
                    else:
                        c0 = p_cp["reserved"][0]["cost"]
                        need_c = {c for c in range(5) if p_cp["gems"][c] + p_cp["bonuses"][c] < c0[c]}
                        takes = [a for a in leg if 30 <= a < 55]
                        act = max(takes, key=lambda a: sum(
                            c in need_c for c in gt.get_action_info(a).get("colors", []))) if takes else leg[0]
                elif stg == 3 and not saw_p1_slot0_shift:
                    act = leg[0]
                    saw_p1_slot0_shift = True
                else:
                    act = gt.get_heuristic_action("rule_v1")["action"]
            step(act)

        assert saw_p1_return_turn and saw_p0_voluntary_gold and saw_p1_slot0_shift

        # Inspect observer 0's 136x32 belief tokens after P1's Tier-2 blind reserve shifted from slot 1 -> slot 0:
        bf0 = np.asarray(obs0.belief_features(0), dtype=np.float32).reshape(136, 32)
        bf1 = np.asarray(obs1.belief_features(1), dtype=np.float32).reshape(136, 32)
        assert np.isfinite(bf0).all() and np.isfinite(bf1).all()

        # Token 117 (opp reserve slot 0 summary for observer 0) is now P1's blind Tier-2 reserve!
        assert bf0[117, 0] == 1.0  # is_blind
        assert bf0[117, 2] == 1.0  # tier == 2 (index 1 + 1)
        assert bf0[117, 5] > 0.0   # turns_since_reserved > 0
        assert bf0[117, 6:11].sum() > 0.0  # gems_taken_after accumulated prior to slot shift!
        assert bf0[117, 12:17].sum() > 0.0  # gems_returned_after accumulated on the >10 return turn!

        # Opponent recent turn tokens [120..131] for observer 0 include the merged take+return turn
        # (both gems_taken and gems_returned > 0 on the SAME turn token, with after_blind_slot[0] == 1.0!)
        opp_hist0 = bf0[120:132]
        merged_hits = [
            row for row in opp_hist0
            if row[0] == 1.0 and row[1] == 1.0 and row[9:14].sum() > 0.0 and row[20:26].sum() > 0.0
        ]
        assert len(merged_hits) >= 1

        # And for observer 1, opponent (P0) recent turn tokens [120..131] include voluntary_gold_saved_color!
        opp_hist1 = bf1[120:132]
        assert any(row[0] == 1.0 and row[8] == 1.0 and row[26:31].sum() == 1.0 for row in opp_hist1)

        # Board tokens [90..116, :30] equal SplendorV2TokenEncoder<2> verbatim (with [:, 30:32] == 0).
        enc0 = np.asarray(obs0._encode(0)["features"], dtype=np.float32).reshape(27, 30)
        np.testing.assert_allclose(bf0[90:117, :30], enc0, atol=1e-6)
        assert not bf0[90:117, 30:].any()


class TestSplendorV2BeliefSamplingAndPipeline:

    def test_belief_samples_unseen_consistency_tier_pool_eval_and_hidden_bytes(self, tmp_path):
        pv_model = get_test_model("splendor_tok_v2")
        meta = engine.game_metadata("splendor_tok_v2")
        bcfg, _ = find_belief_config("splendor_tok_v2")

        # Export a tilted belief net (non-zero head/bias) to exercise TierPoolEvaluator in prepare_for_root.
        torch.manual_seed(7)
        bnet = create_belief_model_from_config(
            bcfg,
            input_dim=meta["belief_feature_dim"],
            output_dim=meta["belief_logit_count"],
            sequence_layout=meta["belief_sequence_layout"],
        ).eval()
        torch.nn.init.normal_(bnet.head[-1].weight, std=0.4)
        torch.nn.init.normal_(bnet.card_bias.weight, std=0.4)
        belief_onnx = tmp_path / "tilted_belief.onnx"
        export_belief_onnx(bnet, belief_onnx, meta["belief_feature_dim"])

        active_samples = []
        inactive_samples = []
        for seed in (5, 17, 29, 41):
            ep = engine.run_selfplay_episode(
                game_id="splendor_tok_v2",
                seed=seed,
                model_path=pv_model,
                belief_model_path=str(belief_onnx),
                simulations=12,
                max_game_plies=65,
            )
            assert len(ep["belief_samples"]) > 0
            for bs in ep["belief_samples"]:
                feats = np.asarray(bs["features"], dtype=np.float32)
                assert feats.shape == (4352,)
                tok = feats.reshape(136, 32)
                rem = np.asarray(bs["remaining"], dtype=np.int32)
                hands = np.asarray(bs["hand_counts"], dtype=np.int32)
                assert rem.shape == (90,) and hands.shape == (3, 90)
                # Card token [0..89, 14] (`in_unseen`) must match `remaining` 100%!
                np.testing.assert_array_equal((tok[:90, 14] > 0.5).astype(np.int32), rem)
                # Tier boundaries: seg 0 subset of 0..39, seg 1 subset of 40..69, seg 2 subset of 70..89
                assert not hands[0, 40:].any()
                assert not hands[1, :40].any() and not hands[1, 70:].any()
                assert not hands[2, :70].any()
                total_hidden = int(hands.sum())
                assert bs["alive_per_opp"] == [1 if total_hidden > 0 else 0]
                rows = engine.belief_sequence_training_rows(
                    90, 3, rem[None, :], hands[None, :, :]
                )
                assert rows["target"].shape[0] == total_hidden
                if total_hidden > 0:
                    active_samples.append((feats, bs["hand_counts"], bs["remaining"], bs["alive_per_opp"]))
                else:
                    inactive_samples.append(bs)

        assert len(active_samples) >= 8 and len(inactive_samples) >= 8

        # Verify 1 training step of _train_belief_step_sequence decreases loss below uniform prior on active buffer.
        torch.manual_seed(11)
        train_net = create_belief_model_from_config(
            bcfg,
            input_dim=meta["belief_feature_dim"],
            output_dim=meta["belief_logit_count"],
            sequence_layout=meta["belief_sequence_layout"],
        )
        opt = torch.optim.AdamW(train_net.parameters(), lr=2e-3)
        buf = deque(active_samples[:16])
        l0, u0 = _train_belief_step_sequence(
            train_net, opt, buf, layout=meta["belief_sequence_layout"],
            batch_size=8, batches_per_step=1, grad_clip=1.0,
        )
        assert l0 == pytest.approx(u0, abs=1e-4)
        l1, u1 = _train_belief_step_sequence(
            train_net, opt, buf, layout=meta["belief_sequence_layout"],
            batch_size=8, batches_per_step=12, grad_clip=1.0,
        )
        assert l1 < u1 - 0.05

        # Hidden-bytes invariance under active learned belief sampling (`belief_model_path`):
        gt = engine.GameSession("splendor_tok_v2", seed=17)
        clean = engine.GameSession("splendor_tok_v2", seed=9017, model_path=pv_model, belief_model_path=str(belief_onnx))
        dirty = engine.GameSession("splendor_tok_v2", seed=9017, model_path=pv_model, belief_model_path=str(belief_onnx))
        clean.apply_initial_observation(0, gt.extract_initial_observation(0))
        dirty.apply_initial_observation(0, gt.extract_initial_observation(0))
        for a in (30, 24, 31, 25):  # P1 blind-reserves Tier 1 (slot 0) and Tier 2 (slot 1)
            tr = gt.apply_action_with_trace(a, 0)
            clean.apply_observation(tr["action"], tr["events"], tr["public_snapshot"])
            dirty.apply_observation(tr["action"], tr["events"], tr["public_snapshot"])
        assert gt.current_player == 0
        # Tamper P1's hidden reserve slots on `dirty` with valid unseen cards; search must be bit-identical!
        dirty._force_write_field("reserved", [1, 0], 7)
        dirty._force_write_field("reserved", [1, 1], 55)
        r_clean = clean.get_ai_action(simulations=32, temperature=0.0, world_cap=8)
        r_dirty = dirty.get_ai_action(simulations=32, temperature=0.0, world_cap=8)
        assert r_clean["action"] == r_dirty["action"]
        assert r_clean["stats"]["root_action_visits"] == r_dirty["stats"]["root_action_visits"]
        np.testing.assert_allclose(r_clean["stats"]["root_values"], r_dirty["stats"]["root_values"], atol=1e-7)

    def test_dense_belief_sequence_replay_filter_in_pipeline(self, tmp_path, caplog, monkeypatch):
        import logging
        import re
        from training.cli import find_train_config
        import training.pipeline as pipeline_mod
        from training.pipeline import run_training_loop

        recorded_belief_items = []
        orig_train_seq = pipeline_mod._train_belief_step_sequence

        def spy_train_seq(net, optimizer, buffer, **kwargs):
            recorded_belief_items.extend(list(buffer))
            return orig_train_seq(net, optimizer, buffer, **kwargs)

        monkeypatch.setattr(pipeline_mod, "_train_belief_step_sequence", spy_train_seq)

        cfg = find_game_config("splendor_tok_v2")
        cfg["max_game_plies"] = 60
        train_cfg, _ = find_train_config("splendor_tok_v2")
        train_cfg["heuristic"], _ = find_heuristic_config("splendor_tok_v2")
        bcfg, _ = find_belief_config("splendor_tok_v2")
        train_cfg["belief"] = {
            **bcfg,
            "d_model": 32,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 64,
            "head": [64, 32],
        }
        train_cfg["network"] = {
            "type": "token_transformer",
            "d_model": 32,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 64,
        }
        train_cfg["heuristic_guidance"] = {
            "name": "rule_v1",
            "hold_steps": 0,
            "steps": 0,
            "initial_ratio": 0.0,
            "temperature": 0.0,
        }
        train_cfg["training"] = {
            **{k: v for k, v in train_cfg["training"].items() if k != "simulations_start"},
            "train_batches_per_step": 2,
            "training_filter_steps": 0,
            "min_replay_size": 2,
            "playout_cap": {"full_simulations": 4, "fast_simulations": 2, "full_search_prob": 0.5},
            "selfplay_concurrency": {
                **train_cfg["training"]["selfplay_concurrency"],
                "enabled": True,
                "leaf_batch_size": 2,
                "evaluator": {
                    **train_cfg["training"]["selfplay_concurrency"]["evaluator"],
                    "providers": ["cpu"],
                    "batch_size": 16,
                    "max_queue_size": 32,
                    "num_inference_threads": 1,
                },
            },
        }
        out_dir = tmp_path / "run_tok_v2_belief"
        with caplog.at_level(logging.INFO):
            run_training_loop(
                game_id="splendor_tok_v2",
                game_config=cfg,
                train_config=train_cfg,
                output_dir=out_dir,
                steps=2,
                episodes_per_step=3,
                eval_every=0,
                eval_games=2,
                max_workers=1,
                batch_size=8,
                learning_rate=1e-3,
                seed=123,
                save_every=0,
            )
        assert (out_dir / "models" / "belief_latest.onnx").is_file()
        assert (out_dir / "belief_checkpoint.pt").is_file()
        assert len(recorded_belief_items) > 0
        # 100% of items in `belief_buffer` must have active opponent blind reserves!
        assert all(any(item[3]) and np.asarray(item[1]).sum() > 0 for item in recorded_belief_items)
        # Also verify inactive positions (e.g. ply 0..1 before any blind reserve) were filtered out.
        b_buf_matches = [int(m) for m in re.findall(r"b_buf=(\d+)", caplog.text)]
        assert b_buf_matches and b_buf_matches[-1] > 0


class TestSplendorV1OnV2OnnxBridge:

    def test_bridge_onnx_files_mtime_and_exact_logit_mapping(self):
        v1_path = ROOT / "games" / "splendor" / "model" / "splendor_tok_2p.onnx"
        fp32_path = ROOT / "games" / "splendor" / "model" / "splendor_tok_v1_on_v2_2p.onnx"
        fp16_path = ROOT / "games" / "splendor" / "model" / "fp16" / "splendor_tok_v1_on_v2_2p.onnx"
        assert fp32_path.is_file() and fp16_path.is_file()
        assert fp16_path.stat().st_mtime_ns >= fp32_path.stat().st_mtime_ns

        sess_v1 = ort.InferenceSession(str(v1_path), providers=["CPUExecutionProvider"])
        sess_32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        sess_16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])

        # Collect real V2 encoded states across stages 0 (normal), 1 (return tokens), and 3 (choose payment)
        gs = engine.GameSession("splendor_tok_v2", seed=19)
        rows = [np.asarray(gs._encode(0)["features"], dtype=np.float32)]
        for a in (30, 24, 30, 24, 24, 39, 24, 39, 24, 24, 31):  # reaches stage 1 (Return2)
            gs.apply_action(a)
        assert gs.get_state_dict()["stage"] == 1
        rows.append(np.asarray(gs._encode(0)["features"], dtype=np.float32))

        gs3 = engine.GameSession("splendor_tok_v2", seed=11)
        while gs3.get_state_dict()["stage"] != 3:
            st = gs3.get_state_dict()
            leg = gs3.get_legal_actions()
            buys = [a for a in leg if (0 <= a < 12) or (27 <= a < 30)] if st["stage"] == 0 else []
            gs3.apply_action(buys[0] if buys else gs3.get_heuristic_action("rule_v1")["action"])
        cp3 = gs3.current_player
        x_stage3 = np.asarray(gs3._encode(cp3)["features"], dtype=np.float32)
        assert x_stage3[15] == 1.0 and x_stage3[10] == 0.0  # f[13]==1 (kChoosePayment), f[8]==0 (kNormal)
        rows.append(x_stage3)

        batch = np.stack(rows, axis=0)
        pol32, val32 = sess_32.run(["policy", "value"], {"features": batch})
        pol16, val16 = sess_16.run(["policy", "value"], {"features": batch})
        ref_pol, ref_val = reference_bridge(sess_v1, batch)

        assert pol32.shape == (3, 153) and val32.shape == (3, 2)
        np.testing.assert_allclose(pol32, ref_pol, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(val32, ref_val, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pol16, ref_pol, atol=5e-2, rtol=5e-2)
        np.testing.assert_allclose(val16, ref_val, atol=2e-2, rtol=2e-2)

        # Verify explicit action-slice semantics against clean V1 evaluation
        x_clean = batch.copy()
        x_clean[:, 10] = np.maximum(x_clean[:, 10], x_clean[:, 15])
        x_clean[:, 15:29] = 0.0
        v1_pol, v1_val = sess_v1.run(["policy", "value"], {"features": x_clean})
        np.testing.assert_allclose(pol32[:, :63], v1_pol[:, :63], atol=1e-5)
        np.testing.assert_allclose(
            pol32[:, 63:69],
            np.broadcast_to(np.array([[20.0, -20.0, -20.0, -20.0, -20.0, -20.0]], dtype=np.float32), (3, 6)),
            atol=1e-5,
        )
        np.testing.assert_allclose(pol32[:, 69:75], v1_pol[:, 63:69], atol=1e-5)
        for idx, (c1, c2) in enumerate(RETURN2_COMBOS):
            np.testing.assert_allclose(pol32[:, 75 + idx], 0.5 * (v1_pol[:, 63 + c1] + v1_pol[:, 63 + c2]), atol=1e-5)
        for idx, (c1, c2, c3) in enumerate(RETURN3_COMBOS):
            np.testing.assert_allclose(
                pol32[:, 96 + idx],
                (v1_pol[:, 63 + c1] + v1_pol[:, 63 + c2] + v1_pol[:, 63 + c3]) / 3.0,
                atol=1e-5,
            )
        np.testing.assert_allclose(pol32[:, 152], v1_pol[:, 69], atol=1e-5)
        np.testing.assert_allclose(val32, v1_val, atol=1e-5)

    def test_tok_v1_teacher_and_bench_heuristics_registered_and_playable(self):
        hcfg, _ = find_heuristic_config("splendor_tok_v2")
        assert hcfg["named"]["tok_v1_teacher"] == {
            "type": "mcts_pv",
            "model_path": "games/splendor/model/splendor_tok_v1_on_v2_2p.onnx",
            "simulations": 800,
            "c_puct": 1.6,
            "world_cap": 64,
            "leaf_batch_size": 16,
        }
        assert hcfg["named"]["tok_v1_bench"] == {
            "type": "mcts_pv",
            "model_path": "games/splendor/model/splendor_tok_v1_on_v2_2p.onnx",
            "simulations": 3000,
            "c_puct": 1.6,
            "world_cap": 64,
            "leaf_batch_size": 16,
        }
        if hasattr(engine, "heuristic_settings"):
            s_teach = engine.heuristic_settings("splendor_tok_v2", "tok_v1_teacher")
            s_bench = engine.heuristic_settings("splendor_tok_v2", "tok_v1_bench")
            assert s_teach["simulations"] == 800 and s_teach["world_cap"] == 64 and s_teach["leaf_batch_size"] == 16
            assert s_bench["simulations"] == 3000 and s_bench["world_cap"] == 64 and s_bench["leaf_batch_size"] == 16

        # Run 1 real move of tok_v1_teacher on CPU (800 sims batched at 16 takes <0.5s) and verify legal action!
        gs = engine.GameSession("splendor_tok_v2", seed=7)
        res = gs.get_heuristic_action("tok_v1_teacher")
        assert res["action"] in gs.get_legal_actions()
