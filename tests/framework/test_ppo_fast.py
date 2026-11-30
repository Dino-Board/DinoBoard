"""Tests for fast PPO (length-bucketed microbatching, multi-GPU NCCL DP, AMP,
and fast TokenTransformerPVNet._relation_bias)."""
from __future__ import annotations

import copy
import numpy as np
import pytest
import torch

from training.model import TokenTransformerPVNet, AuxHead, padded_token_count
from training.ppo import PpoConfig, PpoTrainer


def _make_var_token_layout():
    return {
        "num_tokens": 0,
        "token_dim": 16,
        "num_token_types": 4,
        "num_entity_ids": 8,
        "num_pointer_heads": 2,
        "token_types": [],
        "action_token": [-1] * 12,
        "action_head": [-1] * 12,
        "num_anchor_ids": 6,
        "anchor_action": list(range(12)),
        "variable_tokens": True,
        "token_positions": True,
        "relation_key_column": 11,
        "relation_link_column": 12,
        "relation_link_count": 4,
        "relation_max_id": 10,
    }


def _make_fake_episodes(layout: dict, n_eps: int = 8, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    td = layout["token_dim"]
    action_space = len(layout["action_token"])
    eps = []
    for ei in range(n_eps):
        samples = []
        n_plies = int(rng.integers(6, 18))
        for p in range(n_plies):
            n_tok = int(rng.integers(3, 25))
            arr = np.zeros((n_tok, td), dtype=np.float32)
            arr[:, 0] = 1.0
            arr[:, 1] = rng.integers(1, layout["num_entity_ids"], size=n_tok)
            # Real games guarantee non-zero anchors are unique per state (model.py scatter contract).
            n_anchored = min(n_tok, layout["num_anchor_ids"])
            anchors = np.zeros(n_tok, dtype=np.int64)
            anchors[:n_anchored] = rng.choice(np.arange(1, layout["num_anchor_ids"] + 1), size=n_anchored, replace=False)
            rng.shuffle(anchors)
            arr[:, 2] = anchors
            arr[:, 3] = rng.integers(0, layout["num_token_types"], size=n_tok)
            arr[:, 4] = 1.0
            arr[:, 5] = rng.integers(-3, 4, size=n_tok)
            arr[:, 6] = rng.integers(-3, 4, size=n_tok)
            arr[:, 7:11] = rng.normal(0.0, 0.5, size=(n_tok, 4))
            arr[:, 11] = rng.integers(0, layout["relation_max_id"] + 1, size=n_tok)
            arr[:, 12:16] = rng.integers(0, layout["relation_max_id"] + 1, size=(n_tok, 4))
            mask = np.zeros(action_space, dtype=np.uint8)
            legal = rng.choice(action_space, size=int(rng.integers(2, 6)), replace=False)
            mask[legal] = 1
            act = int(legal[0])
            samples.append({
                "features": arr.reshape(-1),
                "legal_mask": mask,
                "action_id": act,
                "behavior_logp": float(-np.log(len(legal))),
                "behavior_value": float(rng.uniform(-0.5, 0.5)),
                "player": p % 2,
                "policy_sampled": True,
                "opening_exploration": False,
                "midgame_start": False,
            })
        z0 = 1.0 if ei % 2 == 0 else -1.0
        eps.append({
            "latest_seat": None,
            "samples": samples,
            "terminal_z_values": [z0, -z0],
            "final_scores": [10.0, 6.0] if z0 > 0 else [6.0, 10.0],
        })
    return eps


def _pad_rows(rows: list, token_dim: int) -> torch.Tensor:
    width = padded_token_count(max(len(r) for r in rows) // token_dim) * token_dim
    out = np.zeros((len(rows), width), dtype=np.float32)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return torch.from_numpy(out)


def _ppo_cfg(minibatch_size=32, epochs=2, magnet_policy="init", magnet_coef=0.1) -> PpoConfig:
    return PpoConfig(
        clip=0.2,
        epochs=epochs,
        minibatch_size=minibatch_size,
        gae_lambda=0.95,
        value_loss_weight=1.0,
        entropy_coef=0.01,
        magnet_policy=magnet_policy,
        magnet_coef_initial=magnet_coef,
        magnet_coef_final=magnet_coef,
        policy_temperature=1.0,
        target_kl=0.0,
    )


def test_fast_relation_bias_matches_reference_forward_and_backward():
    torch.manual_seed(7)
    layout = _make_var_token_layout()
    net = TokenTransformerPVNet(
        layout, policy_dim=12, num_players=2,
        d_model=16, num_layers=2, num_heads=2, ffn_dim=32,
        attention="fused", relative_position_radius=3, anchor_embedding=False,
    )
    with torch.no_grad():
        net.relation_bias.normal_(0.0, 0.3)

    eps = _make_fake_episodes(layout, n_eps=4, seed=11)
    x = _pad_rows([s["features"] for ep in eps for s in ep["samples"][:4]], layout["token_dim"])
    tok = x.reshape(x.shape[0], -1, layout["token_dim"])
    kinds = net.type_onehot[tok[:, :, 3].long()]

    # Reference formula (identical to ONNX export branch)
    net_ref = copy.deepcopy(net)
    table = net_ref.relation_onehot
    key = table[tok[:, :, net_ref.relation_key].long()]
    links = table[tok[:, :, net_ref.relation_links[0]].long()]
    for c in net_ref.relation_links[1:]:
        links = links + table[tok[:, :, c].long()]
    count = torch.matmul(links, key.transpose(1, 2))
    count = count + count.transpose(1, 2)
    b, s, t = kinds.shape
    w = torch.matmul(kinds, net_ref.relation_bias).reshape(b, s, t, net_ref.num_heads)
    pair = torch.matmul(w.permute(0, 3, 1, 2), kinds.transpose(1, 2).unsqueeze(1))
    ref = torch.nn.functional.pad(pair * count.unsqueeze(1), (1, 0, 1, 0))

    fast = net._relation_bias(tok, kinds)
    assert torch.allclose(fast, ref, atol=1e-6)

    # Check backward gradient on relation_bias matches too
    grad_out = torch.randn_like(ref)
    ref.backward(grad_out)
    fast.backward(grad_out)
    assert torch.allclose(net.relation_bias.grad, net_ref.relation_bias.grad, atol=1e-5)


def test_bucketed_microbatching_matches_unbucketed_single_device():
    """Length-bucketed microbatching must produce identical weights and metrics
    to standard global-padded minibatches (exact logical minibatch semantics)."""
    torch.manual_seed(42)
    layout = _make_var_token_layout()
    net_a = TokenTransformerPVNet(
        layout, policy_dim=12, num_players=2,
        d_model=16, num_layers=2, num_heads=2, ffn_dim=32,
        attention="fused", relative_position_radius=3, anchor_embedding=False,
    )
    score_a = AuxHead(net_a.embedding_dim, 2)
    net_b = copy.deepcopy(net_a)
    score_b = copy.deepcopy(score_a)

    eps = _make_fake_episodes(layout, n_eps=10, seed=3)
    cfg = _ppo_cfg(minibatch_size=24, epochs=2, magnet_policy="init", magnet_coef=0.1)

    # Use SGD so parameter equality tests exact gradient equivalence without
    # AdamW's 1/(sqrt(v)+eps) amplifying 1e-7 rounding noise on zero-grad k_bias.
    opt_a = torch.optim.SGD(list(net_a.parameters()) + list(score_a.parameters()), lr=0.05)
    opt_b = torch.optim.SGD(list(net_b.parameters()) + list(score_b.parameters()), lr=0.05)

    tr_unbucketed = PpoTrainer(
        cfg, num_players=2, action_space=12, device="cpu",
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=score_a, score_loss_weight=0.5,
        score_targets=lambda ep, seat: [1.0, -1.0] if seat == 0 else [-1.0, 1.0],
        variable_token_dim=0, use_amp=False,
    )
    tr_bucketed = PpoTrainer(
        cfg, num_players=2, action_space=12, device="cpu",
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=score_b, score_loss_weight=0.5,
        score_targets=lambda ep, seat: [1.0, -1.0] if seat == 0 else [-1.0, 1.0],
        variable_token_dim=layout["token_dim"], use_amp=False,
    )

    torch.manual_seed(123)
    m_a = tr_unbucketed.update(net_a, opt_a, eps, step=1, total_steps=10, grad_clip_norm=1.0)
    torch.manual_seed(123)
    m_b = tr_bucketed.update(net_b, opt_b, eps, step=1, total_steps=10, grad_clip_norm=1.0)

    for k in ("policy_loss", "value_loss", "entropy", "magnet_kl", "approx_kl", "score_loss"):
        assert m_b[k] == pytest.approx(m_a[k], abs=1e-4), f"metric {k} mismatch: {m_b[k]} vs {m_a[k]}"
    for (n1, p1), (_, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-4), f"param {n1} diverged"
    for (n1, p1), (_, p2) in zip(score_a.named_parameters(), score_b.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-4), f"score param {n1} diverged"


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="requires >= 2 CUDA GPUs")
@pytest.mark.parametrize("magnet_coef", [0.1, 0.0])
def test_multigpu_ppo_matches_single_gpu_exact_fp32(magnet_coef):
    """Multi-GPU NCCL data-parallel PPO (fp32) must match single-GPU PPO
    parameter-for-parameter, including tiny tail minibatches (< num_gpus)."""
    n_gpus = min(4, torch.cuda.device_count())
    devs = [torch.device(f"cuda:{i}") for i in range(n_gpus)]

    torch.manual_seed(99)
    layout = _make_var_token_layout()
    net_1 = TokenTransformerPVNet(
        layout, policy_dim=12, num_players=2,
        d_model=16, num_layers=2, num_heads=2, ffn_dim=32,
        attention="fused", relative_position_radius=3, anchor_embedding=False,
    ).to(devs[0])
    score_1 = AuxHead(net_1.embedding_dim, 2).to(devs[0])
    net_m = copy.deepcopy(net_1).to(devs[0])
    score_m = copy.deepcopy(score_1).to(devs[0])

    # Deliberately choose sample count that leaves a tiny tail minibatch (< n_gpus)
    eps = _make_fake_episodes(layout, n_eps=10, seed=5)
    cfg = _ppo_cfg(minibatch_size=32, epochs=2, magnet_policy="init", magnet_coef=magnet_coef)

    opt_1 = torch.optim.SGD(list(net_1.parameters()) + list(score_1.parameters()), lr=0.05)
    opt_m = torch.optim.SGD(list(net_m.parameters()) + list(score_m.parameters()), lr=0.05)

    tr_1 = PpoTrainer(
        cfg, num_players=2, action_space=12, device=devs[0],
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=score_1, score_loss_weight=0.5,
        score_targets=lambda ep, seat: [1.0, -1.0] if seat == 0 else [-1.0, 1.0],
        devices=[devs[0]], variable_token_dim=layout["token_dim"], use_amp=False,
    )
    tr_m = PpoTrainer(
        cfg, num_players=2, action_space=12, device=devs[0],
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=score_m, score_loss_weight=0.5,
        score_targets=lambda ep, seat: [1.0, -1.0] if seat == 0 else [-1.0, 1.0],
        devices=devs, variable_token_dim=layout["token_dim"], use_amp=False,
    )

    torch.manual_seed(777)
    m1 = tr_1.update(net_1, opt_1, eps, step=1, total_steps=10, grad_clip_norm=1.0)
    torch.manual_seed(777)
    mm = tr_m.update(net_m, opt_m, eps, step=1, total_steps=10, grad_clip_norm=1.0)

    for k in ("policy_loss", "value_loss", "entropy", "magnet_kl", "approx_kl", "score_loss"):
        assert mm[k] == pytest.approx(m1[k], abs=1e-4), f"metric {k} mismatch: {mm[k]} vs {m1[k]}"
    for (n1, p1), (_, p2) in zip(net_1.named_parameters(), net_m.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-4), f"param {n1} diverged between 1-GPU and {n_gpus}-GPU"
    for (n1, p1), (_, p2) in zip(score_1.named_parameters(), score_m.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-4), f"score param {n1} diverged"
    # Verify magnet state is preserved even when magnet_coef == 0.0
    assert tr_m.state_dict()["magnet_state_dict"] is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_resident_flat_store_matches_cpu_pack():
    """GPU-resident flat token gather (zero CPU packing) must match CPU packing
    parameter-for-parameter on CUDA (single GPU and multi-GPU when available)."""
    n_gpus = min(2, torch.cuda.device_count())
    devs = [torch.device(f"cuda:{i}") for i in range(n_gpus)]

    torch.manual_seed(2025)
    layout = _make_var_token_layout()
    net_cpu_pack = TokenTransformerPVNet(
        layout, policy_dim=12, num_players=2,
        d_model=16, num_layers=2, num_heads=2, ffn_dim=32,
        attention="fused", relative_position_radius=3, anchor_embedding=False,
    ).to(devs[0])
    net_gpu_store = copy.deepcopy(net_cpu_pack).to(devs[0])

    eps = _make_fake_episodes(layout, n_eps=12, seed=19)
    cfg = _ppo_cfg(minibatch_size=28, epochs=2, magnet_policy="init", magnet_coef=0.1)

    opt_a = torch.optim.SGD(net_cpu_pack.parameters(), lr=0.05)
    opt_b = torch.optim.SGD(net_gpu_store.parameters(), lr=0.05)

    tr_cpu_pack = PpoTrainer(
        cfg, num_players=2, action_space=12, device=devs[0],
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        devices=devs, variable_token_dim=layout["token_dim"],
        use_amp=False, use_gpu_store=False,
    )
    tr_gpu_store = PpoTrainer(
        cfg, num_players=2, action_space=12, device=devs[0],
        features_to_tensor=lambda rows: _pad_rows(rows, layout["token_dim"]),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        devices=devs, variable_token_dim=layout["token_dim"],
        use_amp=False, use_gpu_store=True,
    )

    torch.manual_seed(314)
    m_a = tr_cpu_pack.update(net_cpu_pack, opt_a, eps, step=1, total_steps=10, grad_clip_norm=1.0)
    torch.manual_seed(314)
    m_b = tr_gpu_store.update(net_gpu_store, opt_b, eps, step=1, total_steps=10, grad_clip_norm=1.0)

    for k in ("policy_loss", "value_loss", "entropy", "magnet_kl", "approx_kl"):
        assert m_b[k] == pytest.approx(m_a[k], abs=1e-4), f"metric {k} mismatch: {m_b[k]} vs {m_a[k]}"
    for (n1, p1), (_, p2) in zip(net_cpu_pack.named_parameters(), net_gpu_store.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-4), f"param {n1} diverged"


def test_ppo_async_selfplay_pipeline_1step_lag(tmp_path, monkeypatch):
    """End-to-end verification of 1-step lag async selfplay in run_training_loop:
    ping-pong ONNX slots are populated, step 2 reuses step 1's pre-update slot
    (1-step lag), step 3 uses step 1's post-update slot, and checkpoints save."""
    import json
    from pathlib import Path
    import training.pipeline as pl

    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo_root)
    cfg_dir = repo_root / "games" / "carcassonne" / "config"
    train_cfg = json.loads((cfg_dir / "train_transformer_rtok.json").read_text())
    train_cfg["heuristic"] = json.loads((cfg_dir / "heuristic.json").read_text())
    train_cfg["mcts"] = json.loads((cfg_dir / "mcts.json").read_text())

    train_cfg["network"].update(d_model=16, num_layers=1, num_heads=2, ffn_dim=32)
    train_cfg["heuristic_guidance"]["steps"] = 0
    train_cfg["heuristic_guidance"]["hold_steps"] = 0
    train_cfg["heuristic_guidance"]["initial_ratio"] = 0.0
    for k in ("playout_cap", "ema", "symmetry_augmentation", "score_breakdown_head", "score_head"):
        train_cfg["training"].pop(k, None)
    train_cfg["training"].update(
        algorithm="ppo",
        steps=3,
        episodes_per_step=4,
        eval_every=0,
        save_every=10,
        inference_precision="fp32",
        opponent_pool_enabled=False,
        ppo_async_selfplay=True,
        ppo={
            "clip": 0.2,
            "epochs": 1,
            "minibatch_size": 16,
            "gae_lambda": 0.95,
            "value_loss_weight": 0.5,
            "entropy_coef": 0.01,
            "magnet": {"policy": "init", "coef_initial": 0.0, "coef_final": 0.0},
            "policy_temperature": 1.0,
            "target_kl": 0.0,
        },
        selfplay_concurrency={
            "enabled": True,
            "leaf_batch_size": 1,
            "evaluator": {
                "batch_size": 8,
                "batch_timeout_us": 500,
                "max_queue_size": 64,
                "intra_op_num_threads": 1,
                "num_inference_threads": 2,
                "providers": ["CPUExecutionProvider"],
                "devices": [],
            },
        },
    )

    import dinoboard_engine as _eng
    meta = _eng.game_metadata("carcassonne_rtok")
    td = meta["token_layout"]["token_dim"]
    act_space = meta["action_space"]
    seen_calls: list[tuple[int, str]] = []

    def fake_run_selfplay_batch(game_id, model_path, num_episodes, seed, selfplay_cfg, *args, **kwargs):
        seen_calls.append((seed, model_path))
        assert Path(model_path).exists()
        assert "async_slots" in model_path
        rng = np.random.default_rng(seed)
        eps = []
        for _ in range(num_episodes):
            samples = []
            for ply in range(6):
                n_tok = int(rng.integers(4, 9))
                mask = np.zeros(act_space, dtype=np.uint8)
                mask[:4] = 1
                samples.append({
                    "features": np.zeros(n_tok * td, dtype=np.float16),
                    "legal_mask": mask,
                    "action_id": int(rng.integers(0, 4)),
                    "behavior_logp": float(-np.log(4.0)),
                    "behavior_value": 0.0,
                    "player": ply % 2,
                    "policy_sampled": True,
                    "opening_exploration": False,
                    "midgame_start": False,
                    "heuristic_simulations": 0,
                    "simulations": 1,
                    "policy": np.zeros(act_space, dtype=np.float32),
                })
            eps.append({
                "samples": samples,
                "latest_seat": None,
                "rewards": [1.0, -1.0],
                "terminal_z_values": [1.0, -1.0],
                "num_plies": 6,
                "total_plies": 6,
                "plies": 6,
                "guided_plies": 0,
                "final_scores": [10.0, 5.0],
                "opening_exploration_plies": 0,
                "midgame_start_plies": 0,
                "hit_max_plies": False,
                "max_plies_hit": False,
                "tail_solve_attempts": 0,
                "tail_solve_completed": 0,
                "tail_solve_successes": 0,
                "executed_simulations": 6,
            })
        stats = {
            "pool_enabled": False, "n_self_workers": 1, "n_pool_workers": 0,
            "n_self": num_episodes, "n_pool": 0, "dropped": 0,
        }
        return eps, stats

    monkeypatch.setattr(pl, "run_selfplay_batch", fake_run_selfplay_batch)
    monkeypatch.setattr(pl, "export_onnx", lambda net, path, dim: (Path(path).parent.mkdir(parents=True, exist_ok=True), Path(path).write_bytes(b"onnx"), str(path))[-1])

    out_dir = tmp_path / "ppo_async_run"
    game_cfg = {
        "action_space": meta["action_space"],
        "feature_dim": meta["feature_dim"],
        "num_players": meta["num_players"],
        "mcts": train_cfg["mcts"],
    }
    pl.run_training_loop(
        "carcassonne_rtok", game_cfg, train_cfg, out_dir,
        steps=3, episodes_per_step=4, eval_every=0, save_every=10,
        max_workers=2,
    )

    assert len(seen_calls) == 3
    # Step 1 and Step 2 (1-step lag) both read slot_0.onnx; Step 3 reads slot_1.onnx (exported after Step 1)
    assert seen_calls[0][1].endswith("slot_0.onnx")
    assert seen_calls[1][1].endswith("slot_0.onnx")
    assert seen_calls[2][1].endswith("slot_1.onnx")
    assert (out_dir / "checkpoint.pt").exists()


def test_fixed_feature_microbatch_cap_matches_full_batch():
    """Fixed-length (non-token) PVNet with a small microbatch_cap must match
    unsplit full-minibatch updates identically (covers MLP/CNN games)."""
    from training.model import PVNet

    torch.manual_seed(42)
    net_full = PVNet(input_dim=24, policy_dim=10, hidden_layers=[32, 32], num_players=2)
    net_cap = copy.deepcopy(net_full)

    rng = np.random.default_rng(7)
    eps = []
    for ei in range(6):
        samples = []
        for p in range(8):
            mask = np.zeros(10, dtype=np.uint8)
            mask[:5] = 1
            samples.append({
                "features": rng.standard_normal(24).astype(np.float32),
                "legal_mask": mask,
                "action_id": int(rng.integers(0, 5)),
                "behavior_logp": float(-np.log(5.0)),
                "behavior_value": float(rng.uniform(-0.3, 0.3)),
                "player": p % 2,
                "policy_sampled": True,
                "opening_exploration": False,
                "midgame_start": False,
            })
        z0 = 1.0 if ei % 2 == 0 else -1.0
        eps.append({"latest_seat": None, "samples": samples, "terminal_z_values": [z0, -z0]})

    cfg = _ppo_cfg(minibatch_size=24, epochs=2, magnet_policy="init", magnet_coef=0.1)
    opt_full = torch.optim.SGD(net_full.parameters(), lr=0.05)
    opt_cap = torch.optim.SGD(net_cap.parameters(), lr=0.05)

    feats_fn = lambda rows: torch.from_numpy(np.asarray(rows, dtype=np.float32))
    tr_full = PpoTrainer(
        cfg, num_players=2, action_space=10, device="cpu",
        features_to_tensor=feats_fn, score_head=None, score_loss_weight=0.0,
        score_targets=None, variable_token_dim=0, amp_mode="fp32", microbatch_cap=512,
    )
    tr_cap = PpoTrainer(
        cfg, num_players=2, action_space=10, device="cpu",
        features_to_tensor=feats_fn, score_head=None, score_loss_weight=0.0,
        score_targets=None, variable_token_dim=0, amp_mode="fp32", microbatch_cap=7,
    )

    torch.manual_seed(55)
    m_full = tr_full.update(net_full, opt_full, eps, step=1, total_steps=5, grad_clip_norm=1.0)
    torch.manual_seed(55)
    m_cap = tr_cap.update(net_cap, opt_cap, eps, step=1, total_steps=5, grad_clip_norm=1.0)
    tr_full.close()
    tr_cap.close()

    for k in ("policy_loss", "value_loss", "entropy", "magnet_kl", "approx_kl"):
        assert m_cap[k] == pytest.approx(m_full[k], abs=1e-5)
    for (n1, p1), (_, p2) in zip(net_full.named_parameters(), net_cap.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-5), f"param {n1} diverged"


def test_ppo_amp_mode_and_microbatch_validation():
    cfg = _ppo_cfg()
    feats_fn = lambda rows: torch.empty((0, 4))
    tr = PpoTrainer(
        cfg, num_players=2, action_space=4, device="cpu",
        features_to_tensor=feats_fn, score_head=None, score_loss_weight=0.0,
        score_targets=None, amp_mode="auto", microbatch_cap=64,
    )
    assert tr.use_amp is False
    assert tr.microbatch_cap == 64
    tr.close()

    with pytest.raises(ValueError, match="amp_mode"):
        PpoTrainer(
            cfg, num_players=2, action_space=4, device="cpu",
            features_to_tensor=feats_fn, score_head=None, score_loss_weight=0.0,
            score_targets=None, amp_mode="invalid",
        )
    with pytest.raises(ValueError, match="microbatch_cap"):
        PpoTrainer(
            cfg, num_players=2, action_space=4, device="cpu",
            features_to_tensor=feats_fn, score_head=None, score_loss_weight=0.0,
            score_targets=None, microbatch_cap=0,
        )


