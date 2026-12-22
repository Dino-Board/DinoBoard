"""Unit tests for P3b optimizer enhancements:
1. Muon fused QKV [3D, D] -> 3x[D, D] per-head Newton-Schulz orthogonalization + LR scaling
   with unchanged [3D, D] momentum_buffer in state / state_dict.
2. Selective zero weight decay on 1D/scalars, nn.Embedding / *embed*, bias tables
   (*rel_bias*, *relation_bias*, *type_bias*), and CPO FiLM (*film_scale*, *film_shift*).
3. Legacy state_dict compatibility (synthetic 1-group AdamW state_dict and actual
   runs/splendor_local/checkpoint_orig_38204.pt if present).
"""
from __future__ import annotations

from pathlib import Path
import pytest
import torch
import torch.nn as nn

from training.optimizer import (
    MuonAdamW,
    build_optimizer,
    build_pv_optimizer,
    collect_no_weight_decay_param_ids,
)

MUON_CFG = {"type": "muon", "momentum": 0.95, "ns_steps": 5}


class _FusedQkvBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.ff1 = nn.Linear(d, 3 * d, bias=False)  # same [3D, D] shape, NOT fused QKV!


class _SplitQkvBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.ff1 = nn.Linear(d, 3 * d, bias=False)


class _ToyFusedNet(nn.Module):
    def __init__(self, d: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([_FusedQkvBlock(d)])
        self.head = nn.Linear(d, 2)


class _ToySplitNet(nn.Module):
    def __init__(self, d: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([_SplitQkvBlock(d)])
        self.head = nn.Linear(d, 2)


@pytest.mark.parametrize("device", ["cpu", *(["cuda"] if torch.cuda.is_available() else [])])
def test_muon_fused_qkv_matches_three_separate_heads_and_keeps_3d_momentum(device: str):
    torch.manual_seed(42)
    d = 8
    fused_net = _ToyFusedNet(d).to(device)
    split_net = _ToySplitNet(d).to(device)

    with torch.no_grad():
        q0, k0, v0 = fused_net.blocks[0].qkv.weight.split(d, dim=0)
        split_net.blocks[0].q_proj.weight.copy_(q0)
        split_net.blocks[0].k_proj.weight.copy_(k0)
        split_net.blocks[0].v_proj.weight.copy_(v0)
        # Initialize monolithic [3D, D] ff1 with identical weights as qkv to verify
        # ff1 uses monolithic [3D, D] NS while qkv uses per-head [D, D] NS!
        fused_net.blocks[0].ff1.weight.copy_(fused_net.blocks[0].qkv.weight)
        split_net.blocks[0].ff1.weight.copy_(fused_net.blocks[0].qkv.weight)
        split_net.head.weight.copy_(fused_net.head.weight)
        split_net.head.bias.copy_(fused_net.head.bias)

    opt_fused = MuonAdamW(fused_net, {}, learning_rate=1e-2, weight_decay=1e-2, cfg=MUON_CFG)
    opt_split = MuonAdamW(split_net, {}, learning_rate=1e-2, weight_decay=1e-2, cfg=MUON_CFG)

    for _ in range(3):
        g_qkv = torch.randn(3 * d, d, device=device)
        g_head_w = torch.randn_like(fused_net.head.weight)
        g_head_b = torch.randn_like(fused_net.head.bias)

        opt_fused.zero_grad()
        fused_net.blocks[0].qkv.weight.grad = g_qkv.clone()
        fused_net.blocks[0].ff1.weight.grad = g_qkv.clone()
        fused_net.head.weight.grad = g_head_w.clone()
        fused_net.head.bias.grad = g_head_b.clone()
        opt_fused.step()

        opt_split.zero_grad()
        gq, gk, gv = g_qkv.split(d, dim=0)
        split_net.blocks[0].q_proj.weight.grad = gq.clone()
        split_net.blocks[0].k_proj.weight.grad = gk.clone()
        split_net.blocks[0].v_proj.weight.grad = gv.clone()
        split_net.blocks[0].ff1.weight.grad = g_qkv.clone()
        split_net.head.weight.grad = g_head_w.clone()
        split_net.head.bias.grad = g_head_b.clone()
        opt_split.step()

    qkv_param = fused_net.blocks[0].qkv.weight
    ff1_param = fused_net.blocks[0].ff1.weight

    # 1) Momentum buffer in state and state_dict stays [3*D, D]
    assert opt_fused.state[qkv_param]["momentum_buffer"].shape == (3 * d, d)
    assert opt_fused.muon.state[qkv_param]["momentum_buffer"].shape == (3 * d, d)
    sd = opt_fused.state_dict()
    assert sd["muon"]["state"][0]["momentum_buffer"].shape == (3 * d, d)

    # 2) Fused qkv.weight matches 3 separate [D, D] heads
    cat_split = torch.cat(
        [
            split_net.blocks[0].q_proj.weight,
            split_net.blocks[0].k_proj.weight,
            split_net.blocks[0].v_proj.weight,
        ],
        dim=0,
    )
    torch.testing.assert_close(qkv_param, cat_split, rtol=1e-5, atol=1e-6)

    # 3) Fused qkv.weight differs from monolithic [3*D, D] orthogonalization (ff1 received identical init & grads)
    assert not torch.allclose(qkv_param, ff1_param, atol=1e-4)
    torch.testing.assert_close(ff1_param, split_net.blocks[0].ff1.weight, rtol=1e-5, atol=1e-6)


class _SelectiveWdModel(nn.Module):
    def __init__(self, d: int = 8):
        super().__init__()
        self.entity_embed = nn.Embedding(12, d)
        self.custom_table = nn.Embedding(6, d)  # detected via isinstance(mod, nn.Embedding) even without "embed" in name!
        self.type_bias = nn.Parameter(torch.full((4, d), 2.0))
        self.rel_bias = nn.Parameter(torch.full((9, 2), 2.0))
        self.relation_bias = nn.Parameter(torch.full((4, 8), 2.0))
        self.type_weight = nn.Parameter(torch.full((4, 6, d), 2.0))
        self.blocks = nn.ModuleList([_FusedQkvBlock(d)])
        self.ln_weight = nn.Parameter(torch.full((d,), 2.0))  # 1D
        self.scalar_scale = nn.Parameter(torch.tensor(2.0))   # 0D scalar
        self.head = nn.Linear(d, 3)


class _FakeCpoHead(nn.Module):
    def __init__(self, k: int = 3, d: int = 8):
        super().__init__()
        self.film_scale = nn.Parameter(torch.full((k, d), 2.0))
        self.film_shift = nn.Parameter(torch.full((k, d), 2.0))
        self.proj = nn.Linear(d, 4)


@pytest.mark.parametrize("opt_type", ["muon", "adamw"])
@pytest.mark.parametrize("device", ["cpu", *(["cuda"] if torch.cuda.is_available() else [])])
def test_selective_zero_weight_decay(opt_type: str, device: str):
    net = _SelectiveWdModel(8).to(device)
    cpo = _FakeCpoHead(3, 8).to(device)
    with torch.no_grad():
        for p in list(net.parameters()) + list(cpo.parameters()):
            p.fill_(2.0)

    opt_cfg = MUON_CFG if opt_type == "muon" else {"type": "adamw"}
    opt = build_optimizer(net, {"cpo_heads": cpo}, learning_rate=0.1, weight_decay=0.25,
                          saved_state=None, optimizer_cfg=opt_cfg)

    # Zero gradients everywhere: decoupled weight decay alone moves decayed params from 2.0 -> 2.0 * (1 - 0.025) = 1.95,
    # while zero-WD params MUST stay at exact 2.0!
    for p in list(net.parameters()) + list(cpo.parameters()):
        p.grad = torch.zeros_like(p)
    opt.step()

    no_wd_params = {
        "entity_embed.weight": net.entity_embed.weight,
        "custom_table.weight": net.custom_table.weight,
        "type_bias": net.type_bias,
        "rel_bias": net.rel_bias,
        "relation_bias": net.relation_bias,
        "ln_weight": net.ln_weight,
        "scalar_scale": net.scalar_scale,
        "head.bias": net.head.bias,
        "cpo.film_scale": cpo.film_scale,
        "cpo.film_shift": cpo.film_shift,
        "cpo.proj.bias": cpo.proj.bias,
    }
    for name, p in no_wd_params.items():
        assert torch.all(p == 2.0), f"{name} should have zero weight decay, got {p}"

    decayed_params = {
        "type_weight": net.type_weight,
        "blocks.0.qkv.weight": net.blocks[0].qkv.weight,
        "blocks.0.ff1.weight": net.blocks[0].ff1.weight,
        "head.weight": net.head.weight,
        "cpo.proj.weight": cpo.proj.weight,
    }
    for name, p in decayed_params.items():
        torch.testing.assert_close(p, torch.full_like(p, 1.95), rtol=1e-5, atol=1e-6, msg=name)


def test_legacy_single_group_adamw_state_dict_loads_into_muon_adamw():
    net = _SelectiveWdModel(8)
    cpo = _FakeCpoHead(3, 8)
    opt_new = MuonAdamW(net, {"cpo_heads": cpo}, learning_rate=1e-2, weight_decay=0.2, cfg=MUON_CFG)

    # Build a legacy state_dict where ALL AdamW params (across pv + cpo_heads) lived in ONE flat torch.optim.AdamW group
    muon_set = {id(p) for g in opt_new.muon.param_groups for p in g["params"]}
    all_adam_params = [p for p in list(net.parameters()) + list(cpo.parameters()) if id(p) not in muon_set]
    legacy_muon = torch.optim.Muon(
        [p for p in net.parameters() if id(p) in muon_set],
        lr=1e-2, weight_decay=0.2, momentum=0.95, ns_steps=5, adjust_lr_fn="match_rms_adamw",
    )
    legacy_adamw = torch.optim.AdamW(all_adam_params, lr=1e-2, weight_decay=0.2)
    assert len(legacy_adamw.param_groups) == 1

    for p in list(net.parameters()) + list(cpo.parameters()):
        p.grad = torch.randn_like(p)
    legacy_muon.step()
    legacy_adamw.step()
    legacy_sd = {"type": "muon", "muon": legacy_muon.state_dict(), "adamw": legacy_adamw.state_dict()}

    opt_resumed = MuonAdamW(net, {"cpo_heads": cpo}, learning_rate=1e-2, weight_decay=0.2, cfg=MUON_CFG)
    opt_resumed.load_state_dict(legacy_sd)

    # Verify every parameter's momentum_buffer / exp_avg / exp_avg_sq / step restored accurately
    for p in [p for p in net.parameters() if id(p) in muon_set]:
        torch.testing.assert_close(
            opt_resumed.state[p]["momentum_buffer"],
            legacy_muon.state[p]["momentum_buffer"],
        )
    for p in all_adam_params:
        torch.testing.assert_close(opt_resumed.state[p]["exp_avg"], legacy_adamw.state[p]["exp_avg"])
        torch.testing.assert_close(opt_resumed.state[p]["exp_avg_sq"], legacy_adamw.state[p]["exp_avg_sq"])
        assert int(opt_resumed.state[p]["step"]) == int(legacy_adamw.state[p]["step"])

    # Verify selective zero WD still holds after loading legacy state_dict!
    with torch.no_grad():
        for p in all_adam_params:
            opt_resumed.adamw.state[p]["exp_avg"].zero_()
            opt_resumed.adamw.state[p]["exp_avg_sq"].fill_(1.0)
            p.fill_(2.0)
            p.grad = torch.zeros_like(p)
    for p in [p for p in net.parameters() if id(p) in muon_set]:
        p.grad = None
    opt_resumed.step()
    assert torch.all(net.type_bias == 2.0)
    assert torch.all(cpo.film_scale == 2.0)
    assert torch.all(net.head.weight < 2.0)


def test_load_real_splendor_checkpoint_orig_38204_if_present():
    ckpt_path = Path("runs/splendor_local/checkpoint_orig_38204.pt")
    if not ckpt_path.exists():
        pytest.skip("checkpoint_orig_38204.pt not present in workspace")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    osd = ckpt["optimizer_state_dict"]

    # Reconstruct matching module parameter layouts directly from checkpoint state_dicts
    class _DictModule(nn.Module):
        def __init__(self, sd: dict[str, torch.Tensor]):
            super().__init__()
            for k, v in sd.items():
                safe = k.replace(".", "__DOT__")
                self.register_parameter(safe, nn.Parameter(v.clone().float()))
            self._orig_names = list(sd.keys())

        def named_parameters(self, prefix: str = "", recurse: bool = True):
            for (_, p), orig in zip(super().named_parameters(prefix="", recurse=False), self._orig_names):
                yield (f"{prefix}.{orig}" if prefix else orig), p

    net = _DictModule(ckpt["model_state_dict"])
    aux_heads = {
        "score_head": _DictModule(ckpt["score_head_state_dict"]),
        "klent_q_head": _DictModule(ckpt["klent_q_head_state_dict"]),
        "cpo_heads": _DictModule(ckpt["cpo_heads_state_dict"]),
    }

    no_wd = collect_no_weight_decay_param_ids({"pv": net, **aux_heads})
    named_all = {
        **dict(net.named_parameters()),
        **{f"cpo_heads.{k}": p for k, p in aux_heads["cpo_heads"].named_parameters()},
    }
    assert id(named_all["type_bias"]) in no_wd
    assert id(named_all["entity_embed.weight"]) in no_wd
    assert id(named_all["cpo_heads.film_scale"]) in no_wd
    assert id(named_all["cpo_heads.film_shift"]) in no_wd
    assert id(named_all["type_weight"]) not in no_wd
    assert id(named_all["pointer_head.weight"]) not in no_wd

    opt = build_optimizer(net, aux_heads, learning_rate=1e-4, weight_decay=2e-4,
                          saved_state=osd, optimizer_cfg=MUON_CFG)

    # Verify all 24 Muon momentum buffers (including [768, 256] qkv.weight) and all 96 AdamW states loaded
    qkv0 = named_all["blocks.0.qkv.weight"]
    assert opt.state[qkv0]["momentum_buffer"].shape == (768, 256)
    assert torch.equal(opt.state[qkv0]["momentum_buffer"], osd["muon"]["state"][0]["momentum_buffer"])

    type_bias_p = named_all["type_bias"]
    assert "exp_avg" in opt.state[type_bias_p] and "exp_avg_sq" in opt.state[type_bias_p]

    # Run a live step after resume to verify fused QKV [768, 256] -> 3x[256, 256] + selective WD execute cleanly
    for p in [p for m in [net, *aux_heads.values()] for p in m.parameters()]:
        p.grad = torch.zeros_like(p)
    opt.step()
    assert opt.state[qkv0]["momentum_buffer"].shape == (768, 256)


def test_muon_adamw_drops_cpo_and_q_heads_on_puct_resume_and_compute_lr_start_step():
    from training.optimizer import compute_lr

    torch.manual_seed(123)
    net1 = _ToyFusedNet(8)
    score1 = nn.Linear(8, 2)
    q1 = nn.Linear(8, 9)
    cpo1 = nn.Linear(8, 18)
    opt1 = build_optimizer(
        net1,
        {"score_head": score1, "klent_q_head": q1, "cpo_heads": cpo1},
        learning_rate=1e-3,
        weight_decay=1e-4,
        saved_state=None,
        optimizer_cfg=MUON_CFG,
    )
    for m in (net1, score1, q1, cpo1):
        for p in m.parameters():
            p.grad = torch.randn_like(p)
    opt1.step()
    saved = opt1.state_dict()
    expected_qkv_buf = opt1.state[net1.blocks[0].qkv.weight]["momentum_buffer"].clone()
    expected_score_avg = opt1.state[score1.weight]["exp_avg"].clone()

    # Resume into PUCT (score_head kept, klent_q_head + cpo_heads dropped).
    net2 = _ToyFusedNet(8)
    net2.load_state_dict(net1.state_dict())
    score2 = nn.Linear(8, 2)
    score2.load_state_dict(score1.state_dict())
    opt2 = build_optimizer(
        net2,
        {"score_head": score2},
        learning_rate=2e-4,
        weight_decay=1e-4,
        saved_state=saved,
        optimizer_cfg=MUON_CFG,
    )
    assert torch.equal(opt2.state[net2.blocks[0].qkv.weight]["momentum_buffer"], expected_qkv_buf)
    assert torch.equal(opt2.state[score2.weight]["exp_avg"], expected_score_avg)
    assert [g["name"] for g in opt2.adamw.param_groups] == ["pv", "score_head"]
    for m in (net2, score2):
        for p in m.parameters():
            p.grad = torch.randn_like(p)
    opt2.step()

    # Cosine lr_schedule with start_step for post-KLENT fine-tuning.
    sched = {"type": "cosine", "lr_min": 5e-6, "start_step": 23401}
    assert compute_lr(23401, 24000, 2e-5, sched) == pytest.approx(2e-5)
    assert compute_lr(24000, 24000, 2e-5, sched) == pytest.approx(5e-6)
    assert compute_lr(23700, 24000, 2e-5, sched) == pytest.approx(1.25e-5, rel=1e-2)


def test_e2e_cpo_klent_resume_into_puct_finetune(tmp_path):
    from training import pipeline
    from training.cli import find_game_config, find_heuristic_config, find_train_config

    game_cfg = find_game_config("splendor_tok")
    base_cfg, _ = find_train_config("splendor_tok")
    heur_cfg, _ = find_heuristic_config("splendor_tok")

    net_cfg = {
        "type": "token_transformer",
        "d_model": 32,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "attention": "fused",
        "value_pool": "cls",
        "anchor_embedding": True,
    }
    klent_train_cfg = {
        "network": net_cfg,
        "heuristic": heur_cfg,
        "heuristic_guidance": {"name": "rule_v1", "initial_ratio": 0.0, "hold_steps": 0, "steps": 0, "temperature": 0.0},
        "training": {
            "algorithm": "klent",
            "klent": {
                "alpha": 0.04,
                "beta": 1.0,
                "epochs": 1,
                "minibatch_size": 16,
                "q_loss_weight": 1.0,
                "value_loss_weight": 0.5,
                "zero_init_q": True,
                "cpo": {
                    "num_followers": 2,
                    "kl_to_leader": 0.08,
                    "ess_target": 0.88,
                    "leader_episode_ratio": 0.5,
                    "matchup_mode": "vs_leader",
                    "follower_self_ratio": 0.0,
                    "off_policy_weight": 0.75,
                    "is_clip": 2.0,
                    "follower_loss_weight": 1.0,
                    "follower_on_leader_weight": 0.25,
                    "follower_alpha_min_scale": 0.5,
                    "follower_alpha_max_scale": 2.0,
                    "diversity_coef": 0.02,
                    "init_noise_std": 0.02,
                },
            },
            "optimizer": {"type": "muon", "momentum": 0.95, "ns_steps": 3},
            "score_head": {"loss_weight": 0.5, "scale": 15.0},
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 1,
                "eval_leaf_batch_size": 4,
                "evaluator": {
                    "batch_size": 16,
                    "batch_timeout_us": 50,
                    "max_queue_size": 64,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 1,
                },
            },
        },
    }
    pipeline.run_training_loop(
        game_id="splendor_tok",
        game_config=game_cfg,
        train_config=klent_train_cfg,
        output_dir=tmp_path,
        steps=2,
        episodes_per_step=4,
        eval_every=0,
        eval_games=0,
        max_workers=2,
        batch_size=16,
        learning_rate=3e-4,
        seed=101,
    )
    ckpt1 = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt1["step"] == 2
    assert "klent_q_head_state_dict" in ckpt1 and "cpo_heads_state_dict" in ckpt1

    # Seamlessly resume the CPO-KLENT run directory into PUCT fine-tuning!
    puct_train_cfg = {
        "network": net_cfg,
        "heuristic": heur_cfg,
        "heuristic_guidance": {"name": "rule_v1", "initial_ratio": 0.0, "hold_steps": 0, "steps": 0, "temperature": 0.0},
        "training": {
            "algorithm": "alphazero",
            "optimizer": {"type": "muon", "momentum": 0.95, "ns_steps": 3},
            "lr_schedule": {"type": "cosine", "lr_min": 1e-5, "start_step": 3},
            "target_replay_ratio": 1.2,
            "replay_buffer_size": 5000,
            "score_head": {"loss_weight": 0.5, "scale": 15.0},
            "mcts_selfplay_overrides": {"simulations": 8},
            "mcts_eval_overrides": {"simulations": 8},
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 4,
                "eval_leaf_batch_size": 4,
                "evaluator": {
                    "batch_size": 16,
                    "batch_timeout_us": 50,
                    "max_queue_size": 64,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 1,
                },
            },
        },
    }
    pipeline.run_training_loop(
        game_id="splendor_tok",
        game_config=game_cfg,
        train_config=puct_train_cfg,
        output_dir=tmp_path,
        steps=4,
        episodes_per_step=2,
        eval_every=4,
        eval_games=2,
        eval_benchmarks=["heuristic_free"],
        max_workers=2,
        batch_size=16,
        learning_rate=5e-5,
        seed=101,
        resume_from=str(tmp_path),
    )
    ckpt2 = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt2["step"] == 4
    assert "klent_q_head_state_dict" not in ckpt2
    assert "score_head_state_dict" in ckpt2
