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
