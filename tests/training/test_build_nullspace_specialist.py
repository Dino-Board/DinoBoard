"""CPU unit tests for scripts/build_nullspace_specialist.py (<2s, no C++ engine)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_nullspace_specialist import (  # noqa: E402
    build_nullspace_specialist,
    configure_nullspace_trainable_params,
    main,
)
from training.model import create_model_from_config  # noqa: E402


def _make_synthetic_fixture(tmp_path: Path, *, num_states: int = 32):
    torch.manual_seed(7)
    num_tokens = 6
    token_dim = 10
    policy_dim = 12
    num_players = 2
    token_layout = {
        "num_tokens": num_tokens,
        "token_dim": token_dim,
        "num_token_types": 3,
        "num_entity_ids": 8,
        "num_pointer_heads": 1,
        "token_types": [0, 0, 1, 1, 2, 2],
        "action_token": [0, 1, 2, 3] + [-1] * (policy_dim - 4),
        "action_head": [0, 0, 0, 0] + [-1] * (policy_dim - 4),
        "num_anchor_ids": 0,
        "anchor_action": [],
        "variable_tokens": False,
        "token_positions": False,
    }
    network_cfg = {
        "type": "token_transformer",
        "d_model": 32,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "attention": "matmul",
        "value_pool": "cls",
    }
    train_cfg = {
        "network": network_cfg,
        "training": {
            "score_head": {"loss_weight": 0.5, "scale": 40.0},
            "score_breakdown_head": {"loss_weight": 0.25, "scale": 20.0},
        },
    }
    train_cfg_path = tmp_path / "train.json"
    train_cfg_path.write_text(json.dumps(train_cfg), encoding="utf-8")

    feature_dim = num_tokens * token_dim
    net = create_model_from_config(
        network_cfg,
        input_dim=feature_dim,
        policy_dim=policy_dim,
        num_players=num_players,
        token_layout=token_layout,
    )
    ema_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    # Perturb model_state_dict slightly so we verify ema_state_dict is preferred when present.
    model_sd = {
        k: (v + 0.05 if v.is_floating_point() else v.clone())
        for k, v in ema_sd.items()
    }
    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "step": 1234,
            "model_state_dict": model_sd,
            "ema_state_dict": ema_sd,
        },
        ckpt_path,
    )

    tok = torch.zeros((num_states, num_tokens, token_dim), dtype=torch.float32)
    tok[:, :, 0] = 1.0  # valid
    tok[:, :, 1] = torch.randint(0, 8, (num_states, num_tokens)).float()
    tok[:, :, 2:] = torch.randn(num_states, num_tokens, token_dim - 2)
    # Gate signal in token 0 feature col 2: half positive (>0), half negative (<=0).
    tok[: num_states // 2, 0, 2] = 1.5
    tok[num_states // 2 :, 0, 2] = -1.5
    features = tok.reshape(num_states, feature_dim)

    legal_mask = torch.zeros((num_states, policy_dim), dtype=torch.bool)
    legal_mask[:, :8] = True
    legal_mask[::2, 8:10] = True

    calib_path = tmp_path / "calib.pt"
    torch.save(
        {
            "features": features,
            "legal_mask": legal_mask,
            "feature_dim": feature_dim,
            "action_space": policy_dim,
            "num_players": num_players,
            "token_layout": token_layout,
        },
        calib_path,
    )

    rule_path = tmp_path / "rule_specialist.py"
    rule_path.write_text(
        """import torch

def compute_delta_logits(features: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    delta = torch.zeros_like(legal_mask, dtype=torch.float32)
    play_phase = features[:, 2] > 0.0
    pay_phase = ~play_phase
    delta[play_phase, 0] = 2.5
    delta[pay_phase, 1] = -1.5
    return delta * legal_mask.float()
""",
        encoding="utf-8",
    )

    return {
        "net": net,
        "ema_sd": ema_sd,
        "train_cfg_path": train_cfg_path,
        "ckpt_path": ckpt_path,
        "calib_path": calib_path,
        "rule_path": rule_path,
        "features": features,
        "legal_mask": legal_mask,
        "feature_dim": feature_dim,
        "policy_dim": policy_dim,
        "num_players": num_players,
        "token_layout": token_layout,
    }


def test_freeze_selection_locks_bottom_and_value_heads(tmp_path):
    fx = _make_synthetic_fixture(tmp_path)
    net = fx["net"]
    trainable = configure_nullspace_trainable_params(net, unlock_top_layers=1)

    assert all(
        name.startswith(("blocks.1.", "pointer_head.", "global_policy."))
        for name in trainable
    ), f"Unexpected trainable params: {trainable}"
    assert any(name.startswith("blocks.1.") for name in trainable)
    assert any(name.startswith("pointer_head.") for name in trainable)
    assert any(name.startswith("global_policy.") for name in trainable)

    for name, p in net.named_parameters():
        if name.startswith(("blocks.0.", "value_head.", "readout_head.", "final_norm.", "type_", "entity_embed", "cls")):
            assert not p.requires_grad, f"{name} should be frozen"


def test_cli_synthetic_token_transformer_passes_all_gates(tmp_path):
    fx = _make_synthetic_fixture(tmp_path, num_states=32)
    out_ckpt = tmp_path / "out" / "spec.pt"
    out_onnx = tmp_path / "out" / "spec.onnx"

    rc = main(
        [
            "--train-config", str(fx["train_cfg_path"]),
            "--checkpoint", str(fx["ckpt_path"]),
            "--calib-data", str(fx["calib_path"]),
            "--rule-script", str(fx["rule_path"]),
            "--output-ckpt", str(out_ckpt),
            "--output-onnx", str(out_onnx),
            "--device", "cpu",
        ]
    )
    assert rc == 0
    assert out_ckpt.is_file()
    assert out_onnx.is_file() and out_onnx.stat().st_size > 0
    fp16_onnx = out_onnx.parent / "fp16" / out_onnx.name
    assert fp16_onnx.is_file() and fp16_onnx.stat().st_size > 0

    saved = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert saved["step"] == 1234
    assert set(saved["model_state_dict"].keys()) == set(saved["ema_state_dict"].keys())
    for k in saved["model_state_dict"]:
        assert torch.equal(saved["model_state_dict"][k], saved["ema_state_dict"][k])
        if k.startswith(("blocks.0.", "value_head.", "readout_head.", "final_norm.", "type_")):
            assert torch.equal(saved["model_state_dict"][k], fx["ema_sd"][k]), f"Frozen weight changed: {k}"

    # Verify quality gates directly on saved weights vs input ema_sd.
    net_eval = fx["net"]
    net_eval.eval()
    with torch.no_grad():
        net_eval.load_state_dict(fx["ema_sd"], strict=True)
        orig_logits, orig_val = net_eval(fx["features"])
        net_eval.load_state_dict(saved["model_state_dict"], strict=True)
        new_logits, new_val = net_eval(fx["features"])

    val_rms = float(torch.sqrt(torch.mean((new_val - orig_val) ** 2)).item())
    pos_shift = float((new_logits[:16, 0] - orig_logits[:16, 0]).mean().item())
    neg_shift = float((new_logits[16:, 1] - orig_logits[16:, 1]).mean().item())
    assert val_rms <= 0.005, f"val_rms={val_rms}"
    assert pos_shift > 0.5, f"mean_pos_shift={pos_shift}"
    assert neg_shift < -0.5, f"mean_neg_shift={neg_shift}"


def test_npz_meta_json_and_blend_alpha_offline(tmp_path):
    fx = _make_synthetic_fixture(tmp_path, num_states=32)
    npz_path = tmp_path / "calib.npz"
    np.savez(
        npz_path,
        features=fx["features"].numpy(),
        legal_mask=fx["legal_mask"].numpy(),
    )
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "feature_dim": fx["feature_dim"],
                "action_space": fx["policy_dim"],
                "num_players": fx["num_players"],
                "token_layout": fx["token_layout"],
            }
        ),
        encoding="utf-8",
    )

    out_ckpt = tmp_path / "blended.pt"
    res = build_nullspace_specialist(
        train_config_path=fx["train_cfg_path"],
        checkpoint_path=fx["ckpt_path"],
        calib_data_path=npz_path,
        rule_script_path=fx["rule_path"],
        output_ckpt=out_ckpt,
        meta_json_path=meta_path,
        blend_alpha=0.3,
        steps=100,
        device_spec="cpu",
    )
    assert res["metrics"]["val_rms"] <= 0.005
    assert res["metrics"]["non_target_order_acc"] >= 0.975
    assert out_ckpt.is_file()
