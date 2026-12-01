"""End-to-end tests for the modular network registry and unified search framework."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import dinoboard_engine as eng
from training.config import parse_selfplay_search
from training.model import (
    ClsReadout,
    CompositeBiasBuilder,
    DenseValidMaskBuilder,
    GraphSparseMaskBuilder,
    RelationBias,
    RelativePositionBias,
    TokenTransformerPVNet,
    TypePoolReadout,
    create_model_from_config,
    export_onnx,
    register_network,
    registered_networks,
    unregister_network,
)
from training.search_schema import (
    SearchAlgorithmSchema,
    SearchParamSpec,
    register_search_schema,
    registered_search_algorithms,
    unregister_search_schema,
    validate_search_dict,
)


def test_network_registry_custom_network_roundtrip():
    class TinyCustomPVNet(nn.Module):
        def __init__(self, input_dim: int, policy_dim: int, num_players: int, hidden: int = 16):
            super().__init__()
            self.input_dim = input_dim
            self.policy_dim = policy_dim
            self.num_players = num_players
            self.fc = nn.Linear(input_dim, hidden)
            self.pol = nn.Linear(hidden, policy_dim)
            self.val = nn.Linear(hidden, num_players)

        def forward(self, x: torch.Tensor):
            h = torch.relu(self.fc(x))
            return self.pol(h), torch.tanh(self.val(h))

    assert "mlp" in registered_networks()
    assert "token_transformer" in registered_networks()

    def _factory(net_cfg, *, input_dim, policy_dim, num_players, **kwargs):
        return TinyCustomPVNet(input_dim, policy_dim, num_players, hidden=int(net_cfg.get("hidden", 16)))

    register_network("tiny_custom_test_net", _factory)
    try:
        assert "tiny_custom_test_net" in registered_networks()
        with pytest.raises(ValueError, match="already registered"):
            register_network("tiny_custom_test_net", _factory)

        net = create_model_from_config(
            {"type": "tiny_custom_test_net", "hidden": 24},
            input_dim=12,
            policy_dim=9,
            num_players=2,
        )
        assert isinstance(net, TinyCustomPVNet)
        pol, val = net(torch.randn(3, 12))
        assert pol.shape == (3, 9) and val.shape == (3, 2)
    finally:
        unregister_network("tiny_custom_test_net")
        assert "tiny_custom_test_net" not in registered_networks()


def test_token_transformer_modular_components_and_legacy_state_dict():
    meta = eng.game_metadata("carcassonne_rtok_v2")
    tl = meta["token_layout"]
    cfg = {
        "type": "token_transformer",
        "d_model": 32,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "attention": "matmul",
        "relative_position_radius": 6,
        "anchor_embedding": False,
        "value_pool": "type_pool",
    }
    net = create_model_from_config(
        cfg, input_dim=0, policy_dim=meta["action_space"], num_players=meta["num_players"], token_layout=tl
    ).eval()
    assert isinstance(net.mask_builder, GraphSparseMaskBuilder)
    assert isinstance(net.bias_builder, CompositeBiasBuilder)
    assert isinstance(net.bias_builder.builders["rel_pos"], RelativePositionBias)
    assert isinstance(net.bias_builder.builders["relation"], RelationBias)
    assert isinstance(net.readout_head, TypePoolReadout)

    # Simulate a pre-refactor checkpoint with legacy top-level key names.
    modern_sd = net.state_dict()
    legacy_sd = {}
    for k, v in modern_sd.items():
        if k.startswith("bias_builder.builders.rel_pos."):
            legacy_sd[k.replace("bias_builder.builders.rel_pos.", "")] = v.clone()
        elif k.startswith("bias_builder.builders.relation."):
            legacy_sd[k.replace("bias_builder.builders.relation.", "")] = v.clone()
        elif k.startswith("readout_head."):
            legacy_sd[k.replace("readout_head.", "")] = v.clone()
        else:
            legacy_sd[k] = v.clone()

    net2 = create_model_from_config(
        cfg, input_dim=0, policy_dim=meta["action_space"], num_players=meta["num_players"], token_layout=tl
    ).eval()
    net2.load_state_dict(legacy_sd, strict=True)

    # Dense + CLS readout variant (using a dense token_layout without graph_sparse_mask).
    tl_dense = {k: v for k, v in tl.items() if k not in ("graph_sparse_mask", "global_token_types")}
    cfg_cls = {**cfg, "value_pool": "cls"}
    net_cls = create_model_from_config(
        cfg_cls, input_dim=0, policy_dim=meta["action_space"], num_players=meta["num_players"], token_layout=tl_dense
    ).eval()
    assert isinstance(net_cls.mask_builder, DenseValidMaskBuilder)
    assert isinstance(net_cls.readout_head, ClsReadout)

    # Verify numerical parity between modern and legacy-loaded state_dict on a real token tensor.
    tdim = int(tl["token_dim"])
    x = torch.zeros(2, 6 * tdim, dtype=torch.float32)
    x_v = x.view(2, 6, tdim)
    x_v[:, :, 0] = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.float32)  # token type ids
    with torch.no_grad():
        p1, v1 = net(x)
        p2, v2 = net2(x)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)


def test_search_schema_registry_and_td_lambda_ban():
    assert set(["puct", "gumbel", "rollout", "exact_bag"]).issubset(set(registered_search_algorithms()))
    assert set(["puct", "gumbel", "rollout", "exact_bag"]).issubset(set(eng.list_search_algorithms()))

    # TD(lambda) is permanently banned in both Python schema and training config.
    with pytest.raises(ValueError, match="value_target_td_lambda"):
        validate_search_dict({"algorithm": "puct", "value_target_td_lambda": 0.9}, where="test", for_selfplay=True)
    with pytest.raises(ValueError, match="value_target_td_lambda"):
        parse_selfplay_search({"selfplay_search": {"algorithm": "exact_bag", "value_target_td_lambda": 0.85}})

    # Custom Python search schema registration round-trip.
    schema = SearchAlgorithmSchema(
        name="custom_beam_test",
        supports_selfplay=True,
        params={
            "beam_width": SearchParamSpec("int", min_value=1, required_in_selfplay=True),
            "beam_temp": SearchParamSpec("float", min_value=0.0, strict_min=True),
        },
    )
    register_search_schema(schema)
    try:
        out = validate_search_dict(
            {"algorithm": "custom_beam_test", "beam_width": 8, "beam_temp": 0.5},
            where="test",
            for_selfplay=True,
        )
        assert out == {"algorithm": "custom_beam_test", "beam_width": 8, "beam_temp": 0.5}
        with pytest.raises(ValueError, match="unknown key"):
            validate_search_dict(
                {"algorithm": "custom_beam_test", "beam_width": 8, "bogus": 1},
                where="test",
                for_selfplay=True,
            )
        with pytest.raises(ValueError, match="unexpected keys"):
            validate_search_dict(
                {"algorithm": "custom_beam_test", "beam_width": 8, "gumbel_c_scale": 0.1},
                where="test",
                for_selfplay=True,
            )
    finally:
        unregister_search_schema("custom_beam_test")


def test_cpp_unified_search_spec_params_json_and_validation():
    meta = eng.game_metadata("tictactoe")
    net = create_model_from_config(
        {"type": "mlp", "hidden_dims": [32]},
        input_dim=meta["feature_dim"],
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
    ).eval()

    with tempfile.TemporaryDirectory() as td:
        onnx_file = Path(td) / "ttt.onnx"
        export_onnx(net, onnx_file, meta["feature_dim"])
        onnx_path = str(onnx_file)

        # Same algorithm spec works via flat keys OR params_json in BOTH training and inference.
        gumbel_flat = {
            "algorithm": "gumbel",
            "gumbel_num_considered": 4,
            "gumbel_c_visit": 25.0,
            "gumbel_c_scale": 0.2,
            "gumbel_rescale_values": False,
        }
        gumbel_json = {
            "algorithm": "gumbel",
            "params_json": json.dumps({
                "gumbel_num_considered": 4,
                "gumbel_c_visit": 25.0,
                "gumbel_c_scale": 0.2,
                "gumbel_rescale_values": False,
            }),
        }

        # 1) Training (selfplay) produces bit-identical episodes for flat keys vs params_json.
        sp_kwargs = dict(
            game_id="tictactoe",
            seeds=[11, 12],
            latest_model_path=onnx_path,
            pool_paths=[],
            num_self_threads=1,
            num_pool_threads=0,
            simulations=16,
            c_puct=1.4,
            temperature=0.0,
            dirichlet_alpha=0.0,
            dirichlet_epsilon=0.0,
            dirichlet_on_first_n_plies=0,
            max_game_plies=16,
            batch_size=8,
            max_queue_size=64,
            providers=["cpu"],
        )
        out_flat = eng.run_concurrent_selfplay_step(**sp_kwargs, search=gumbel_flat)
        out_json = eng.run_concurrent_selfplay_step(**sp_kwargs, search=gumbel_json)
        for ep1, ep2 in zip(out_flat["episodes"], out_json["episodes"]):
            assert ep1["terminal_z_values"] == ep2["terminal_z_values"]
            assert [s["policy_action_visits"] for s in ep1["samples"]] == [
                s["policy_action_visits"] for s in ep2["samples"]
            ]

        # 2) Inference (GameSession.get_ai_action + run_arena_match) produces identical moves.
        sess1 = eng.GameSession("tictactoe", seed=42, model_path=onnx_path)
        sess2 = eng.GameSession("tictactoe", seed=42, model_path=onnx_path)
        a1 = sess1.get_ai_action(simulations=16, temperature=0.0, search=gumbel_flat)["action"]
        a2 = sess2.get_ai_action(simulations=16, temperature=0.0, search=gumbel_json)["action"]
        assert a1 == a2

        seat_flat = {"model_path": onnx_path, "simulations": 16, "temperature": 0.0, **gumbel_flat}
        seat_json = {"model_path": onnx_path, "simulations": 16, "temperature": 0.0, **gumbel_json}
        m1 = eng.run_arena_match("tictactoe", seed=99, seat_configs=[seat_flat, seat_flat])
        m2 = eng.run_arena_match("tictactoe", seed=99, seat_configs=[seat_json, seat_json])
        assert m1["action_history"] == m2["action_history"]

        # 3) Strict per-algorithm validation across training and inference.
        with pytest.raises((ValueError, RuntimeError), match="unknown"):
            eng.run_concurrent_selfplay_step(**sp_kwargs, search={"algorithm": "puct", "gumbel_num_considered": 4})
        with pytest.raises((ValueError, RuntimeError), match="unknown"):
            sess1.get_ai_action(simulations=8, search={"algorithm": "puct", "bogus_key": 1})
        with pytest.raises((ValueError, RuntimeError), match="selfplay"):
            eng.run_concurrent_selfplay_step(**sp_kwargs, search={"algorithm": "rollout"})
        with pytest.raises((ValueError, RuntimeError), match="value_target_td_lambda"):
            eng.run_concurrent_selfplay_step(**sp_kwargs, search={"algorithm": "puct", "value_target_td_lambda": 0.85})
        with pytest.raises((ValueError, RuntimeError), match="value_target_td_lambda"):
            sess1.get_ai_action(simulations=8, search={"algorithm": "puct", "value_target_td_lambda": 0.85})
