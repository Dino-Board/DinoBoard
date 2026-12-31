"""Neural network model for policy-value prediction."""
from __future__ import annotations

import os
import warnings

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NetworkSpec:
    """Registered PV network builder + optional config validator."""
    name: str
    builder: Callable[..., nn.Module]
    validator: Callable[[dict], None] | None = None


_NETWORK_REGISTRY: dict[str, NetworkSpec] = {}


def register_network(
    name: str,
    builder: Callable[..., nn.Module] | None = None,
    *,
    validator: Callable[[dict], None] | None = None,
    overwrite: bool = False,
):
    """Register a custom PV network under `network.type == name`.

    May be called directly (`register_network("foo", build_foo, validator=val)`)
    or used as a decorator (`@register_network("foo", validator=val)`).
    Builder signature:
        builder(network_cfg: dict, *, input_dim: int, policy_dim: int,
                num_players: int, token_layout: dict | None) -> nn.Module
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"register_network: name must be a non-empty string, got {name!r}")

    def _register(fn: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        if name in _NETWORK_REGISTRY and not overwrite:
            raise ValueError(f"register_network: network type {name!r} is already registered")
        _NETWORK_REGISTRY[name] = NetworkSpec(name=name, builder=fn, validator=validator)
        return fn

    return _register(builder) if builder is not None else _register


def unregister_network(name: str) -> None:
    """Remove a registered PV network type (primarily for tests)."""
    _NETWORK_REGISTRY.pop(name, None)


def registered_networks() -> tuple[str, ...]:
    """Return sorted registered `network.type` names."""
    return tuple(sorted(_NETWORK_REGISTRY))


def _validate_residual_layers(hidden_layers: Sequence[int], block_size: int,
                              *, where: str) -> None:
    if not hidden_layers:
        raise ValueError(f"{where}: hidden_layers empty under residual=true")
    if block_size < 1:
        raise ValueError(f"{where}: block_size must be >= 1, got {block_size}")
    if len(hidden_layers) < block_size:
        raise ValueError(
            f"{where}: residual=true requires len(hidden_layers) >= block_size; "
            f"got len={len(hidden_layers)}, block_size={block_size}")
    if len(hidden_layers) % block_size != 0:
        raise ValueError(
            f"{where}: residual=true requires len(hidden_layers) % block_size == 0; "
            f"got len={len(hidden_layers)}, block_size={block_size}")
    width = hidden_layers[0]
    if any(h != width for h in hidden_layers):
        raise ValueError(
            f"{where}: residual=true requires uniform width across hidden_layers; "
            f"got {list(hidden_layers)}")


_TOKEN_TRANSFORMER_KEYS = ("type", "d_model", "num_layers", "num_heads", "ffn_dim")
_TOKEN_TRANSFORMER_OPTIONAL = ("attention", "relative_position_radius", "anchor_embedding", "value_pool")
_VALUE_POOL_MODES = ("cls", "type_pool")
_ATTENTION_EXPORTS = ("matmul", "fused")


def _validate_mlp_network_config(network_cfg: dict) -> None:
    activation = network_cfg.get("activation", "relu")
    if activation != "relu":
        raise ValueError(
            f"PV network.activation={activation!r} is not supported; only "
            f"'relu' is implemented today.")


def _validate_token_transformer_config(network_cfg: dict) -> None:
    missing = [k for k in _TOKEN_TRANSFORMER_KEYS if k not in network_cfg]
    unknown = sorted(set(network_cfg) - set(_TOKEN_TRANSFORMER_KEYS) - set(_TOKEN_TRANSFORMER_OPTIONAL))
    if missing or unknown:
        raise ValueError(
            f"PV network.type='token_transformer' needs {list(_TOKEN_TRANSFORMER_KEYS)} "
            f"(optional {list(_TOKEN_TRANSFORMER_OPTIONAL)}); missing={missing}, unknown={unknown}")
    attention = network_cfg.get("attention", "matmul")
    if attention not in _ATTENTION_EXPORTS:
        raise ValueError(f"PV network.attention must be one of {list(_ATTENTION_EXPORTS)}, got {attention!r}")
    radius = network_cfg.get("relative_position_radius")
    if radius is not None and (isinstance(radius, bool) or not isinstance(radius, int) or radius < 1):
        raise ValueError(f"PV network.relative_position_radius must be a positive int, got {radius!r}")
    if not isinstance(network_cfg.get("anchor_embedding", True), bool):
        raise ValueError(f"PV network.anchor_embedding must be a bool, got {network_cfg['anchor_embedding']!r}")
    value_pool = network_cfg.get("value_pool", "cls")
    if value_pool not in _VALUE_POOL_MODES:
        raise ValueError(f"PV network.value_pool must be one of {list(_VALUE_POOL_MODES)}, got {value_pool!r}")
    for k in _TOKEN_TRANSFORMER_KEYS[1:]:
        v = network_cfg[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"PV network.{k} must be a positive int, got {v!r}")
    if network_cfg["d_model"] % network_cfg["num_heads"] != 0:
        raise ValueError(
            f"PV network.d_model={network_cfg['d_model']} must be divisible by "
            f"num_heads={network_cfg['num_heads']}")


def _validate_pv_network_config(network_cfg: dict) -> None:
    net_type = network_cfg.get("type", "mlp")
    spec = _NETWORK_REGISTRY.get(net_type)
    if spec is None:
        raise ValueError(
            f"PV network.type={net_type!r} is not supported; expected one of "
            f"{sorted(_NETWORK_REGISTRY)}.")
    if spec.validator is not None:
        spec.validator(network_cfg)


def validate_belief_config(belief_config: dict, *, where: str = "belief.json") -> None:
    if "enabled" in belief_config:
        raise ValueError(
            f"{where}: 'enabled' is not a supported belief config field. "
            f"Belief is enabled by engine capability plus the presence of "
            f"belief.json; remove this field.")
    if "temperature" in belief_config:
        raise ValueError(
            f"{where}: belief.json may not contain 'temperature'. Belief logit "
            f"temperature is fixed at 1.0 in the engine; calibrate the belief "
            f"model during training instead.")
    activation = belief_config["activation"]
    if activation != "relu":
        raise ValueError(
            f"{where}: activation={activation!r} is not supported; only 'relu' "
            f"is implemented today.")
    belief_type = belief_config["type"]
    if belief_type not in BELIEF_TYPES:
        raise ValueError(f"{where}: type={belief_type!r} is not supported; expected one of {sorted(BELIEF_TYPES)}.")
    if belief_type == "autoregressive":
        backbone = belief_config.get("backbone", "mlp")
        if backbone == "token_transformer":
            required = BELIEF_AUTOREGRESSIVE_TOKEN_TRANSFORMER_KEYS
            if "card_tokens" in belief_config and "num_tokens" not in belief_config:
                raise ValueError(f"{where}: type 'autoregressive' with 'card_tokens' needs ['num_tokens'].")
        elif backbone == "mlp":
            required = BELIEF_TYPES["autoregressive"]
        else:
            raise ValueError(
                f"{where}: autoregressive backbone={backbone!r} is not supported; "
                f"expected 'mlp' or 'token_transformer'."
            )
    else:
        required = BELIEF_TYPES[belief_type]
    missing = required - set(belief_config)
    if missing:
        raise ValueError(f"{where}: type {belief_type!r} needs {sorted(missing)}.")
    if belief_type == "autoregressive" and belief_config.get("backbone", "mlp") == "token_transformer":
        for k in ("token_dim", "d_model", "num_layers", "num_heads", "ffn_dim"):
            v = belief_config[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{where}: {k} must be a positive int, got {v!r}.")
        if belief_config["d_model"] % belief_config["num_heads"] != 0:
            raise ValueError(
                f"{where}: d_model={belief_config['d_model']} must be divisible by "
                f"num_heads={belief_config['num_heads']}."
            )
        if "prefix_card_pool" in belief_config:
            pcp = belief_config["prefix_card_pool"]
            if not isinstance(pcp, bool):
                raise ValueError(f"{where}: prefix_card_pool must be a bool, got {pcp!r}.")
            if pcp and "card_tokens" not in belief_config:
                raise ValueError(f"{where}: prefix_card_pool=true requires 'card_tokens'.")
    loss = belief_config["training"]["loss"]
    if (belief_type == "autoregressive") != (loss == BELIEF_SEQUENCE_LOSS):
        raise ValueError(f"{where}: type 'autoregressive' and training.loss {BELIEF_SEQUENCE_LOSS!r} go together; "
                         f"got type={belief_type!r}, loss={loss!r}.")


# Keys each belief net type reads from belief.json (besides activation and training).
BELIEF_TYPES = {
    "mlp": {"architecture", "batch_norm", "residual", "block_size"},
    "per_entity": {"architecture", "embedding_dim"},
    # Sorted hands written one element at a time (engine/core/belief_sequence.h): `architecture`
    # (with batch_norm / residual / block_size) is the trunk that reads the position, `head` the
    # hidden widths of the head that reads [trunk output, prefix] at every step.
    "autoregressive": {"architecture", "batch_norm", "residual", "block_size", "head"},
}

BELIEF_AUTOREGRESSIVE_TOKEN_TRANSFORMER_KEYS = {
    "backbone", "token_dim", "d_model", "num_layers", "num_heads", "ffn_dim", "head"
}

# belief.json::training.loss of the "autoregressive" type (and of no other).
BELIEF_SEQUENCE_LOSS = "sequence_nll"


class ResidualBlock(nn.Module):
    """Pre-add residual block: width-uniform stack of Linear (+optional BN) +
    ReLU between, with skip across the whole stack and ReLU after the add.

    Forward:
        h = ReLU(BN(Linear(x)))                          # block_size-1 times
        h = BN(Linear(h))                                # last linear, no ReLU
        out = ReLU(h + x)
    """

    def __init__(self, width: int, block_size: int, batch_norm: bool):
        super().__init__()
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        layers: list[nn.Module] = []
        for i in range(block_size):
            layers.append(nn.Linear(width, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            if i < block_size - 1:
                layers.append(nn.ReLU())
        self.body = nn.Sequential(*layers)
        self.tail = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.body(x) + x)


def _build_backbone(input_dim: int, hidden_layers: Sequence[int],
                    *, residual: bool, block_size: int, batch_norm: bool,
                    where: str) -> tuple[nn.Sequential, int]:
    """Returns (backbone, out_width). Plain path mirrors the legacy MLP shape;
    residual path projects to the uniform width once, then stacks blocks."""
    layers: list[nn.Module] = []
    if not residual:
        prev = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            prev = h
        return nn.Sequential(*layers), prev

    _validate_residual_layers(hidden_layers, block_size, where=where)
    width = hidden_layers[0]
    layers.append(nn.Linear(input_dim, width))
    if batch_norm:
        layers.append(nn.BatchNorm1d(width))
    layers.append(nn.ReLU())
    num_blocks = len(hidden_layers) // block_size
    for _ in range(num_blocks):
        layers.append(ResidualBlock(width, block_size, batch_norm=batch_norm))
    return nn.Sequential(*layers), width


class PVNet(nn.Module):
    def __init__(self, input_dim: int, policy_dim: int, hidden_layers: list[int],
                 num_players: int = 2,
                 *, residual: bool = False, block_size: int = 2):
        super().__init__()
        self.num_players = num_players
        # PVNet historically has no BN; keep that under both paths.
        self.backbone, out_width = _build_backbone(
            input_dim, hidden_layers,
            residual=residual, block_size=block_size, batch_norm=False,
            where="PVNet")
        self.policy_head = nn.Linear(out_width, policy_dim)
        self.value_head = nn.Sequential(nn.Linear(out_width, num_players), nn.Tanh())
        self.embedding_dim = out_width

    def forward_with_embedding(self, x: torch.Tensor):
        h = self.backbone(x)
        return self.policy_head(h), self.value_head(h), h

    def forward(self, x: torch.Tensor):
        policy, value, _ = self.forward_with_embedding(x)
        return policy, value


class _OrtMultiHeadAttention(torch.autograd.Function):
    """Export-only: emits onnxruntime's fused com.microsoft::MultiHeadAttention
    (q/k/v as [B, S, H*dh], additive bias [B, 1, S, S]). forward() only runs
    while tracing. The TorchScript exporter cannot emit skipped optional
    inputs, so the bias is traced as input 3 and `_place_mha_attention_bias`
    moves it to its real slot (5) after export."""

    @staticmethod
    def forward(ctx, q, k, v, attn_bias, num_heads):
        b, s, d = q.shape
        split = lambda t: t.reshape(b, s, num_heads, d // num_heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=attn_bias)
        return out.transpose(1, 2).reshape(b, s, d)

    @staticmethod
    def symbolic(g, q, k, v, attn_bias, num_heads):
        return g.op("com.microsoft::MultiHeadAttention", q, k, v, attn_bias, num_heads_i=num_heads)


def _place_mha_attention_bias(path: Path) -> None:
    import onnx
    model = onnx.load(str(path))
    nodes = [n for n in model.graph.node if n.op_type == "MultiHeadAttention" and n.domain == "com.microsoft"]
    if not nodes:
        return
    for n in nodes:
        if len(n.input) != 4:
            raise ValueError(f"{n.name}: expected the 4 traced inputs (q, k, v, attn_bias), got {list(n.input)}")
        q, k, v, bias = n.input
        del n.input[:]
        n.input.extend([q, k, v, "", "", bias])
    onnx.save(model, str(path))


class _BucketGather(torch.autograd.Function):
    """F.embedding(index, table) for a small table read by a huge index: the
    gradient is one index_add_, ~3x faster than embedding's sort-based backward."""

    @staticmethod
    def forward(ctx, index, table):
        ctx.save_for_backward(index)
        ctx.table_shape = table.shape
        return F.embedding(index, table)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        rows, cols = ctx.table_shape
        table_grad = grad.new_zeros(rows, cols, dtype=torch.float32).index_add_(
            0, index.reshape(-1), grad.reshape(-1, cols).float())
        return None, table_grad.to(grad.dtype)


class MaskBuilder(nn.Module):
    """Base interface for attention mask builders returning an additive mask
    compatible with SDPA / fused MHA (`[B, 1, 1 or S, S]`)."""

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        key_valid: torch.Tensor,
        *,
        rel_count: torch.Tensor | None = None,
        attn_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class DenseValidMaskBuilder(MaskBuilder):
    """Standard full self-attention mask that only blocks padded invalid keys."""

    def __init__(self, *, all_tokens_valid: bool = False):
        super().__init__()
        self.all_tokens_valid = bool(all_tokens_valid)

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        key_valid: torch.Tensor,
        *,
        rel_count: torch.Tensor | None = None,
        attn_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        if self.all_tokens_valid and not torch.onnx.is_in_onnx_export():
            return None
        kv = key_valid.to(attn_dtype) if (attn_dtype is not None and not torch.onnx.is_in_onnx_export()) else key_valid
        mask = ((1.0 - kv) * -1e4)[:, None, None, :]
        return mask.to(attn_dtype) if attn_dtype is not None else mask


class GraphSparseMaskBuilder(MaskBuilder):
    """Star-global + relation-edge + spatial-neighborhood (Manhattan or axial hex)
    additive sparse attention mask, ONNX fp16 safe."""

    def __init__(
        self,
        *,
        global_token_types: int = 0,
        token_positions: bool = False,
        graph_sparse_hex_radius: int = 0,
        max_tokens: int = 1024,
    ):
        super().__init__()
        self.global_token_types = int(global_token_types)
        self.token_positions = bool(token_positions)
        self.graph_sparse_hex_radius = int(graph_sparse_hex_radius)
        # Pure-float identity slice buffer (avoids bool/int ops in ONNX fp16 export).
        self.register_buffer("_eye_buf", torch.eye(max_tokens), persistent=False)

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        key_valid: torch.Tensor,
        *,
        rel_count: torch.Tensor | None = None,
        attn_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        n = tok.shape[1]
        base_mask = ((1.0 - key_valid) * -1e4)[:, None, None, :]
        if attn_dtype is not None:
            base_mask = base_mask.to(attn_dtype)
        eye = self._eye_buf[:n, :n].unsqueeze(0)
        allowed_tok = eye.to(attn_dtype) if attn_dtype is not None else eye
        if self.global_token_types > 0 and kinds is not None:
            is_glob = kinds[:, :, :self.global_token_types].sum(dim=-1)
            if attn_dtype is not None:
                is_glob = is_glob.to(attn_dtype)
            allowed_tok = allowed_tok + is_glob.unsqueeze(2) + is_glob.unsqueeze(1)
        if rel_count is not None:
            allowed_tok = allowed_tok + (rel_count.to(attn_dtype) if attn_dtype is not None else rel_count)
        if self.token_positions:
            grp = tok[:, :, 4]
            has = grp.clamp(0.0, 1.0)
            px = tok[:, :, 5]
            py = tok[:, :, 6]
            dx = px.unsqueeze(2) - px.unsqueeze(1)
            dy = py.unsqueeze(2) - py.unsqueeze(1)
            same_grp = (1.0 - (grp.unsqueeze(2) - grp.unsqueeze(1)).abs()).clamp(0.0, 1.0)
            both = has.unsqueeze(2) * has.unsqueeze(1) * same_grp
            if self.graph_sparse_hex_radius > 0:
                # Axial hex distance: (|dq| + |dr| + |dq + dr|) / 2 (pure float, fp16 ONNX safe).
                dist = (dx.abs() + dy.abs() + (dx + dy).abs()) * 0.5
                adj = (float(self.graph_sparse_hex_radius + 1) - dist).clamp(0.0, 1.0) * both
            else:
                dist = dx.abs() + dy.abs()
                adj = (2.0 - dist).clamp(0.0, 1.0) * both
            if attn_dtype is not None:
                adj = adj.to(attn_dtype)
            allowed_tok = allowed_tok + adj
        allowed_tok = allowed_tok.clamp(0.0, 1.0)
        allowed = F.pad(allowed_tok, (1, 0, 1, 0), value=1.0)
        # Only mask valid keys so additive mask never double-adds past -1e4 in fp16.
        kv = (key_valid.to(attn_dtype) if attn_dtype is not None else key_valid)[:, None, :]
        sparse_mask = (((1.0 - allowed) * kv) * -1e4).unsqueeze(1)
        return base_mask + sparse_mask


class BiasBuilder(nn.Module):
    """Base interface for pairwise attention bias builders returning
    `(attn_bias [B, H, S, S], aux_dict)`."""

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        *,
        attn_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError


class RelativePositionBias(BiasBuilder):
    """T5-style shared per-head relative 2D offset bias over CLS + tokens."""

    def __init__(self, rel_radius: int, num_heads: int):
        super().__init__()
        self.rel_radius = int(rel_radius)
        self.rel_bias = nn.Parameter(torch.zeros((2 * self.rel_radius + 1) ** 2 + 1, num_heads))

    def relative_index(self, tok: torch.Tensor) -> torch.Tensor:
        """[B, S, S] bucket per (query, key) pair over CLS + tokens: 0 when
        either side has no position or belongs to a different board group
        (col 4: 0 = unpositioned, 1 = board 1, 2 = board 2, ...), else
        1 + the clipped (dx, dy) cell. Arithmetic stays in float (exact for
        small integers, also in fp16) so the exported graph has no bool or
        integer ops besides the final cast."""
        r = float(self.rel_radius)
        pos = torch.cat([tok.new_zeros(tok.shape[0], 1, 3), tok[:, :, 4:7]], dim=1)
        grp, px, py = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]
        has = grp.clamp(0.0, 1.0)
        same_grp = (1.0 - (grp[:, :, None] - grp[:, None, :]).abs()).clamp(0.0, 1.0)
        dx = torch.clamp(px[:, :, None] - px[:, None, :], -r, r) + r
        dy = torch.clamp(py[:, :, None] - py[:, None, :], -r, r) + r
        both = has[:, :, None] * has[:, None, :] * same_grp
        return ((dx * (2.0 * r + 1.0) + dy + 1.0) * both).long()

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        *,
        attn_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if torch.onnx.is_in_onnx_export():
            rel_idx = self.relative_index(tok)
            rel_b = F.embedding(rel_idx, self.rel_bias)
        else:
            with torch.no_grad():
                rel_idx = self.relative_index(tok)
            rel_table = self.rel_bias.to(attn_dtype) if attn_dtype is not None else self.rel_bias
            rel_b = _BucketGather.apply(rel_idx, rel_table)
        return rel_b.permute(0, 3, 1, 2), {}


class RelationBias(BiasBuilder):
    """Per-(query_type, key_type, head) bias weighted by token relation links."""

    def __init__(
        self,
        *,
        relation_key: int,
        link_column: int,
        link_count: int,
        max_id: int,
        num_types: int,
        num_heads: int,
        feat_offset: int,
        token_dim: int,
    ):
        super().__init__()
        cols = [relation_key, *range(link_column, link_column + link_count)]
        if link_count < 1 or max_id < 1 or len(set(cols)) != len(cols) or \
                not all(feat_offset <= c < token_dim for c in cols):
            raise ValueError(
                f"bad relation columns: key {relation_key}, links {link_column}..{link_column + link_count - 1}, "
                f"max id {max_id}, features [{feat_offset}, {token_dim})")
        self.relation_key = int(relation_key)
        self.relation_links = list(range(link_column, link_column + link_count))
        self.num_heads = int(num_heads)
        feat_dim = token_dim - feat_offset
        mask = torch.ones(feat_dim)
        mask[[c - feat_offset for c in cols]] = 0.0
        self.register_buffer("relation_feature_mask", mask, persistent=False)
        onehot = torch.eye(max_id + 1)
        onehot[0, 0] = 0.0  # id 0 = none
        self.register_buffer("relation_onehot", onehot, persistent=False)
        self.relation_bias = nn.Parameter(torch.zeros(num_types, num_types * num_heads))

    def mask_features(self, feats: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return feats * self.relation_feature_mask.to(dtype)

    def compute_bias_and_count(
        self, tok: torch.Tensor, kinds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ([B, H, S+1, S+1] bias over CLS+tokens, [B, S, S] link count)."""
        if torch.onnx.is_in_onnx_export():
            table = self.relation_onehot.to(tok.dtype)
            c0, c1 = self.relation_links[0], self.relation_links[-1] + 1
            if self.relation_key == c0 - 1:
                # Single contiguous slice + Cast instead of (1 + K) separate Casts.
                all_ids = tok[:, :, self.relation_key:c1].long()
                key = table[all_ids[:, :, 0]]
                links = table[all_ids[:, :, 1]]
                for k in range(2, all_ids.shape[2]):
                    links = links + table[all_ids[:, :, k]]
            else:
                key = table[tok[:, :, self.relation_key].long()]
                link_ids = tok[:, :, c0:c1].long()
                links = table[link_ids[:, :, 0]]
                for k in range(1, link_ids.shape[2]):
                    links = links + table[link_ids[:, :, k]]
            count = torch.matmul(links, key.transpose(1, 2))
            count = count + count.transpose(1, 2)
            b, s, t = kinds.shape
            weight = torch.matmul(kinds, self.relation_bias.to(tok.dtype)).reshape(b, s, t, self.num_heads)
            pair = torch.matmul(weight.permute(0, 3, 1, 2), kinds.transpose(1, 2).unsqueeze(1))
            return F.pad(pair * count.unsqueeze(1), (1, 0, 1, 0)), count

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (tok.is_cuda and torch.is_autocast_enabled("cuda"))
            else tok.dtype
        )
        with torch.no_grad():
            key_ids = tok[:, :, self.relation_key].long()
            first_link = self.relation_links[0]
            last_link = self.relation_links[-1] + 1
            link_ids = tok[:, :, first_link:last_link].long()
            b, s = key_ids.shape
            max_id = self.relation_onehot.shape[0]
            links = torch.zeros(b, s, max_id, device=tok.device, dtype=compute_dtype)
            links.scatter_add_(2, link_ids, torch.ones_like(link_ids, dtype=compute_dtype))
            links[:, :, 0] = 0
            key = self.relation_onehot.to(compute_dtype)[key_ids]
            count = torch.matmul(links, key.transpose(1, 2))
            count = count + count.transpose(1, 2)
        b, s, t = kinds.shape
        kinds_c = kinds.to(compute_dtype)
        weight = torch.matmul(kinds_c, self.relation_bias.to(compute_dtype)).reshape(b, s, t, self.num_heads)
        pair = torch.matmul(weight.permute(0, 3, 1, 2), kinds_c.transpose(1, 2).unsqueeze(1))
        return F.pad(pair * count.unsqueeze(1), (1, 0, 1, 0)), count

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        *,
        attn_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert kinds is not None
        bias, count = self.compute_bias_and_count(tok, kinds)
        return bias, {"rel_count": count}


class CompositeBiasBuilder(nn.Module):
    """Accumulates any number of orthogonal `BiasBuilder` components additively."""

    def __init__(self, builders: dict[str, BiasBuilder] | None = None):
        super().__init__()
        self.builders = nn.ModuleDict(builders or {})

    def __bool__(self) -> bool:
        return len(self.builders) > 0

    def forward(
        self,
        tok: torch.Tensor,
        kinds: torch.Tensor | None,
        *,
        attn_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        total_bias: torch.Tensor | None = None
        aux: dict[str, torch.Tensor] = {}
        for builder in self.builders.values():
            b, b_aux = builder(tok, kinds, attn_dtype=attn_dtype)
            total_bias = b if total_bias is None else (total_bias + b)
            aux.update(b_aux)
        return total_bias, aux


class ReadoutHead(nn.Module):
    """Base interface for global embedding readout from post-norm tokens."""

    def forward(
        self,
        h: torch.Tensor,
        *,
        kinds: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        n: int = 0,
    ) -> torch.Tensor:
        raise NotImplementedError


class ClsReadout(ReadoutHead):
    """Reads the learned CLS token at index 0."""

    def forward(
        self,
        h: torch.Tensor,
        *,
        kinds: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        n: int = 0,
    ) -> torch.Tensor:
        return h[:, 0]


class TypePoolReadout(ReadoutHead):
    """Per-token-type valid sum pooling concatenated with CLS and projected."""

    def __init__(self, num_types: int, d_model: int):
        super().__init__()
        pool_in = (1 + num_types) * d_model
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(pool_in),
            nn.Linear(pool_in, 2 * d_model), nn.ReLU(),
            nn.Linear(2 * d_model, d_model), nn.ReLU(),
        )

    def forward(
        self,
        h: torch.Tensor,
        *,
        kinds: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        n: int = 0,
    ) -> torch.Tensor:
        assert kinds is not None and valid is not None
        tok_h = h[:, 1:1 + n]
        valid_kinds = kinds * valid.unsqueeze(-1)
        if not torch.onnx.is_in_onnx_export() and valid_kinds.dtype != tok_h.dtype:
            valid_kinds = valid_kinds.to(tok_h.dtype)
        pooled = torch.matmul(valid_kinds.transpose(1, 2), tok_h) * 0.125
        return self.pool_proj(torch.cat([h[:, 0], pooled.flatten(1)], dim=-1))


class _TransformerBlock(nn.Module):
    """Pre-LN self-attention block over a token set of `num_tokens` tokens, or
    of any length when `num_tokens` is None. Consumes the unified interface
    `(x, attn_mask, attn_bias)`. Trains with scaled_dot_product_attention;
    `attention` picks the exported graph: "matmul" (plain ONNX ops) or "fused"
    (onnxruntime contrib op, needs a [B, 1 or H, S, S] additive bias)."""

    def __init__(self, num_tokens: int | None, d_model: int, num_heads: int, ffn_dim: int,
                 attention: str = "matmul"):
        super().__init__()
        if attention not in _ATTENTION_EXPORTS:
            raise ValueError(f"attention must be one of {list(_ATTENTION_EXPORTS)}, got {attention!r}")
        self.attention = attention
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, d_model)
        self.act = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        bias_expanded: bool = False,
    ) -> torch.Tensor:
        n = x.shape[1] if self.num_tokens is None else self.num_tokens
        h, dh = self.num_heads, self.head_dim
        if attn_mask is None:
            combined_bias = attn_bias
        elif attn_bias is None:
            combined_bias = attn_mask
        else:
            combined_bias = attn_mask + attn_bias
        qkv = self.qkv(self.ln1(x))
        if torch.onnx.is_in_onnx_export() and self.attention == "fused":
            assert combined_bias is not None
            q, k, v = qkv.split(h * dh, dim=-1)
            bias_4d = combined_bias if bias_expanded else combined_bias.expand(-1, -1, n, -1)
            out = _OrtMultiHeadAttention.apply(q, k, v, bias_4d, h)
        else:
            qkv = qkv.reshape(-1, n, 3, h, dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if torch.onnx.is_in_onnx_export():
                scores = torch.matmul(q, k.transpose(-1, -2)) * (dh ** -0.5)
                if combined_bias is not None:
                    scores = scores + combined_bias
                out = torch.matmul(torch.softmax(scores, dim=-1), v)
            else:
                sdpa_mask = combined_bias.to(q.dtype) if combined_bias is not None else None
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
            out = out.permute(0, 2, 1, 3).reshape(-1, n, h * dh)
        x = x + self.proj(out)
        return x + self.ff2(self.act(self.ff1(self.ln2(x))))


class TokenTransformerPVNet(nn.Module):
    """Set transformer over the encoder's TokenLayout (engine/core/feature_encoder.h),
    composed from orthogonal `MaskBuilder`, `BiasBuilder`, and `ReadoutHead`
    components feeding uniform `_TransformerBlock(x, attn_mask, attn_bias)` layers."""

    def __init__(self, token_layout: dict, policy_dim: int, num_players: int, *,
                 d_model: int, num_layers: int, num_heads: int, ffn_dim: int,
                 attention: str = "matmul", relative_position_radius: int | None = None,
                 anchor_embedding: bool = True, value_pool: str = "cls",
                 mask_builder: MaskBuilder | None = None,
                 bias_builder: CompositeBiasBuilder | None = None,
                 readout_head: ReadoutHead | None = None):
        super().__init__()
        self.num_players = num_players
        self.num_heads = num_heads
        self.variable_tokens = bool(token_layout.get("variable_tokens", False))
        self.token_positions = bool(token_layout.get("token_positions", False))
        if self.token_positions and not self.variable_tokens:
            raise ValueError("token_positions requires a variable_tokens layout")
        if self.token_positions != (relative_position_radius is not None):
            raise ValueError(
                "network.relative_position_radius must be set exactly when the token layout has "
                f"token_positions (token_positions={self.token_positions}, "
                f"relative_position_radius={relative_position_radius!r})")
        self.rel_radius = relative_position_radius
        self.num_tokens = None if self.variable_tokens else int(token_layout["num_tokens"])
        self.token_dim = int(token_layout["token_dim"])
        num_types = int(token_layout["num_token_types"])
        num_entities = int(token_layout["num_entity_ids"])
        num_ptr_heads = int(token_layout["num_pointer_heads"])
        token_types = list(token_layout["token_types"])
        action_token = list(token_layout["action_token"])
        action_head = list(token_layout["action_head"])
        if self.variable_tokens:
            if any(t >= 0 for t in action_token) or any(hd >= 0 for hd in action_head):
                raise ValueError("variable_tokens layouts bind actions by anchor only "
                                 "(action_token / action_head must all be -1)")
        elif len(token_types) != self.num_tokens:
            raise ValueError(f"token_types has {len(token_types)} entries, expected {self.num_tokens}")
        if len(action_token) != policy_dim or len(action_head) != policy_dim:
            raise ValueError(
                f"action_token/action_head lengths {len(action_token)}/{len(action_head)} "
                f"!= policy_dim {policy_dim}")

        self.num_anchors = int(token_layout.get("num_anchor_ids", 0))
        anchor_action = list(token_layout.get("anchor_action", []))
        if len(anchor_action) != self.num_anchors * num_ptr_heads:
            raise ValueError(
                f"anchor_action has {len(anchor_action)} entries, expected "
                f"num_anchor_ids*num_pointer_heads = {self.num_anchors * num_ptr_heads}")

        if not anchor_embedding and not self.num_anchors:
            raise ValueError("network.anchor_embedding=false needs a layout with anchors")
        self.anchor_embedding = bool(self.num_anchors) and anchor_embedding
        self.feat_offset = 7 if self.token_positions else 4 if self.variable_tokens else 3 if self.num_anchors else 2
        self.reads_anchor = self.variable_tokens or bool(self.num_anchors)
        feat_dim = self.token_dim - self.feat_offset
        if self.variable_tokens:
            # One-hot rows gathered by type id: onnxconverter_common's fp16 pass
            # mistypes a bool -> float Cast, so the one-hot must not come from a comparison.
            self.register_buffer("type_onehot", torch.eye(num_types), persistent=False)
        else:
            # One matmul per token type over its slots, then permute back to slot
            # order: a per-slot weight gather lowers to num_tokens tiny matmuls.
            type_slots = [[s for s, t in enumerate(token_types) if t == k] for k in range(num_types)]
            if any(not 0 <= t < num_types for t in token_types):
                raise ValueError(f"token_types must lie in [0, {num_types})")
            self.present_types = [k for k in range(num_types) if type_slots[k]]
            for k in self.present_types:
                self.register_buffer(f"type_slots_{k}", torch.tensor(type_slots[k], dtype=torch.long),
                                     persistent=False)
            grouped = [s for k in self.present_types for s in type_slots[k]]
            slot_order = [0] * self.num_tokens
            for pos, s in enumerate(grouped):
                slot_order[s] = pos
            self.register_buffer("slot_order", torch.tensor(slot_order, dtype=torch.long), persistent=False)
        self.num_types = num_types

        # --- Composable BiasBuilder ---
        self.relation_key = int(token_layout.get("relation_key_column", -1))
        if bias_builder is not None:
            self.bias_builder = bias_builder
        else:
            builders: dict[str, BiasBuilder] = {}
            if self.token_positions:
                builders["rel_pos"] = RelativePositionBias(self.rel_radius, num_heads)
            if self.relation_key >= 0:
                if not self.variable_tokens:
                    raise ValueError("token relations need a variable_tokens layout")
                builders["relation"] = RelationBias(
                    relation_key=self.relation_key,
                    link_column=int(token_layout["relation_link_column"]),
                    link_count=int(token_layout["relation_link_count"]),
                    max_id=int(token_layout["relation_max_id"]),
                    num_types=num_types,
                    num_heads=num_heads,
                    feat_offset=self.feat_offset,
                    token_dim=self.token_dim,
                )
            self.bias_builder = CompositeBiasBuilder(builders)

        # --- Composable MaskBuilder ---
        self.graph_sparse_mask = bool(token_layout.get("graph_sparse_mask", False))
        self.global_token_types = int(token_layout.get("global_token_types", 0))
        self.graph_sparse_hex_radius = int(token_layout.get("graph_sparse_hex_radius", 0))
        if mask_builder is not None:
            self.mask_builder = mask_builder
        elif self.graph_sparse_mask:
            if not self.variable_tokens:
                raise ValueError("graph_sparse_mask requires a variable_tokens layout")
            self.mask_builder = GraphSparseMaskBuilder(
                global_token_types=self.global_token_types,
                token_positions=self.token_positions,
                graph_sparse_hex_radius=self.graph_sparse_hex_radius,
            )
        else:
            self.mask_builder = DenseValidMaskBuilder()

        # --- Composable ReadoutHead ---
        self.value_pool = str(value_pool)
        if readout_head is not None:
            self.readout_head = readout_head
        elif self.value_pool == "type_pool":
            if not self.variable_tokens:
                raise ValueError("TokenTransformerPVNet: value_pool='type_pool' requires variable_tokens")
            self.readout_head = TypePoolReadout(num_types, d_model)
        elif self.value_pool == "cls":
            self.readout_head = ClsReadout()
        else:
            raise ValueError(f"TokenTransformerPVNet: unknown value_pool {self.value_pool!r}")

        self.type_weight = nn.Parameter(torch.randn(num_types, feat_dim, d_model) * feat_dim ** -0.5)
        self.type_bias = nn.Parameter(torch.zeros(num_types, d_model))
        self.entity_embed = nn.Embedding(num_entities, d_model, padding_idx=0)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        # onnxruntime's memory-efficient attention kernel takes an additive
        # bias only when the fp16 sequence length is a multiple of 8; the
        # padding tokens are masked keys and their outputs are never read.
        # Variable-length inputs arrive padded that way (padded_token_count).
        self.attention = attention
        self.seq_pad = -(self.num_tokens + 1) % 8 if attention == "fused" and not self.variable_tokens else 0
        block_tokens = None if self.variable_tokens else self.num_tokens + 1 + self.seq_pad
        self.blocks = nn.ModuleList(
            _TransformerBlock(block_tokens, d_model, num_heads, ffn_dim, attention)
            for _ in range(num_layers))
        self.final_norm = nn.LayerNorm(d_model)
        self.pointer_head = nn.Linear(d_model, num_ptr_heads)
        self.global_policy = nn.Linear(d_model, policy_dim)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, num_players), nn.Tanh())
        self.embedding_dim = d_model

        ptr_index, ptr_mask = [], []
        for a, (t, hd) in enumerate(zip(action_token, action_head)):
            if (t < 0) != (hd < 0):
                raise ValueError(f"action {a}: action_token={t} / action_head={hd} must both be -1 or both set")
            if (self.num_tokens is not None and t >= self.num_tokens) or hd >= num_ptr_heads:
                raise ValueError(f"action {a}: token {t} / head {hd} out of range")
            ptr_mask.append(t >= 0)
            ptr_index.append((t + 1) * num_ptr_heads + hd if t >= 0 else 0)
        self.has_static_ptr = any(ptr_mask)
        self.register_buffer("ptr_index", torch.tensor(ptr_index, dtype=torch.long), persistent=False)
        self.register_buffer("ptr_mask", torch.tensor(ptr_mask, dtype=torch.bool), persistent=False)

        if self.anchor_embedding:
            self.anchor_embed = nn.Embedding(self.num_anchors + 1, d_model, padding_idx=0)
        if self.num_anchors:
            anchor_index = [0] * policy_dim
            anchor_mask = [False] * policy_dim
            for i, a in enumerate(anchor_action):
                if a < 0:
                    continue
                if a >= policy_dim:
                    raise ValueError(f"anchor_action[{i}] = {a} out of range")
                if ptr_mask[a] or anchor_mask[a]:
                    raise ValueError(f"action {a} is bound more than once (static and/or anchor)")
                anchor_mask[a] = True
                anchor_index[a] = i
            self.register_buffer("anchor_index", torch.tensor(anchor_index, dtype=torch.long), persistent=False)
            self.register_buffer("anchor_mask", torch.tensor(anchor_mask, dtype=torch.bool), persistent=False)

    # --- Backward-compatible property views & legacy state_dict remapping ---
    @property
    def rel_bias(self) -> nn.Parameter:
        return self.bias_builder.builders["rel_pos"].rel_bias

    @property
    def relation_bias(self) -> nn.Parameter:
        return self.bias_builder.builders["relation"].relation_bias

    @property
    def relation_onehot(self) -> torch.Tensor:
        return self.bias_builder.builders["relation"].relation_onehot

    @property
    def relation_links(self) -> list[int]:
        return self.bias_builder.builders["relation"].relation_links

    @property
    def pool_proj(self) -> nn.Sequential:
        return self.readout_head.pool_proj

    def _relation_bias(self, tok: torch.Tensor, kinds: torch.Tensor) -> torch.Tensor:
        bias, _ = self.bias_builder.builders["relation"].compute_bias_and_count(tok, kinds)
        return bias

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Remap pre-refactor flat parameter names (rel_bias, relation_bias, pool_proj.*)
        # so existing checkpoints load seamlessly into the modular component hierarchy.
        remaps = [
            (prefix + "rel_bias", prefix + "bias_builder.builders.rel_pos.rel_bias"),
            (prefix + "relation_bias", prefix + "bias_builder.builders.relation.relation_bias"),
        ]
        for old_k, new_k in remaps:
            if old_k in state_dict and new_k not in state_dict:
                state_dict[new_k] = state_dict.pop(old_k)
        old_pool_prefix = prefix + "pool_proj."
        new_pool_prefix = prefix + "readout_head.pool_proj."
        for k in list(state_dict.keys()):
            if k.startswith(old_pool_prefix):
                nk = new_pool_prefix + k[len(old_pool_prefix):]
                if nk not in state_dict:
                    state_dict[nk] = state_dict.pop(k)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: torch.Tensor):
        policy, value, _ = self.forward_with_embedding(x)
        return policy, value

    def forward_tokens(self, x: torch.Tensor):
        if self.variable_tokens:
            tok = x.reshape(x.shape[0], -1, self.token_dim)
            n = tok.shape[1]
        else:
            tok = x.reshape(-1, self.num_tokens, self.token_dim)
            n = self.num_tokens
        valid = tok[:, :, 0]
        entity = tok[:, :, 1].long()
        feats = tok[:, :, self.feat_offset:]
        rel_module = self.bias_builder.builders["relation"] if "relation" in self.bias_builder.builders else None
        if rel_module is not None:
            feats = rel_module.mask_features(feats, tok.dtype)
        kinds: torch.Tensor | None = None
        if self.variable_tokens:
            kind_idx = tok[:, :, 3].long()
            kinds = self.type_onehot.to(tok.dtype)[kind_idx]
            if torch.onnx.is_in_onnx_export():
                h = ((feats.unsqueeze(2) * kinds.unsqueeze(3)).flatten(2) @ self.type_weight.flatten(0, 1)
                     + kinds @ self.type_bias)
            else:
                bs, seq_len, feat_dim = feats.shape
                d_model = self.type_weight.shape[2]
                w_dtype = (
                    torch.get_autocast_dtype("cuda")
                    if (feats.is_cuda and torch.is_autocast_enabled("cuda"))
                    else self.type_weight.dtype
                )
                flat_feats = feats.reshape(bs * seq_len, feat_dim).to(w_dtype)
                flat_kinds = kind_idx.reshape(bs * seq_len)
                if (
                    feats.is_cuda
                    and w_dtype == torch.bfloat16
                    and hasattr(torch, "_grouped_mm")
                    and (d_model % 8 == 0)
                    and bs * seq_len > 0
                ):
                    w_grp = self.type_weight.to(w_dtype)
                    pad_f = (-feat_dim) % 8
                    if pad_f:
                        flat_feats = F.pad(flat_feats, (0, pad_f))
                        w_grp = F.pad(w_grp, (0, 0, 0, pad_f))
                    perm = torch.argsort(flat_kinds)
                    offs = torch.bincount(flat_kinds, minlength=self.num_types).cumsum(0).to(torch.int32)
                    sorted_out = torch._grouped_mm(flat_feats.index_select(0, perm), w_grp, offs=offs)
                    h_flat = sorted_out.new_empty(sorted_out.shape).index_copy(0, perm, sorted_out)
                    h = (h_flat + self.type_bias.to(w_dtype).index_select(0, flat_kinds)).reshape(
                        bs, seq_len, d_model
                    )
                else:
                    h_flat = flat_feats.new_zeros(bs * seq_len, d_model)
                    for k in range(self.num_types):
                        mask_k = flat_kinds == k
                        if not mask_k.any():
                            continue
                        h_flat[mask_k] = torch.addmm(
                            self.type_bias[k].to(w_dtype),
                            flat_feats[mask_k],
                            self.type_weight[k].to(w_dtype),
                        )
                    h = h_flat.reshape(bs, seq_len, d_model)
        else:
            h = torch.cat([
                feats.index_select(1, getattr(self, f"type_slots_{k}")) @ self.type_weight[k] + self.type_bias[k]
                for k in self.present_types], dim=1).index_select(1, self.slot_order)
        h = h + self.entity_embed(entity)
        anchor = tok[:, :, 2].long() if self.reads_anchor else None
        if self.anchor_embedding:
            h = h + self.anchor_embed(anchor)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1)
        key_valid = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        if self.seq_pad:
            h = torch.cat([h, h.new_zeros(h.shape[0], self.seq_pad, h.shape[2])], dim=1)
            key_valid = torch.cat([key_valid, valid.new_zeros(valid.shape[0], self.seq_pad)], dim=1)

        attn_dtype = (
            torch.get_autocast_dtype("cuda")
            if (not torch.onnx.is_in_onnx_export() and tok.is_cuda and torch.is_autocast_enabled("cuda"))
            else None
        )
        attn_bias, bias_aux = self.bias_builder(tok, kinds, attn_dtype=attn_dtype)
        attn_mask = self.mask_builder(
            tok, kinds, key_valid, rel_count=bias_aux.get("rel_count"), attn_dtype=attn_dtype
        )
        # Pre-combine shared mask + T5-style bias once outside the layer loop
        # (contiguous() avoids ~10x SDPA slowdown on non-contiguous biases).
        if attn_bias is not None:
            block_mask: torch.Tensor | None = None
            block_bias: torch.Tensor | None = (
                (attn_bias + attn_mask).contiguous() if attn_mask is not None else attn_bias.contiguous()
            )
        else:
            block_mask = attn_mask.contiguous() if attn_mask is not None else None
            block_bias = None
        bias_expanded = False
        if torch.onnx.is_in_onnx_export() and self.attention == "fused":
            seq_len = h.shape[1]
            if block_bias is not None:
                block_bias = block_bias.expand(-1, -1, seq_len, -1)
            elif block_mask is not None:
                block_mask = block_mask.expand(-1, -1, seq_len, -1)
            bias_expanded = True

        for blk in self.blocks:
            h = blk(h, block_mask, block_bias, bias_expanded=bias_expanded)
        h = self.final_norm(h)
        g = self.readout_head(h, kinds=kinds, valid=valid, n=n)
        return h, g, n, anchor

    def project_action_head(
        self, h: torch.Tensor, g: torch.Tensor, n: int, anchor: torch.Tensor | None,
        pointer_head: nn.Linear, global_head: nn.Linear,
    ) -> torch.Tensor:
        out = global_head(g)
        if not self.has_static_ptr and not self.num_anchors:
            return out
        ptr = pointer_head(h)
        if self.has_static_ptr:
            ptr_logits = ptr.flatten(1).index_select(1, self.ptr_index)
            out = torch.where(self.ptr_mask, ptr_logits, out)
        if self.num_anchors:
            # Anchors are unique per state, so the scatter is well-defined; all
            # anchorless tokens collide on row 0, which is dropped.
            heads = ptr.shape[-1]
            anchor_logits = ptr.new_zeros(ptr.shape[0], self.num_anchors + 1, heads).scatter(
                1, anchor.unsqueeze(-1).expand(-1, -1, heads), ptr[:, 1:1 + n])[:, 1:].flatten(1)
            out = torch.where(self.anchor_mask, anchor_logits.index_select(1, self.anchor_index), out)
        return out

    def forward_with_embedding(self, x: torch.Tensor):
        h, g, n, anchor = self.forward_tokens(x)
        policy = self.project_action_head(h, g, n, anchor, self.pointer_head, self.global_policy)
        return policy, self.value_head(g), g


class AuxHead(nn.Module):
    """Training-only auxiliary head on the PV net's shared embedding (score
    margin per seat, or the opponent's next policy logits). Never exported to
    ONNX — it only shapes the trunk through its gradient."""

    def __init__(self, embedding_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, out_dim))

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


def _build_mlp_network(
    network_cfg: dict,
    *,
    input_dim: int,
    policy_dim: int,
    num_players: int,
    token_layout: dict | None = None,
) -> nn.Module:
    hidden_layers = network_cfg.get("hidden_layers", [256, 256])
    residual = bool(network_cfg.get("residual", False))
    block_size = int(network_cfg.get("block_size", 2))
    return PVNet(input_dim, policy_dim, hidden_layers, num_players=num_players,
                 residual=residual, block_size=block_size)


def _build_token_transformer_network(
    network_cfg: dict,
    *,
    input_dim: int,
    policy_dim: int,
    num_players: int,
    token_layout: dict | None = None,
) -> nn.Module:
    if token_layout is None:
        raise ValueError(
            "network.type='token_transformer' requires an encoder with a token "
            "layout (engine.game_metadata(game_id)['token_layout'] is None); "
            "use a token variant such as splendor_tok.")
    if token_layout.get("variable_tokens"):
        if input_dim != 0:
            raise ValueError(f"variable_tokens layout needs feature_dim 0, got input_dim {input_dim}")
    elif token_layout["num_tokens"] * token_layout["token_dim"] != input_dim:
        raise ValueError(
            f"token layout {token_layout['num_tokens']}x{token_layout['token_dim']} "
            f"!= input_dim {input_dim}")
    return TokenTransformerPVNet(
        token_layout, policy_dim, num_players,
        d_model=network_cfg["d_model"], num_layers=network_cfg["num_layers"],
        num_heads=network_cfg["num_heads"], ffn_dim=network_cfg["ffn_dim"],
        attention=network_cfg.get("attention", "matmul"),
        relative_position_radius=network_cfg.get("relative_position_radius"),
        anchor_embedding=network_cfg.get("anchor_embedding", True),
        value_pool=network_cfg.get("value_pool", "cls"))


register_network("mlp", _build_mlp_network, validator=_validate_mlp_network_config)
register_network("token_transformer", _build_token_transformer_network,
                 validator=_validate_token_transformer_config)


def create_model_from_config(cfg: dict, *,
                              input_dim: int | None = None,
                              policy_dim: int | None = None,
                              num_players: int | None = None,
                              token_layout: dict | None = None) -> nn.Module:
    """Build a PVNet via the `register_network` registry. Two calling conventions:

    1. **New (preferred)** — `cfg` is the train.json `network` block; dims
       are passed as kwargs from game.json + engine metadata::

           create_model_from_config(train_cfg["network"],
                                     input_dim=feature_dim,
                                     policy_dim=action_space,
                                     num_players=num_players)

    2. **Legacy / test helper** — `cfg` is a full dict containing
       `feature_dim` / `action_space` / `num_players` at the top level,
       and optionally a `network` block::

           create_model_from_config(game_config)

       Used by tests that load via `load_game_config` and don't separately
       parse train.json. If no `network` block is present, defaults
       (plain MLP, 256×2) are used.
    """
    if input_dim is None and policy_dim is None and num_players is None:
        input_dim = cfg["feature_dim"]
        policy_dim = cfg["action_space"]
        num_players = cfg["num_players"]
        network_cfg = cfg.get("network", {})
    else:
        if input_dim is None or policy_dim is None or num_players is None:
            raise ValueError(
                "create_model_from_config: pass all of input_dim/policy_dim/"
                "num_players together, or none (legacy single-arg form)"
            )
        network_cfg = cfg
    _validate_pv_network_config(network_cfg)
    net_type = network_cfg.get("type", "mlp")
    spec = _NETWORK_REGISTRY[net_type]
    return spec.builder(
        network_cfg,
        input_dim=input_dim,
        policy_dim=policy_dim,
        num_players=num_players,
        token_layout=token_layout,
    )


class BeliefNet(nn.Module):
    """Belief-network: MLP (optionally residual) with optional BatchNorm.

    Input: flat feature vector (size = belief_feature_dim).
    Output: flat logits (size = (N-1) * K), reshaped client-side to (N-1, K).
    """

    def __init__(self, input_dim: int, output_dim: int,
                 hidden_layers: Sequence[int],
                 batch_norm: bool = True,
                 *, residual: bool = False, block_size: int = 2):
        super().__init__()
        backbone, out_width = _build_backbone(
            input_dim, hidden_layers,
            residual=residual, block_size=block_size, batch_norm=batch_norm,
            where="BeliefNet")
        self.net = nn.Sequential(*backbone, nn.Linear(out_width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PerEntityBeliefNet(nn.Module):
    """Belief net that scores every entity (e.g. a card: is it in the opponent's hand?) with one
    shared MLP over [the entity's features, the global features, a learned embedding of the
    entity]. The input is the extractor's flat vector, laid out as
    game_metadata()["belief_entity_layout"] says: global_dim features, then entities blocks of
    entity_dim; the output is one logit per entity."""

    def __init__(self, global_dim: int, entities: int, entity_dim: int,
                 hidden_layers: Sequence[int], embedding_dim: int):
        super().__init__()
        self.global_dim = global_dim
        self.entities = entities
        self.entity_dim = entity_dim
        self.embedding = nn.Parameter(torch.randn(entities, embedding_dim) * 0.02)
        layers: list[nn.Module] = []
        width = entity_dim + global_dim + embedding_dim
        for h in hidden_layers:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x[:, :self.global_dim]
        e = x[:, self.global_dim:].reshape(-1, self.entities, self.entity_dim)
        h = torch.cat([e, g.unsqueeze(1).expand(-1, self.entities, -1),
                       self.embedding.unsqueeze(0).expand(e.shape[0], -1, -1)], dim=2)
        return self.mlp(h).squeeze(2)


class AutoregressiveBeliefNet(nn.Module):
    """Belief net of type "autoregressive" (engine/core/belief_sequence.h): scores the next element
    of the hand being written. A trunk reads the position features; a head reads [trunk output,
    prefix] and returns one logit per class. One position has many prefixes (every step of every
    sampled deal), so the trunk runs once per position and only the head once per prefix.

    forward(features [B, F], prefix [R, P], position [R]): row r belongs to position[r]. The
    exported model (export_belief_onnx) takes one position: features [1, F], prefix [rows, P]."""

    def __init__(self, feature_dim: int, prefix_dim: int, classes: int,
                 trunk_layers: Sequence[int], head_layers: Sequence[int],
                 batch_norm: bool, *, residual: bool, block_size: int):
        super().__init__()
        if not head_layers:
            raise ValueError("AutoregressiveBeliefNet: 'head' needs at least one hidden layer")
        self.feature_dim = feature_dim
        self.prefix_dim = prefix_dim
        trunk, width = _build_backbone(
            feature_dim, trunk_layers, residual=residual, block_size=block_size, batch_norm=batch_norm,
            where="AutoregressiveBeliefNet")
        self.trunk = trunk
        layers: list[nn.Module] = []
        width += prefix_dim
        for h in head_layers:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, classes))
        self.head = nn.Sequential(*layers)
        # The logits are added to the uniform deal's log-probabilities, so a net that outputs
        # zeros deals uniformly: an untrained net starts there.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features: torch.Tensor, prefix: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.trunk(features)[position], prefix], dim=1))

    def forward_one_position(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        context = self.trunk(features).expand(prefix.shape[0], -1)
        return self.head(torch.cat([context, prefix], dim=1))


class TokenTransformerAutoregressiveBeliefNet(nn.Module):
    """Token-Transformer autoregressive belief net (engine/core/belief_sequence.h):
    encodes structured tokens [B, num_tokens, token_dim] with shared card-type weights
    for card tokens [0..card_tokens-1] and per-slot embeddings for context tokens
    [card_tokens..num_tokens-1], once per position, then scores each class via dot-product
    between a step-MLP query and each contextualized card token."""

    def __init__(self, feature_dim: int, prefix_dim: int, classes: int, *,
                 num_tokens: int, token_dim: int, d_model: int,
                 num_layers: int, num_heads: int, ffn_dim: int,
                 card_tokens: int, head_layers: Sequence[int],
                 prefix_card_pool: bool = False):
        super().__init__()
        if not head_layers:
            raise ValueError("TokenTransformerAutoregressiveBeliefNet: 'head' needs at least one hidden layer")
        if num_tokens * token_dim != feature_dim:
            raise ValueError(
                f"TokenTransformerAutoregressiveBeliefNet: num_tokens*token_dim="
                f"{num_tokens}*{token_dim}={num_tokens * token_dim} != feature_dim={feature_dim}"
            )
        if card_tokens != classes:
            raise ValueError(
                f"TokenTransformerAutoregressiveBeliefNet: card_tokens={card_tokens} != classes={classes}"
            )
        if num_tokens <= card_tokens:
            raise ValueError(
                f"TokenTransformerAutoregressiveBeliefNet: num_tokens={num_tokens} must exceed "
                f"card_tokens={card_tokens} for context tokens"
            )
        self.prefix_card_pool = bool(prefix_card_pool)
        if self.prefix_card_pool and prefix_dim < card_tokens:
            raise ValueError(
                f"TokenTransformerAutoregressiveBeliefNet: prefix_card_pool=True requires "
                f"prefix_dim={prefix_dim} >= card_tokens={card_tokens}"
            )
        self.feature_dim = feature_dim
        self.prefix_dim = prefix_dim
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.card_tokens = card_tokens
        self.classes = classes
        self.d_model = d_model

        self.token_proj = nn.Linear(token_dim, d_model)
        self.card_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.ctx_slot_emb = nn.Parameter(torch.zeros(1, num_tokens - card_tokens, d_model))
        nn.init.normal_(self.card_type_emb, std=0.02)
        nn.init.normal_(self.ctx_slot_emb, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        layers: list[nn.Module] = []
        width = (2 * d_model if self.prefix_card_pool else d_model) + prefix_dim
        for h in head_layers:
            layers += [nn.Linear(width, int(h)), nn.ReLU()]
            width = int(h)
        layers.append(nn.Linear(width, d_model))
        self.head = nn.Sequential(*layers)
        self.card_bias = nn.Linear(d_model, 1)
        # Zero-init final projections so an untrained belief net outputs exact 0.0 residual logits.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.card_bias.weight)
        nn.init.zeros_(self.card_bias.bias)

    def encode_position(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.token_proj(features.view(-1, self.num_tokens, self.token_dim))
        card_tok = x[:, :self.card_tokens, :] + self.card_type_emb
        ctx_tok = x[:, self.card_tokens:, :] + self.ctx_slot_emb
        h = self.final_norm(self.encoder(torch.cat([card_tok, ctx_tok], dim=1)))
        return h[:, :self.classes, :], h[:, self.classes:, :].mean(dim=1)

    def forward(self, features: torch.Tensor, prefix: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        card_h, ctx_h = self.encode_position(features)
        card_pos = card_h[position]
        ctx_pos = ctx_h[position]
        if self.prefix_card_pool:
            sampled_cards = prefix[:, :self.card_tokens]
            denom = torch.clamp(sampled_cards.sum(dim=-1, keepdim=True), min=1.0).sqrt()
            pooled_prefix_h = torch.bmm(sampled_cards.unsqueeze(1), card_pos).squeeze(1) / denom
            head_in = torch.cat([ctx_pos, pooled_prefix_h, prefix], dim=1)
        else:
            head_in = torch.cat([ctx_pos, prefix], dim=1)
        q_vec = self.head(head_in)
        dot = torch.bmm(q_vec.unsqueeze(1), card_pos.transpose(1, 2)).squeeze(1)
        bias = self.card_bias(card_h).squeeze(-1)[position]
        return dot + bias

    def forward_one_position(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        card_h, ctx_h = self.encode_position(features)
        ctx_exp = ctx_h.expand(prefix.shape[0], -1)
        card_mat = card_h.squeeze(0)
        if self.prefix_card_pool:
            sampled_cards = prefix[:, :self.card_tokens]
            denom = torch.clamp(sampled_cards.sum(dim=-1, keepdim=True), min=1.0).sqrt()
            pooled_prefix_h = torch.matmul(sampled_cards, card_mat) / denom
            head_in = torch.cat([ctx_exp, pooled_prefix_h, prefix], dim=1)
        else:
            head_in = torch.cat([ctx_exp, prefix], dim=1)
        q_vec = self.head(head_in)
        dot = torch.matmul(q_vec, card_mat.transpose(0, 1))
        bias = self.card_bias(card_h).squeeze(-1)
        return dot + bias

    @property
    def encoded_context_dim(self) -> int:
        return self.classes * self.d_model + self.d_model + self.classes

    def encode_position_flat(self, features: torch.Tensor) -> torch.Tensor:
        card_h, ctx_h = self.encode_position(features)
        bias = self.card_bias(card_h).squeeze(-1)
        return torch.cat([card_h.reshape(card_h.shape[0], -1), ctx_h, bias], dim=1)

    def step_from_encoded(self, encoded_ctx: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        cd_end = self.classes * self.d_model
        ctx_end = cd_end + self.d_model
        card_mat = encoded_ctx[0, :cd_end].reshape(self.classes, self.d_model)
        ctx_h = encoded_ctx[:, cd_end:ctx_end]
        bias = encoded_ctx[:, ctx_end:]
        ctx_exp = ctx_h.expand(prefix.shape[0], -1)
        if self.prefix_card_pool:
            sampled_cards = prefix[:, :self.card_tokens]
            denom = torch.clamp(sampled_cards.sum(dim=-1, keepdim=True), min=1.0).sqrt()
            pooled_prefix_h = torch.matmul(sampled_cards, card_mat) / denom
            head_in = torch.cat([ctx_exp, pooled_prefix_h, prefix], dim=1)
        else:
            head_in = torch.cat([ctx_exp, prefix], dim=1)
        q_vec = self.head(head_in)
        dot = torch.matmul(q_vec, card_mat.transpose(0, 1))
        return dot + bias


class _BeliefTokenTransformerTrunk(nn.Module):
    """Fixed-token pre-LN Transformer encoder trunk for AutoregressiveTransformerBeliefNet.
    Uses `_TransformerBlock(..., attention='matmul')` so both PyTorch SDPA training and
    legacy TorchScript ONNX export (FP32 & FP16) work cleanly without nested-tensor ops."""

    def __init__(self, *, num_tokens: int, token_dim: int, d_model: int,
                 num_layers: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.token_proj = nn.Linear(token_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            _TransformerBlock(num_tokens + 1, d_model, num_heads, ffn_dim, attention="matmul")
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tok = features.reshape(-1, self.num_tokens, self.token_dim)
        h = self.token_proj(tok) + self.pos_embed
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return 0.5 * (h[:, 0] + h[:, 1:].mean(dim=1))


class AutoregressiveTransformerBeliefNet(nn.Module):
    """General Token-Transformer autoregressive belief net (engine/core/belief_sequence.h):
    `self.trunk` encodes structured tokens `[B, F // token_dim, token_dim]` into `[B, d_model]`
    once per position, and `self.head` scores `[context, prefix]` -> `classes` logits with a
    zero-initialized output projection so an untrained net deals uniformly."""

    def __init__(self, feature_dim: int, prefix_dim: int, classes: int, *,
                 token_dim: int, d_model: int, num_layers: int,
                 num_heads: int, ffn_dim: int, head_layers: Sequence[int],
                 num_tokens: int | None = None):
        super().__init__()
        if not head_layers:
            raise ValueError("AutoregressiveTransformerBeliefNet: 'head' needs at least one hidden layer")
        if feature_dim <= 0 or feature_dim % token_dim != 0:
            raise ValueError(
                f"AutoregressiveTransformerBeliefNet: feature_dim={feature_dim} must be a positive "
                f"multiple of token_dim={token_dim}"
            )
        inferred_tokens = feature_dim // token_dim
        if num_tokens is not None and num_tokens != inferred_tokens:
            raise ValueError(
                f"AutoregressiveTransformerBeliefNet: num_tokens={num_tokens} * token_dim={token_dim} "
                f"!= feature_dim={feature_dim}"
            )
        self.feature_dim = feature_dim
        self.prefix_dim = prefix_dim
        self.num_tokens = inferred_tokens
        self.token_dim = token_dim
        self.classes = classes
        self.d_model = d_model
        self.trunk = _BeliefTokenTransformerTrunk(
            num_tokens=inferred_tokens, token_dim=token_dim, d_model=d_model,
            num_layers=num_layers, num_heads=num_heads, ffn_dim=ffn_dim,
        )
        layers: list[nn.Module] = []
        width = d_model + prefix_dim
        for h in head_layers:
            layers += [nn.Linear(width, int(h)), nn.ReLU()]
            width = int(h)
        layers.append(nn.Linear(width, classes))
        self.head = nn.Sequential(*layers)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features: torch.Tensor, prefix: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.trunk(features)[position], prefix], dim=1))

    def forward_one_position(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        context = self.trunk(features).expand(prefix.shape[0], -1)
        return self.head(torch.cat([context, prefix], dim=1))

    @property
    def encoded_context_dim(self) -> int:
        return self.d_model

    def encode_position_flat(self, features: torch.Tensor) -> torch.Tensor:
        return self.trunk(features)

    def step_from_encoded(self, encoded_ctx: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        context = encoded_ctx.expand(prefix.shape[0], -1)
        return self.head(torch.cat([context, prefix], dim=1))


class _BeliefEncoderOnly(nn.Module):
    """Single-input GPU-batchable position encoder wrapper for autoregressive Transformer belief nets."""

    def __init__(self, net: TokenTransformerAutoregressiveBeliefNet | AutoregressiveTransformerBeliefNet):
        super().__init__()
        self.net = net

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net.encode_position_flat(features)


class _BeliefStepOnly(nn.Module):
    """Lightweight CPU autoregressive step head consuming cached `encoded_ctx` + `prefix`."""

    def __init__(self, net: TokenTransformerAutoregressiveBeliefNet | AutoregressiveTransformerBeliefNet):
        super().__init__()
        self.net = net

    def forward(self, encoded_ctx: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        return self.net.step_from_encoded(encoded_ctx, prefix)


class _OnePositionBelief(nn.Module):
    """Export wrapper of autoregressive belief nets: every prefix row belongs to the one position."""

    def __init__(
        self,
        net: AutoregressiveBeliefNet | TokenTransformerAutoregressiveBeliefNet | AutoregressiveTransformerBeliefNet,
    ):
        super().__init__()
        self.net = net

    def forward(self, features: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        return self.net.forward_one_position(features, prefix)


def create_belief_model_from_config(belief_config: dict, *,
                                    input_dim: int,
                                    output_dim: int,
                                    entity_layout: dict | None = None,
                                    sequence_layout: dict | None = None) -> nn.Module:
    """`input_dim` / `output_dim`: game_metadata()'s belief_feature_dim / belief_logit_count.
    `entity_layout`: game_metadata()["belief_entity_layout"], which type "per_entity" needs.
    `sequence_layout`: game_metadata()["belief_sequence_layout"]; a game that declares one samples
    hands autoregressively and takes type "autoregressive" and no other."""
    validate_belief_config(belief_config)
    if (belief_config["type"] == "autoregressive") != (sequence_layout is not None):
        raise ValueError(
            "belief type 'autoregressive' needs the extractor's sequence layout "
            "(game_metadata()['belief_sequence_layout']); this game declares none"
            if sequence_layout is None else
            f"this game's tracker samples hands autoregressively; belief.json type must be "
            f"'autoregressive', not {belief_config['type']!r}")
    if belief_config["type"] == "autoregressive":
        if sequence_layout["classes"] != output_dim:
            raise ValueError(f"belief sequence layout {sequence_layout} disagrees with output_dim={output_dim}")
        if belief_config.get("backbone", "mlp") == "token_transformer":
            if "card_tokens" in belief_config:
                return TokenTransformerAutoregressiveBeliefNet(
                    input_dim,
                    sequence_layout["prefix_dim"],
                    output_dim,
                    num_tokens=int(belief_config["num_tokens"]),
                    token_dim=int(belief_config["token_dim"]),
                    d_model=int(belief_config["d_model"]),
                    num_layers=int(belief_config["num_layers"]),
                    num_heads=int(belief_config["num_heads"]),
                    ffn_dim=int(belief_config["ffn_dim"]),
                    card_tokens=int(belief_config["card_tokens"]),
                    head_layers=belief_config["head"],
                    prefix_card_pool=(
                        bool(belief_config["prefix_card_pool"])
                        if "prefix_card_pool" in belief_config
                        else False
                    ),
                )
            return AutoregressiveTransformerBeliefNet(
                input_dim,
                sequence_layout["prefix_dim"],
                output_dim,
                token_dim=int(belief_config["token_dim"]),
                d_model=int(belief_config["d_model"]),
                num_layers=int(belief_config["num_layers"]),
                num_heads=int(belief_config["num_heads"]),
                ffn_dim=int(belief_config["ffn_dim"]),
                head_layers=belief_config["head"],
                num_tokens=int(belief_config["num_tokens"]) if "num_tokens" in belief_config else None,
            )
        return AutoregressiveBeliefNet(
            input_dim, sequence_layout["prefix_dim"], output_dim,
            belief_config["architecture"], belief_config["head"], belief_config["batch_norm"],
            residual=bool(belief_config["residual"]), block_size=int(belief_config["block_size"]))
    if belief_config["type"] == "per_entity":
        if entity_layout is None:
            raise ValueError("belief type 'per_entity' needs the extractor's entity layout "
                             "(game_metadata()['belief_entity_layout']); this game declares none")
        g, n, d = entity_layout["global_dim"], entity_layout["entities"], entity_layout["entity_dim"]
        if g + n * d != input_dim or n != output_dim:
            raise ValueError(f"belief entity layout {entity_layout} disagrees with input_dim={input_dim}, "
                             f"output_dim={output_dim}")
        return PerEntityBeliefNet(g, n, d, belief_config["architecture"], int(belief_config["embedding_dim"]))
    hidden = belief_config["architecture"]
    batch_norm = belief_config["batch_norm"]
    residual = bool(belief_config["residual"])
    block_size = int(belief_config["block_size"])
    return BeliefNet(input_dim, output_dim, hidden, batch_norm=batch_norm,
                     residual=residual, block_size=block_size)



def _torchscript_onnx_export(*args, **kwargs) -> None:
    """Invoke torch.onnx.export with dynamo=False.

    Pinned intentionally on the TorchScript exporter because:
    1) TokenTransformerPVNet emits custom `com.microsoft::MultiHeadAttention`
       symbolic ops post-processed by `_place_mha_attention_bias`;
    2) The runtime environment does not require `onnxscript`.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*legacy TorchScript-based ONNX export.*",
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r".*The feature will be removed\. Please remove usage of this function.*",
            category=DeprecationWarning,
        )
        torch.onnx.export(*args, dynamo=False, **kwargs)

def export_belief_encoder_onnx(net: nn.Module, path: Path, input_dim: int) -> str:
    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_device = next(net.parameters()).device
    if saved_device.type != "cpu":
        net.to("cpu")
    try:
        if input_dim != net.feature_dim:
            raise ValueError(f"export_belief_encoder_onnx: input_dim={input_dim}, net reads {net.feature_dim}")
        _torchscript_onnx_export(
            _BeliefEncoderOnly(net).eval(),
            (torch.zeros((2, input_dim), dtype=torch.float32),),
            str(path),
            input_names=["features"],
            output_names=["encoded_ctx"],
            dynamic_axes={"features": {0: "batch"}, "encoded_ctx": {0: "batch"}},
            opset_version=17,
        )
    finally:
        if saved_device.type != "cpu":
            net.to(saved_device)
    return str(path)


def export_belief_step_onnx(net: nn.Module, path: Path, input_dim: int) -> str:
    del input_dim
    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    saved_device = next(net.parameters()).device
    if saved_device.type != "cpu":
        net.to("cpu")
    try:
        _torchscript_onnx_export(
            _BeliefStepOnly(net).eval(),
            (
                torch.zeros((1, net.encoded_context_dim), dtype=torch.float32),
                torch.zeros((2, net.prefix_dim), dtype=torch.float32),
            ),
            str(path),
            input_names=["encoded_ctx", "prefix"],
            output_names=["logits"],
            dynamic_axes={"prefix": {0: "rows"}, "logits": {0: "rows"}},
            opset_version=17,
        )
    finally:
        if saved_device.type != "cpu":
            net.to(saved_device)
    return str(path)


def export_belief_onnx(net: nn.Module, path: Path, input_dim: int) -> str:
    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    # BN with batch=1 in eval mode reads running stats — safe. The exported
    # graph keeps a batch axis for runtime convenience even though the C++
    # evaluator always feeds batch=1.
    saved_device = next(net.parameters()).device
    if saved_device.type != "cpu":
        net.to("cpu")
    try:
        if isinstance(
            net,
            (AutoregressiveBeliefNet, TokenTransformerAutoregressiveBeliefNet, AutoregressiveTransformerBeliefNet),
        ):
            # Two inputs: one position's features and any number of prefixes (see the class).
            if input_dim != net.feature_dim:
                raise ValueError(f"export_belief_onnx: input_dim={input_dim}, the net reads {net.feature_dim} features")
            _torchscript_onnx_export(
                # eval(): the exporter puts the module it was given back into the mode it found it
                # in, and a new wrapper in training mode would take the net with it.
                _OnePositionBelief(net).eval(),
                (torch.zeros((1, input_dim), dtype=torch.float32),
                 torch.zeros((2, net.prefix_dim), dtype=torch.float32)),
                str(path),
                input_names=["features", "prefix"],
                output_names=["logits"],
                dynamic_axes={"prefix": {0: "rows"}, "logits": {0: "rows"}},
                opset_version=17,
            )
            return str(path)
        dummy = torch.zeros((1, input_dim), dtype=torch.float32)
        _torchscript_onnx_export(
            net, dummy, str(path),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
    finally:
        if saved_device.type != "cpu":
            net.to(saved_device)
    return str(path)


def import_pv_onnx_state_dict(path: Path, target_net: nn.Module) -> dict:
    """Decode ONNX initializers back into a state_dict matching `target_net`.

    Used by `--resume` when `checkpoint.pt` is missing — recovers PV weights
    from the latest `model_step_*.onnx`. Only weights survive: optimizer
    state (Adam moments, LR schedule progress) is unrecoverable from ONNX
    and is reset by the caller.

    The legacy TorchScript-based ONNX exporter we use in `export_onnx`
    preserves PyTorch parameter names as initializer names, except for
    bias-free matmul weights (e.g. transformer projections), which become
    anonymous `onnx::MatMul_*` initializers, possibly transposed. Those are
    located by exporting a probe of the same architecture with distinct
    weights: the exporter names initializers deterministically for a given
    architecture, so the probe's name ↔ parameter correspondence carries over.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    onnx_tensors: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    # PyTorch's ONNX exporter deduplicates identical initializers (e.g. freshly
    # initialized LayerNorm weights/biases) via Identity alias nodes.
    for node in model.graph.node:
        if node.op_type == "Identity" and node.input and node.input[0] in onnx_tensors:
            onnx_tensors[node.output[0]] = onnx_tensors[node.input[0]]
    target_sd = target_net.state_dict()
    unnamed = [k for k in target_sd if k not in onnx_tensors]
    anonymous = _locate_anonymous_initializers(model, target_net, unnamed) if unnamed else {}
    out: dict = {}
    missing: list[str] = []
    shape_mismatch: list[str] = []
    for k, v in target_sd.items():
        if k in onnx_tensors:
            arr = onnx_tensors[k]
        elif k in anonymous and all(n in onnx_tensors for n in anonymous[k][0]):
            names, decode = anonymous[k]
            arr = decode(*(onnx_tensors[n] for n in names))
        else:
            missing.append(k)
            continue
        if tuple(arr.shape) != tuple(v.shape):
            shape_mismatch.append(
                f"{k}: onnx={tuple(arr.shape)} vs net={tuple(v.shape)}"
            )
            continue
        out[k] = torch.from_numpy(arr.copy()).to(dtype=v.dtype)
    if missing or shape_mismatch:
        raise ValueError(
            f"import_pv_onnx_state_dict({path}): cannot reconstruct net.\n"
            f"  missing keys: {missing}\n"
            f"  shape mismatch: {shape_mismatch}\n"
            f"The ONNX file does not match the configured network architecture. "
            f"This usually means train.json was changed after the run started."
        )
    return out


def _locate_anonymous_initializers(model, target_net: nn.Module, keys: list[str]) -> dict:
    """Map state_dict keys absent from the initializer names to
    (initializer names, decode) by exporting a probe of `target_net`'s
    architecture whose weights are distinct random values. Recognised forms:
    verbatim, transposed, row-gathered (`param[index_buffer]` constant-folded
    by the exporter; every row of the parameter must appear), and split
    (each `param[i]` its own initializer). Anything else is left out (the
    caller reports it as missing)."""
    import copy
    import tempfile
    import numpy as np
    import onnx
    from onnx import numpy_helper

    input_dim = 0
    if not getattr(target_net, "variable_tokens", False):
        input_dim = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
        if input_dim <= 0:
            raise ValueError("ONNX input has no static feature dimension")
    probe = copy.deepcopy(target_net).to("cpu")
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in probe.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    with tempfile.TemporaryDirectory() as tmp:
        probe_path = Path(tmp) / "probe.onnx"
        export_onnx(probe, probe_path, input_dim)
        probe_inits = {i.name: numpy_helper.to_array(i)
                       for i in onnx.load(str(probe_path)).graph.initializer}
    probe_sd = probe.state_dict()
    found: dict = {}
    for k in keys:
        want = probe_sd[k].numpy()
        for name, arr in probe_inits.items():
            if arr.shape == want.shape and np.array_equal(arr, want):
                found[k] = ((name,), lambda a: a)
                break
            if want.ndim == 2 and arr.shape == want.T.shape and np.array_equal(arr, want.T):
                found[k] = ((name,), lambda a: a.T)
                break
            if arr.ndim == want.ndim and arr.shape[1:] == want.shape[1:]:
                rows = _gathered_rows(arr, want)
                if rows is not None:
                    found[k] = ((name,), lambda a, rows=rows: a[rows])
                    break
        if k not in found and want.ndim >= 2:
            names = [next((n for n, arr in probe_inits.items()
                           if arr.shape == want.shape[1:] and np.array_equal(arr, want[i])), None)
                     for i in range(want.shape[0])]
            if None not in names:
                found[k] = (tuple(names), lambda *parts: np.stack(parts))
    return found


def _gathered_rows(arr, want):
    """If every row of `arr` equals a row of `want` and every row of `want`
    occurs, return, for each row of `want`, one index into `arr` holding it."""
    import numpy as np
    first = {}
    for i in range(arr.shape[0]):
        hits = [j for j in range(want.shape[0]) if np.array_equal(arr[i], want[j])]
        if len(hits) != 1:
            return None
        first.setdefault(hits[0], i)
    if len(first) != want.shape[0]:
        return None
    return [first[j] for j in range(want.shape[0])]


def convert_onnx_fp16(src: Path, dst: Path) -> str:
    """fp16 copy of an exported fp32 model with fp32 inputs/outputs, so the C++
    evaluator feeds and reads it unchanged."""
    import onnx
    from onnxconverter_common import float16
    # onnxconverter_common 1.16.0's remove_unnecessary_cast_node crashes with
    # AttributeError ('list' object has no attribute 'input') when a Cast node
    # fans out to multiple downstream nodes.
    orig_rm = getattr(float16, "remove_unnecessary_cast_node", None)
    def _safe_rm(graph_proto):
        try:
            return orig_rm(graph_proto)
        except AttributeError:
            return None
    if orig_rm is not None:
        float16.remove_unnecessary_cast_node = _safe_rm
    try:
        model = float16.convert_float_to_float16(
            onnx.load(str(src)),
            keep_io_types=True,
            op_block_list=[
                "LayerNormalization",
                "SkipLayerNormalization",
                "SimplifiedLayerNormalization",
                "Pow",
                "ReduceMean",
                "ReduceSum",
                "Sqrt",
                "Div",
                "Softmax",
                "LogSoftmax",
                "Exp",
            ],
        )
    finally:
        if orig_rm is not None:
            float16.remove_unnecessary_cast_node = orig_rm
    # onnxconverter_common converts internal value_info types to FLOAT16 without
    # updating Cast(to=FLOAT) attributes emitted by nn.TransformerEncoderLayer.
    vi_types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(model.graph.value_info) + list(model.graph.output)
        if vi.type.HasField('tensor_type')
    }
    for node in model.graph.node:
        if node.op_type == 'Cast' and node.output and vi_types.get(node.output[0]) == onnx.TensorProto.FLOAT16:
            for attr in node.attribute:
                if attr.name == 'to' and attr.i == onnx.TensorProto.FLOAT:
                    attr.i = onnx.TensorProto.FLOAT16
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return str(dst)


def padded_token_count(n: int) -> int:
    """Token count a batch of variable-length encodings is padded to; mirrors
    padded_token_count in engine/core/feature_encoder.h."""
    return (n + 8) // 8 * 8 - 1


def export_onnx(net: nn.Module, path: Path, input_dim: int) -> str:
    """`input_dim` is the feature length; variable-length token nets ignore it
    and export a dynamic feature axis."""
    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    # ONNX export must happen on CPU regardless of training device. Move the
    # net to CPU for the export call, then back. The state_dict is CPU-side
    # the whole time on Apple mps anyway (mps weights live in unified memory),
    # so the move is cheap.
    saved_device = next(net.parameters()).device
    if saved_device.type != "cpu":
        net.to("cpu")
    try:
        variable = getattr(net, "variable_tokens", False)
        if variable:
            input_dim = padded_token_count(1) * net.token_dim
        dummy = torch.zeros((1, input_dim), dtype=torch.float32)
        output_names = ["policy", "value"]
        dynamic_axes = {
            "features": {0: "batch", 1: "features"} if variable else {0: "batch"},
            "policy": {0: "batch"},
            "value": {0: "batch"},
        }
        _torchscript_onnx_export(
            net, dummy, str(path),
            input_names=["features"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            custom_opsets={"com.microsoft": 1},
        )
        _place_mha_attention_bias(path)
    finally:
        if saved_device.type != "cpu":
            net.to(saved_device)
    return str(path)


def _fp32_to_fp16_array(arr: "np.ndarray") -> "np.ndarray":
    """Convert a float32 numpy array to float16 matching onnxconverter_common's
    default clamp rules (min_positive_val=1e-7, max_finite_val=1e4)."""
    import numpy as np
    a = arr.astype(np.float32, copy=False)
    abs_a = np.abs(a)
    clipped = np.clip(a, -1e4, 1e4)
    small_pos = (abs_a > 0.0) & (abs_a < 1e-7)
    if np.any(small_pos):
        clipped = np.where(small_pos, np.where(a > 0.0, 1e-7, -1e-7), clipped)
    return clipped.astype(np.float16)


def _match_initializer_to_state(
    arr: "np.ndarray",
    probe_sd_np: dict[str, "np.ndarray"],
) -> tuple[str, Any] | None:
    """Match one changing ONNX initializer from a uniquely-fingerprinted probe
    export back to `(state_dict_key, transform_fn)` with exact array equality."""
    import numpy as np

    # 1. Exact shape & values (most common: Linear/LayerNorm/Embedding/BN).
    for k, want in probe_sd_np.items():
        if arr.shape == want.shape and np.array_equal(arr, want):
            return k, (lambda a: a)
    # 2. 2D transpose (bias-free MatMul weights).
    if arr.ndim == 2:
        for k, want in probe_sd_np.items():
            if want.ndim == 2 and arr.shape == want.T.shape and np.array_equal(arr, want.T):
                return k, (lambda a: np.ascontiguousarray(a.T))
    # 3. Flat/reshaped view (e.g. TokenTransformerPVNet.type_weight.flatten(0, 1)).
    arr_flat = arr.ravel()
    for k, want in probe_sd_np.items():
        if arr.size == want.size and np.array_equal(arr_flat, want.ravel()):
            shape = arr.shape
            return k, (lambda a, s=shape: np.ascontiguousarray(a).reshape(s))
    # 4. Leading-axis slice (e.g. fixed-token type_weight[k] / type_bias[k] / CPO film[idx]).
    for k, want in probe_sd_np.items():
        if want.ndim >= 2 and arr.shape == want.shape[1:]:
            for idx in range(want.shape[0]):
                if np.array_equal(arr, want[idx]):
                    return k, (lambda a, i=idx: np.ascontiguousarray(a[i]))
    # 5. Constant-folded `1.0 + param[idx]` or reshaped slice (CPO FiLM scale).
    for k, want in probe_sd_np.items():
        if want.ndim == 2 and arr.size == want.shape[1]:
            shape = arr.shape
            for idx in range(want.shape[0]):
                if np.array_equal(arr_flat, want[idx]):
                    return k, (lambda a, i=idx, s=shape: np.ascontiguousarray(a[i]).reshape(s))
                if np.allclose(arr_flat, 1.0 + want[idx], rtol=0.0, atol=1e-6):
                    return k, (lambda a, i=idx, s=shape: np.ascontiguousarray(1.0 + a[i]).reshape(s))
    return None


class FastOnnxExporter:
    """Cached ONNX template updater for repeated training-step exports.

    On first export for a given architecture/wrapper, runs the standard full
    `export_fn` (plus optional `convert_onnx_fp16`), probes which initializers
    depend on `module.state_dict()` via a uniquely-fingerprinted copy, and
    verifies bit-exact reconstruction of every changing initializer.

    Subsequent steps update only the changing initializer `raw_data` buffers
    in memory and write atomically (skipping TorchScript tracing, graph
    re-rewriting, and `onnxconverter_common` FP16 conversion — ~20–40× faster
    and zero GPU<->CPU module relocation). If any changing initializer cannot
    be verified bit-exact, transparently delegates to the full export path.
    """

    def __init__(self, export_fn=export_onnx, *, make_fp16: bool = False):
        self._export_fn = export_fn
        self._make_fp16 = bool(make_fp16)
        self._initialized = False
        self._verified = False
        # Store stripped skeleton bytes + tensor locators instead of mutating a
        # long-lived ModelProto in place (protobuf's upb backend allocates raw_data
        # on an append-only Arena per ModelProto and never frees overwritten bytes).
        self._fp32_skeleton: bytes | None = None
        self._fp16_skeleton: bytes | None = None
        # list of (kind, index, state_dict_key, transform_fn)
        self._fp32_map: list[tuple[str, int, str, Any]] = []
        # list of (kind, index, state_dict_key, transform_fn, is_fp16_tensor)
        self._fp16_map: list[tuple[str, int, str, Any, bool]] = []
        self._needed_keys: set[str] = set()

    @staticmethod
    def _write_atomic(path: Path, data: bytes) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return str(path)

    @staticmethod
    def _collect_changing_tensors(m1, m2):
        """Return `(ok, [(key_name, tensor_proto_1, tensor_proto_2), ...])` across
        both `graph.initializer` and `Constant` tensor nodes, requiring every
        other graph node to be byte-for-byte identical between `m1` and `m2`."""
        import numpy as np
        from onnx import AttributeProto, numpy_helper

        if (len(m1.graph.initializer) != len(m2.graph.initializer)
                or len(m1.graph.node) != len(m2.graph.node)):
            return False, []
        changing = []
        for idx, (i1, i2) in enumerate(zip(m1.graph.initializer, m2.graph.initializer)):
            if i1.name != i2.name:
                return False, []
            a1 = numpy_helper.to_array(i1)
            a2 = numpy_helper.to_array(i2)
            if not np.array_equal(a1, a2):
                changing.append((f"init:{i1.name}", "init", idx, i1, i2))
        for idx, (n1, n2) in enumerate(zip(m1.graph.node, m2.graph.node)):
            if n1.SerializeToString() == n2.SerializeToString():
                continue
            if (n1.op_type == "Constant" and n2.op_type == "Constant"
                    and list(n1.output) == list(n2.output)
                    and len(n1.attribute) == 1 and len(n2.attribute) == 1
                    and n1.attribute[0].name == "value" and n2.attribute[0].name == "value"
                    and n1.attribute[0].type == AttributeProto.TENSOR
                    and n2.attribute[0].type == AttributeProto.TENSOR):
                out_name = n1.output[0] if n1.output else n1.name
                changing.append((f"const:{out_name}", "const", idx, n1.attribute[0].t, n2.attribute[0].t))
            else:
                return False, []
        return True, changing

    def _init_template(self, module: nn.Module, fp32_path: Path, input_dim: int, fp16_path: Path | None) -> tuple[str, str | None]:
        import copy
        import tempfile
        import numpy as np
        import onnx
        from onnx import TensorProto, numpy_helper

        self._initialized = True
        if self._export_fn is not export_onnx and self._export_fn is not export_belief_onnx:
            # Custom or test-monkeypatched exporter: delegate directly.
            self._export_fn(module, fp32_path, input_dim)
            fp16_out = (
                convert_onnx_fp16(fp32_path, fp16_path)
                if (self._make_fp16 and fp16_path is not None)
                else None
            )
            return str(fp32_path), fp16_out
        # Build two uniquely-fingerprinted CPU probes (positive values in [0.5, 1.0)
        # so BatchNorm running_var stays positive and TorchScript never deduplicates
        # equal-valued parameters like freshly-initialized LayerNorms or zero-init Q heads).
        def _make_probe(seed: int) -> tuple[nn.Module, dict[str, np.ndarray]]:
            p = copy.deepcopy(module).to("cpu").eval()
            gen = torch.Generator().manual_seed(seed)
            sd_np: dict[str, np.ndarray] = {}
            with torch.no_grad():
                for k, v in p.state_dict().items():
                    if v.is_floating_point():
                        r = (torch.rand(v.shape, generator=gen, dtype=torch.float32) * 0.5 + 0.5).to(v.dtype)
                        v.copy_(r)
                        sd_np[k] = v.detach().cpu().numpy().astype(np.float32, copy=True)
            return p, sd_np

        probe1, p1_sd_np = _make_probe(0x5A17D10)
        probe2, p2_sd_np = _make_probe(0x9E3779B)

        with tempfile.TemporaryDirectory() as td:
            p1_32 = Path(td) / "p1.onnx"
            p2_32 = Path(td) / "p2.onnx"
            self._export_fn(probe1, p1_32, input_dim)
            self._export_fn(probe2, p2_32, input_dim)
            m1_32 = onnx.load(str(p1_32))
            m2_32 = onnx.load(str(p2_32))
            m1_16 = m2_16 = None
            if self._make_fp16 and fp16_path is not None:
                p1_16 = Path(td) / "p1_fp16.onnx"
                p2_16 = Path(td) / "p2_fp16.onnx"
                convert_onnx_fp16(p1_32, p1_16)
                convert_onnx_fp16(p2_32, p2_16)
                m1_16 = onnx.load(str(p1_16))
                m2_16 = onnx.load(str(p2_16))

        ok, changing32 = self._collect_changing_tensors(m1_32, m2_32)
        fp32_map: list[tuple[str, int, str, Any]] = []
        fp32_by_key: dict[str, tuple[str, Any]] = {}
        if ok:
            for tkey, kind, idx, t1, t2 in changing32:
                if t1.data_type != TensorProto.FLOAT or t2.data_type != TensorProto.FLOAT:
                    ok = False
                    break
                a1 = numpy_helper.to_array(t1)
                a2 = numpy_helper.to_array(t2)
                match = _match_initializer_to_state(a1, p1_sd_np)
                if match is None:
                    ok = False
                    break
                sd_key, tfm = match
                if not np.array_equal(tfm(p2_sd_np[sd_key]), a2):
                    ok = False
                    break
                fp32_map.append((kind, idx, sd_key, tfm))
                fp32_by_key[tkey] = (sd_key, tfm)

        fp16_map: list[tuple[str, int, str, Any, bool]] = []
        if ok and m1_16 is not None:
            if m2_16 is None:
                ok = False
            else:
                ok, changing16 = self._collect_changing_tensors(m1_16, m2_16)
                if ok:
                    for tkey, kind, idx, t1, t2 in changing16:
                        if tkey not in fp32_by_key or t1.data_type != t2.data_type:
                            ok = False
                            break
                        sd_key, tfm = fp32_by_key[tkey]
                        a2 = numpy_helper.to_array(t2)
                        if t1.data_type == TensorProto.FLOAT16:
                            if not np.array_equal(_fp32_to_fp16_array(tfm(p2_sd_np[sd_key])), a2):
                                ok = False
                                break
                            fp16_map.append((kind, idx, sd_key, tfm, True))
                        elif t1.data_type == TensorProto.FLOAT:
                            if not np.array_equal(tfm(p2_sd_np[sd_key]).astype(np.float32, copy=False), a2):
                                ok = False
                                break
                            fp16_map.append((kind, idx, sd_key, tfm, False))
                        else:
                            ok = False
                            break

        if ok:
            for kind, idx, _, _ in fp32_map:
                tproto = m1_32.graph.initializer[idx] if kind == "init" else m1_32.graph.node[idx].attribute[0].t
                tproto.ClearField("float_data")
                tproto.ClearField("raw_data")
            self._fp32_skeleton = m1_32.SerializeToString()
            if m1_16 is not None:
                for kind, idx, _, _, _ in fp16_map:
                    tproto = m1_16.graph.initializer[idx] if kind == "init" else m1_16.graph.node[idx].attribute[0].t
                    tproto.ClearField("float_data")
                    tproto.ClearField("int32_data")
                    tproto.ClearField("raw_data")
                self._fp16_skeleton = m1_16.SerializeToString()
            else:
                self._fp16_skeleton = None
            self._fp32_map = fp32_map
            self._fp16_map = fp16_map
            self._needed_keys = {k for _, _, k, _ in fp32_map} | {k for _, _, k, _, _ in fp16_map}
            self._verified = True
            return self.export(module, fp32_path, input_dim, fp16_path, write_fp32=True)

        # Unrecognized constant-folded architecture: use standard full export.
        self._export_fn(module, fp32_path, input_dim)
        fp16_out = (
            convert_onnx_fp16(fp32_path, fp16_path)
            if (self._make_fp16 and fp16_path is not None)
            else None
        )
        return str(fp32_path), fp16_out

    def export(
        self,
        module: nn.Module,
        fp32_path: Path,
        input_dim: int,
        fp16_path: Path | None = None,
        *,
        write_fp32: bool = True,
    ) -> tuple[str | None, str | None]:
        """Export updated weights to `fp32_path` (if `write_fp32`) and `fp16_path`
        (if `make_fp16` and `fp16_path` is provided)."""
        if not self._initialized:
            return self._init_template(module, fp32_path, input_dim, fp16_path)

        if not self._verified:
            self._export_fn(module, fp32_path, input_dim)
            fp16_out = (
                convert_onnx_fp16(fp32_path, fp16_path)
                if (self._make_fp16 and fp16_path is not None)
                else None
            )
            return str(fp32_path), fp16_out

        import numpy as np

        module.eval()
        sd = module.state_dict()
        sd_np = {
            k: sd[k].detach().cpu().numpy().astype(np.float32, copy=False)
            for k in self._needed_keys
        }
        transformed: dict[tuple[str, int], np.ndarray] = {}

        import onnx

        fp32_out: str | None = None
        if write_fp32:
            assert self._fp32_skeleton is not None
            m32 = onnx.ModelProto()
            m32.ParseFromString(self._fp32_skeleton)
            for kind, idx, sd_key, tfm in self._fp32_map:
                tproto = m32.graph.initializer[idx] if kind == "init" else m32.graph.node[idx].attribute[0].t
                arr = np.ascontiguousarray(tfm(sd_np[sd_key]), dtype=np.float32)
                transformed[(sd_key, id(tfm))] = arr
                tproto.raw_data = arr.tobytes()
            fp32_out = self._write_atomic(fp32_path, m32.SerializeToString())

        fp16_out: str | None = None
        if self._make_fp16 and fp16_path is not None:
            assert self._fp16_skeleton is not None
            m16 = onnx.ModelProto()
            m16.ParseFromString(self._fp16_skeleton)
            for kind, idx, sd_key, tfm, is_fp16 in self._fp16_map:
                tproto = m16.graph.initializer[idx] if kind == "init" else m16.graph.node[idx].attribute[0].t
                arr = transformed.get((sd_key, id(tfm)))
                if arr is None:
                    arr = np.ascontiguousarray(tfm(sd_np[sd_key]), dtype=np.float32)
                if is_fp16:
                    tproto.raw_data = _fp32_to_fp16_array(arr).tobytes()
                else:
                    tproto.raw_data = arr.tobytes()
            fp16_out = self._write_atomic(fp16_path, m16.SerializeToString())

        return fp32_out, fp16_out
