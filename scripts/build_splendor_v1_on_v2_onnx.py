"""Build the Splendor V1 (`splendor_tok_2p.onnx`, 70-action) -> V2 (`153`-action) ONNX bridge.

Generates:
  - games/splendor/model/splendor_tok_v1_on_v2_2p.onnx
  - games/splendor/model/fp16/splendor_tok_v1_on_v2_2p.onnx  (with mtime >= fp32)

Input adaptation on `features [B, 810]` (27 tokens x 30 floats):
  - Set `token(0)` `kNormal` (`features[:, 10] = max(features[:, 10], features[:, 15])`)
  - Zero out V2-only `token(0)` `f[13..26]` (`features[:, 15:29] = 0`)
  - Run V1 `splendor_tok_2p.onnx` -> `v1_policy [B, 70]`, `value [B, 2]`

Output adaptation `v1_policy [B, 70]` -> `policy [B, 153]`:
  - `0..62`   : `v1_policy[:, 0:63]` (identity: buy/reserve/take/noble)
  - `63..68`  : `[+20, -20, -20, -20, -20, -20]` (`kChoosePayment`: deterministic `pay_normal`)
  - `69..74`  : `v1_policy[:, 63:69]` (`Return1`)
  - `75..95`  : `0.5 * (v1_policy[:, 63+c1] + v1_policy[:, 63+c2])` (`Return2`, `return_two_combos()`)
  - `96..151` : `(v1_policy[:, 63+c1] + v1_policy[:, 63+c2] + v1_policy[:, 63+c3]) / 3.0` (`Return3`)
  - `152`     : `v1_policy[:, 69]` (`Pass`)
  - `value`   : `[B, 2]` passed straight through.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.model import convert_onnx_fp16

RETURN2_COMBOS: list[tuple[int, int]] = list(itertools.combinations_with_replacement(range(6), 2))
RETURN3_COMBOS: list[tuple[int, int, int]] = list(itertools.combinations_with_replacement(range(6), 3))
assert len(RETURN2_COMBOS) == 21 and len(RETURN3_COMBOS) == 56


def build_policy_bridge_weights() -> tuple[np.ndarray, np.ndarray]:
    """Return `(W, b)` of shapes `(70, 153)` and `(153,)` mapping V1 logits to V2 logits."""
    w = np.zeros((70, 153), dtype=np.float32)
    b = np.zeros((153,), dtype=np.float32)

    # 0..62: identity
    for a in range(63):
        w[a, a] = 1.0

    # 63..68: kChoosePayment ([+20, -20, -20, -20, -20, -20])
    b[63] = 20.0
    b[64:69] = -20.0

    # 69..74: Return1
    for t in range(6):
        w[63 + t, 69 + t] = 1.0

    # 75..95: Return2
    for idx, (c1, c2) in enumerate(RETURN2_COMBOS):
        w[63 + c1, 75 + idx] += 0.5
        w[63 + c2, 75 + idx] += 0.5

    # 96..151: Return3
    third = np.float32(1.0 / 3.0)
    for idx, (c1, c2, c3) in enumerate(RETURN3_COMBOS):
        w[63 + c1, 96 + idx] += third
        w[63 + c2, 96 + idx] += third
        w[63 + c3, 96 + idx] += third

    # 152: Pass
    w[69, 152] = 1.0
    return w, b


def reference_bridge(v1_sess: ort.InferenceSession, x_v2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference implementation of the V1->V2 feature & policy bridge."""
    x = x_v2.astype(np.float32, copy=True)
    x[:, 10] = np.maximum(x[:, 10], x[:, 15])
    x[:, 15:29] = 0.0
    v1_pol, v1_val = v1_sess.run(["policy", "value"], {"features": x})
    w, b = build_policy_bridge_weights()
    v2_pol = v1_pol @ w + b
    return v2_pol, v1_val


def wrap_v1_to_v2_model(src_model: onnx.ModelProto) -> onnx.ModelProto:
    """Wrap an existing V1 ONNX ModelProto (FP32 or FP16 with FP32 IO) into V2 `[B, 810] -> [B, 153], [B, 2]`."""
    model = onnx.ModelProto()
    model.CopyFrom(src_model)
    g = model.graph

    v1_feat_name = "_v1_bridge_features"
    v1_pol_name = "_v1_bridge_policy"

    # Redirect existing V1 nodes that read `features` or write `policy`.
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp == "features":
                node.input[i] = v1_feat_name
        for i, out in enumerate(node.output):
            if out == "policy":
                node.output[i] = v1_pol_name
    for vi in g.value_info:
        if vi.name == "features":
            vi.name = v1_feat_name
        elif vi.name == "policy":
            vi.name = v1_pol_name

    # Initializers for input slicing & output linear head (always FP32 at IO boundary).
    p = "_v2_bridge_"
    inits = [
        numpy_helper.from_array(np.array([1], dtype=np.int64), name=p + "axis1"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name=p + "i0"),
        numpy_helper.from_array(np.array([10], dtype=np.int64), name=p + "i10"),
        numpy_helper.from_array(np.array([11], dtype=np.int64), name=p + "i11"),
        numpy_helper.from_array(np.array([15], dtype=np.int64), name=p + "i15"),
        numpy_helper.from_array(np.array([16], dtype=np.int64), name=p + "i16"),
        numpy_helper.from_array(np.array([29], dtype=np.int64), name=p + "i29"),
        numpy_helper.from_array(np.array([810], dtype=np.int64), name=p + "i810"),
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), name=p + "zero_f32"),
    ]
    w, b = build_policy_bridge_weights()
    inits.append(numpy_helper.from_array(w, name=p + "pol_w"))
    inits.append(numpy_helper.from_array(b, name=p + "pol_b"))
    g.initializer.extend(inits)

    pre_nodes = [
        helper.make_node("Slice", ["features", p + "i0", p + "i10", p + "axis1"], [p + "s_0_10"], name=p + "slice_0_10"),
        helper.make_node("Slice", ["features", p + "i10", p + "i11", p + "axis1"], [p + "s_10"], name=p + "slice_10"),
        helper.make_node("Slice", ["features", p + "i11", p + "i15", p + "axis1"], [p + "s_11_15"], name=p + "slice_11_15"),
        helper.make_node("Slice", ["features", p + "i15", p + "i16", p + "axis1"], [p + "s_15"], name=p + "slice_15"),
        helper.make_node("Max", [p + "s_10", p + "s_15"], [p + "k_normal"], name=p + "max_knormal"),
        helper.make_node("Slice", ["features", p + "i15", p + "i29", p + "axis1"], [p + "s_15_29"], name=p + "slice_15_29"),
        helper.make_node("Mul", [p + "s_15_29", p + "zero_f32"], [p + "z_15_29"], name=p + "zero_15_29"),
        helper.make_node("Slice", ["features", p + "i29", p + "i810", p + "axis1"], [p + "s_29_810"], name=p + "slice_29_810"),
        helper.make_node(
            "Concat",
            [p + "s_0_10", p + "k_normal", p + "s_11_15", p + "z_15_29", p + "s_29_810"],
            [v1_feat_name],
            name=p + "concat_v1_features",
            axis=1,
        ),
    ]
    post_nodes = [
        helper.make_node("MatMul", [v1_pol_name, p + "pol_w"], [p + "pol_mm"], name=p + "pol_matmul"),
        helper.make_node("Add", [p + "pol_mm", p + "pol_b"], ["policy"], name=p + "pol_add"),
    ]

    orig_nodes = list(g.node)
    del g.node[:]
    g.node.extend(pre_nodes)
    g.node.extend(orig_nodes)
    g.node.extend(post_nodes)

    # Update `policy` graph output dim from 70 -> 153 while preserving batch dim param.
    for out_vi in g.output:
        if out_vi.name == "policy":
            dims = out_vi.type.tensor_type.shape.dim
            if len(dims) == 2:
                dims[1].ClearField("dim_param")
                dims[1].dim_value = 153
    return model


def build_splendor_v1_on_v2_onnx(
    src_fp32: Path | None = None,
    dst_fp32: Path | None = None,
    dst_fp16: Path | None = None,
    *,
    verify: bool = True,
) -> tuple[Path, Path]:
    model_dir = PROJECT_ROOT / "games" / "splendor" / "model"
    src32 = src_fp32 or (model_dir / "splendor_tok_2p.onnx")
    out32 = dst_fp32 or (model_dir / "splendor_tok_v1_on_v2_2p.onnx")
    out16 = dst_fp16 or (model_dir / "fp16" / out32.name)

    v1_fp32 = onnx.load(str(src32))
    v2_fp32 = wrap_v1_to_v2_model(v1_fp32)
    out32.parent.mkdir(parents=True, exist_ok=True)
    tmp32 = out32.with_name(f".tmp_{os.getpid()}_{out32.name}")
    onnx.save(v2_fp32, str(tmp32))
    os.replace(tmp32, out32)

    # Build FP16 sidecar: prefer wrapping the existing verified FP16 V1 sidecar if available
    # (preserves any custom com.microsoft MHA FP16 nodes identically), else convert_onnx_fp16.
    src16 = src32.parent / "fp16" / src32.name
    out16.parent.mkdir(parents=True, exist_ok=True)
    if src16.is_file():
        v2_fp16 = wrap_v1_to_v2_model(onnx.load(str(src16)))
        tmp16 = out16.with_name(f".tmp_{os.getpid()}_{out16.name}")
        onnx.save(v2_fp16, str(tmp16))
        os.replace(tmp16, out16)
    else:
        convert_onnx_fp16(out32, out16)

    # Ensure mtime(fp16) >= mtime(fp32) so C++ evaluator prefers the FP16 sidecar.
    time.sleep(0.02)
    st32 = out32.stat()
    os.utime(out16, ns=(st32.st_atime_ns, st32.st_mtime_ns + 1_000_000))

    if verify:
        sess_v1 = ort.InferenceSession(str(src32), providers=["CPUExecutionProvider"])
        sess_32 = ort.InferenceSession(str(out32), providers=["CPUExecutionProvider"])
        sess_16 = ort.InferenceSession(str(out16), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(12345)
        x = rng.uniform(0.0, 1.0, size=(8, 810)).astype(np.float32)
        # Exercise both normal stage (row 0..3) and kChoosePayment stage (row 4..7)
        x[:4, 10] = 1.0
        x[:4, 15] = 0.0
        x[4:, 10] = 0.0
        x[4:, 15] = 1.0
        x[4:, 16:29] = rng.uniform(-3.0, 3.0, size=(4, 13)).astype(np.float32)

        ref_pol, ref_val = reference_bridge(sess_v1, x)
        got32_pol, got32_val = sess_32.run(["policy", "value"], {"features": x})
        got16_pol, got16_val = sess_16.run(["policy", "value"], {"features": x})

        assert got32_pol.shape == (8, 153) and got32_val.shape == (8, 2)
        assert got16_pol.shape == (8, 153) and got16_val.shape == (8, 2)
        np.testing.assert_allclose(got32_pol, ref_pol, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got32_val, ref_val, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got16_pol, ref_pol, atol=5e-2, rtol=5e-2)
        np.testing.assert_allclose(got16_val, ref_val, atol=2e-2, rtol=2e-2)

    return out32, out16


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Splendor V1->V2 153-action ONNX bridge")
    ap.add_argument("--src", type=str, default="", help="Source V1 splendor_tok_2p.onnx")
    ap.add_argument("--dst", type=str, default="", help="Output V2 FP32 ONNX path")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    out32, out16 = build_splendor_v1_on_v2_onnx(
        src_fp32=Path(args.src) if args.src else None,
        dst_fp32=Path(args.dst) if args.dst else None,
        verify=not args.no_verify,
    )
    print(f"Built FP32 bridge: {out32} ({out32.stat().st_size} bytes)")
    print(f"Built FP16 bridge: {out16} ({out16.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
