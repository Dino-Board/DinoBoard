"""Zero newly activated dual-edition feature rows in Burgundy V2 TokenTransformer models (.onnx & .pt).

Because these 23 (token_type, feat_col) entries were identically 0.0 across all states during prior
2019-only training, zeroing their input-projection rows `type_weight[t, col, :] = 0` (plus EMA and
optimizer momentum rows in checkpoints) makes existing networks:
  1. Mathematically identical (< 1e-6) on all 2019-edition states under the new dual-edition encoder;
  2. Immediately playable on 2011 1st-edition states (via C++ 1st-ed MCTS rules + dynamic existing
     knowledge-VP / buy-availability features);
  3. Seamlessly resumable (`--resume`) into 50/50 dual-edition training without step-0 off-policy shock.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper

HEADER_COLS = 7
TOKEN_DIM = 80

# Exact (token_type_id, feature_col_0based_after_header) pairs newly populated for dual-edition support.
BURGUNDY_DUAL_NEW_ROWS: tuple[tuple[int, int], ...] = (
    # Type 0 (Global): cols 59..64
    (0, 59), (0, 60), (0, 61), (0, 62), (0, 63), (0, 64),
    # Type 2 (DepotGoods): cols 65..67
    (2, 65), (2, 66), (2, 67),
    # Type 3 (DepotTile): cols 54..57
    (3, 54), (3, 55), (3, 56), (3, 57),
    # Type 4 (BlackTile): cols 54..57
    (4, 54), (4, 55), (4, 56), (4, 57),
    # Type 5 (StorageTile): cols 65..66
    (5, 65), (5, 66),
    # Type 6 (OwnHex): cols 65..66
    (6, 65), (6, 66),
    # Type 7 (OppHex): cols 65..66
    (7, 65), (7, 66),
)


def adapt_onnx(src: Path, dst: Path | None = None, verify: bool = True) -> float:
    target = dst if dst is not None else src
    model = onnx.load(str(src))
    matched = [
        init for init in model.graph.initializer
        if tuple(init.dims) == (8, 73, 192) and ("type_weight" in init.name or init.name == "type_weight")
    ]
    if not matched:
        matched = [init for init in model.graph.initializer if tuple(init.dims) == (8, 73, 192)]
    if len(matched) != 1:
        raise RuntimeError(f"{src}: expected exactly 1 (8, 73, 192) type_weight initializer, found {[i.name for i in matched]}")

    init = matched[0]
    arr = numpy_helper.to_array(init).copy()
    orig_dtype = np.float16 if init.data_type == TensorProto.FLOAT16 else arr.dtype
    for t_id, col in BURGUNDY_DUAL_NEW_ROWS:
        arr[t_id, col, :] = 0
    new_init = numpy_helper.from_array(arr.astype(orig_dtype), name=init.name)
    init.CopyFrom(new_init)

    tmp = target.with_name(f".tmp_{os.getpid()}_{target.name}")
    onnx.save(model, str(tmp))
    os.replace(tmp, target)

    max_diff = 0.0
    if verify:
        sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        feed_dtype = np.float16 if "float16" in inp.type else np.float32
        # Construct a valid 111-token padded input covering all 8 token types (0..7)
        rng = np.random.default_rng(42)
        x = np.zeros((111, TOKEN_DIM), dtype=np.float32)
        counts = [1, 2, 6, 12, 4, 6, 37, 37]
        idx = 0
        for t_id, cnt in enumerate(counts):
            for _ in range(cnt):
                x[idx, 0] = 1.0  # valid
                x[idx, 1] = float(1 if t_id < 6 else 0)
                x[idx, 2] = 0.0
                x[idx, 3] = float(t_id)
                x[idx, HEADER_COLS:76] = rng.uniform(-0.5, 0.5, size=(69,)).astype(np.float32)
                idx += 1
        y = x.copy()
        for t_id, col in BURGUNDY_DUAL_NEW_ROWS:
            sel = (x[:, 0] == 1.0) & (x[:, 3] == float(t_id))
            x[sel, HEADER_COLS + col] = 0.0
            y[sel, HEADER_COLS + col] = rng.uniform(-2.0, 2.0, size=(int(sel.sum()),)).astype(np.float32)
        out_x = sess.run(None, {inp.name: x.reshape(1, -1).astype(feed_dtype)})
        out_y = sess.run(None, {inp.name: y.reshape(1, -1).astype(feed_dtype)})
        max_diff = max(
            float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max())
            for a, b in zip(out_x, out_y)
        )
        tol = 1e-5 if feed_dtype == np.float32 else 1e-3
        if max_diff > tol:
            raise RuntimeError(f"{target}: zeroed rows still affect output (max_diff={max_diff:.3e})")
    return max_diff


def adapt_onnx_with_fp16_sidecar(fp32_path: Path, verify: bool = True) -> None:
    d32 = adapt_onnx(fp32_path, verify=verify)
    print(f"[ONNX FP32] adapted {fp32_path} (invariance diff={d32:.2e})")
    fp16_path = fp32_path.parent / "fp16" / fp32_path.name
    if fp16_path.is_file():
        # Ensure mtime(fp16) >= mtime(fp32) so C++ BatchedPolicyValueEvaluator prefers FP16!
        time.sleep(0.05)
        d16 = adapt_onnx(fp16_path, verify=verify)
        st32 = fp32_path.stat()
        st16 = fp16_path.stat()
        if st16.st_mtime_ns < st32.st_mtime_ns:
            os.utime(fp16_path, ns=(st32.st_atime_ns, st32.st_mtime_ns + 1_000_000))
        print(f"[ONNX FP16] adapted {fp16_path} (invariance diff={d16:.2e})")


def adapt_checkpoint(ckpt_path: Path, backup_dir: Path | None = None) -> dict[str, int]:
    import torch

    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        bak = backup_dir / f"{ckpt_path.name}.pre_dual_bak"
        if not bak.exists():
            shutil.copy2(ckpt_path, bak)
            print(f"[CKPT] backed up {ckpt_path} -> {bak}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    stats = {"model": 0, "ema": 0, "opt_buffers": 0}

    for sd_key, stat_key in (("model_state_dict", "model"), ("ema_state_dict", "ema")):
        sd = ckpt.get(sd_key)
        if not isinstance(sd, dict):
            continue
        for k, v in sd.items():
            if torch.is_tensor(v) and tuple(v.shape) == (8, 73, 192) and k.endswith("type_weight"):
                v_new = v.clone()
                for t_id, col in BURGUNDY_DUAL_NEW_ROWS:
                    v_new[t_id, col, :] = 0
                sd[k] = v_new
                stats[stat_key] += 1

    opt_sd = ckpt.get("optimizer_state_dict")
    if isinstance(opt_sd, dict) and isinstance(opt_sd.get("state"), dict):
        for p_state in opt_sd["state"].values():
            if not isinstance(p_state, dict):
                continue
            for bk, bv in list(p_state.items()):
                if torch.is_tensor(bv) and tuple(bv.shape) == (8, 73, 192):
                    bv_new = bv.clone()
                    for t_id, col in BURGUNDY_DUAL_NEW_ROWS:
                        bv_new[t_id, col, :] = 0
                    p_state[bk] = bv_new
                    stats["opt_buffers"] += 1

    if stats["model"] == 0:
        raise RuntimeError(f"{ckpt_path}: did not find (8, 73, 192) type_weight in model_state_dict")

    tmp = ckpt_path.with_name(f".tmp_{os.getpid()}_{ckpt_path.name}")
    torch.save(ckpt, str(tmp))
    os.replace(tmp, ckpt_path)
    print(f"[CKPT] adapted {ckpt_path}: {stats}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", nargs="*", default=[], help="FP32 ONNX path(s); auto-adapts fp16/<name> sidecar too")
    ap.add_argument("--onnx-dir", type=str, default="", help="Adapt all *.onnx (and fp16/*.onnx) in directory")
    ap.add_argument("--checkpoint", type=str, default="", help="PyTorch checkpoint.pt to adapt in-place")
    ap.add_argument("--backup-dir", type=str, default="", help="Optional backup directory outside model/ dir")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    verify = not args.no_verify
    bdir = Path(args.backup_dir) if args.backup_dir else None

    for p_str in args.onnx:
        p = Path(p_str)
        if bdir is not None and p.is_file():
            bdir.mkdir(parents=True, exist_ok=True)
            bak = bdir / f"{p.name}.pre_dual_bak"
            if not bak.exists():
                shutil.copy2(p, bak)
        adapt_onnx_with_fp16_sidecar(p, verify=verify)

    if args.onnx_dir:
        d = Path(args.onnx_dir)
        fp32_files = sorted(p for p in d.glob("*.onnx") if p.is_file())
        for i, p in enumerate(fp32_files):
            # Verify first & last to stay fast across 40+ opponent-pool snapshots
            do_v = verify and (i == 0 or i == len(fp32_files) - 1)
            adapt_onnx_with_fp16_sidecar(p, verify=do_v)
        print(f"[ONNX-DIR] adapted {len(fp32_files)} models (plus fp16 sidecars) in {d}")

    if args.checkpoint:
        adapt_checkpoint(Path(args.checkpoint), backup_dir=bdir)


if __name__ == "__main__":
    main()
