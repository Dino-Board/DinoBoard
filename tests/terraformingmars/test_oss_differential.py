"""Lockstep differential regression test against the OSS Terraforming Mars engine."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TM_DIR = REPO_ROOT / "games" / "terraformingmars"
HARNESS = TM_DIR / "tools" / "oss_diff_harness.ts"
OSS_DIR = Path("/tmp/tm_oss_ref/terraforming-mars")
TSX_BIN = OSS_DIR / "node_modules" / ".bin" / "tsx"
WORKER_BIN = Path("/tmp/tm_diff_worker")


def _find_node_dir() -> str | None:
    node = shutil.which("node")
    if node:
        return str(Path(node).parent)
    fallback = Path("/tmp/node/bin/node")
    return str(fallback.parent) if fallback.is_file() else None


def _compile_worker() -> None:
    srcs = [
        TM_DIR / "tools" / "tm_diff_worker.cpp",
        TM_DIR / "tm_data.cpp",
        TM_DIR / "tm_state.cpp",
        TM_DIR / "tm_rules.cpp",
        TM_DIR / "tm_rules_board.cpp",
        TM_DIR / "tm_rules_flow.cpp",
        TM_DIR / "tm_rules_cards.cpp",
        TM_DIR / "tm_rules_actions.cpp",
        REPO_ROOT / "engine" / "core" / "mask_state_impl.cpp",
    ]
    cmd = [
        "g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DTM_DIFF_HOOK",
        f"-I{REPO_ROOT}", *[str(s) for s in srcs], "-o", str(WORKER_BIN),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _run_harness(extra_args: list[str], env: dict[str, str], timeout_s: int) -> str:
    proc = subprocess.run(
        [str(TSX_BIN), str(HARNESS), *extra_args],
        cwd=str(OSS_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    assert proc.returncode == 0, f"harness failed:\n{proc.stdout}\n{proc.stderr}"
    assert "Failed=0" in proc.stdout and "PassRate=100.0%" in proc.stdout, proc.stdout
    return proc.stdout


def test_oss_differential_lockstep() -> None:
    if not OSS_DIR.is_dir() or not TSX_BIN.is_file():
        pytest.skip("OSS Terraforming Mars reference repo not installed at /tmp/tm_oss_ref")
    node_dir = _find_node_dir()
    if node_dir is None:
        pytest.skip("node binary not available")

    _compile_worker()
    env = os.environ.copy()
    env["PATH"] = f"{node_dir}:{env.get('PATH', '')}"

    if os.environ.get("TM_DIFF_FULL") == "1":
        out = _run_harness(["--suite1200"], env, timeout_s=360)
        assert "Total=1200 Passed=1200 Failed=0 PassRate=100.0%" in out, out
        assert "PlayedCards=215/215 Preludes=35/35 ActivatedCards=36 Corps=18/18 Milestones=20/20 Awards=20/20" in out, out
    else:
        # 52-game multi-map/mode smoke: 4 maps x 10 Prelude + Classic modes across 4 maps
        _run_harness(["--suite40"], env, timeout_s=120)
        _run_harness(["--mode", "base_ce_nodraft", "--games", "4"], env, timeout_s=120)
        _run_harness(["--mode", "base_only", "--games", "4"], env, timeout_s=120)
        _run_harness(["--mode", "beginner", "--games", "4"], env, timeout_s=120)
