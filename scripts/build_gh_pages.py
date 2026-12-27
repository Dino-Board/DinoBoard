#!/usr/bin/env python3
"""Build a self-contained static GitHub Pages bundle for DinoBoard.

Everything runs 100% locally in the user's browser:
  - C++17 game engine + MCTS + tail solver + belief trackers compiled to WASM
    via Emscripten (Asyncify).
  - Trained ONNX policy/value & belief models downloaded on-demand into the
    browser's Cache API and executed via onnxruntime-web inside a Web Worker.
  - Zero backend server required.

Usage:
  python3 scripts/build_gh_pages.py --base-path /DinoBoard --out dist_pages
  python3 scripts/build_gh_pages.py --base-path "" --out dist_pages   # local test
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ORT_WEB_VERSION = "1.20.1"
ORT_WEB_FILES = (
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
)
ORT_WEB_MIRRORS = (
    f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_WEB_VERSION}/dist/",
    f"https://unpkg.com/onnxruntime-web@{ORT_WEB_VERSION}/dist/",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "platform"))

from model_paths import find_belief_model_path, find_model_path  # noqa: E402


def resolve_web_profile(game_id: str, profile_name: str) -> dict:
    """Resolve games/<id>/config/{mcts,web}.json using stdlib only (no dinoboard_engine)."""
    cfg_dir = PROJECT_ROOT / "games" / game_id / "config"
    merged: dict = {}
    mcts_path = cfg_dir / "mcts.json"
    if mcts_path.exists():
        merged.update(json.loads(mcts_path.read_text(encoding="utf-8")))
    web_path = cfg_dir / "web.json"
    if web_path.exists():
        web_cfg = json.loads(web_path.read_text(encoding="utf-8"))
        if profile_name in web_cfg:
            merged.update(web_cfg[profile_name])
    return {
        "simulations": int(merged.get("simulations", 100)),
        "world_cap": int(merged.get("world_cap", 0)),
        "c_puct": float(merged.get("c_puct", 1.4)),
        "fpu_reduction": merged.get("fpu_reduction", None),
        "temperature": float(merged.get("temperature", 0.0)),
        "opponent_selection": str(merged.get("opponent_selection", "puct")),
        "top_k": int(merged.get("top_k", 0)),
        "search": dict(merged.get("search") or {}),
        "tail_solve": {
            "enabled": bool(merged.get("tail_solve_enabled", False)),
            "depth_limit": int(merged.get("tail_solve_depth_limit", 12)),
            "node_budget": int(merged.get("tail_solve_node_budget", 50000)),
            "auxiliary_weight": float(merged.get("tail_solve_auxiliary_weight", 0.01)),
        },
    }


def load_heuristic_web_selector(game_id: str) -> dict:
    """Read games/<id>/config/heuristic.json::selectors.web using stdlib only."""
    p = PROJECT_ROOT / "games" / game_id / "config" / "heuristic.json"
    if p.exists():
        cfg = json.loads(p.read_text(encoding="utf-8"))
        sel = cfg.get("selectors", {}).get("web")
        if isinstance(sel, dict):
            return sel
    return {"name": "rule_v1", "temperature": 0.0}


def load_web_games() -> list[dict]:
    manifest = json.loads((PROJECT_ROOT / "games" / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for entry in manifest["games"]:
        gid = entry["id"]
        if not entry.get("enabled", True):
            continue
        if not (PROJECT_ROOT / "games" / gid / "web" / "index.html").exists():
            continue
        cfg_path = PROJECT_ROOT / "games" / gid / "config" / "game.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not cfg.get("web_enabled", True):
            continue
        web_variants = cfg.get("web_variants", {})
        pl = cfg["players"]
        variants_cfg = cfg.get("variants", {})
        has_model = False
        for n in range(pl["min"], pl["max"] + 1):
            wv = web_variants.get(str(n))
            cand = f"{gid}_{n}p"
            if wv is not None:
                actual = wv
            elif cand in variants_cfg:
                actual = cand
            else:
                actual = gid
            if find_model_path(actual):
                has_model = True
                break
        if not has_model:
            continue
        out.append(entry)
    return out


def compile_wasm(web_games: list[dict], wasm_out_dir: Path, jobs: int) -> None:
    empp = shutil.which("em++")
    if not empp:
        raise RuntimeError(
            "em++ not found in PATH. Install Emscripten (emsdk) or run inside "
            "GitHub Actions (mymindstorm/setup-emsdk)."
        )

    wasm_out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = wasm_out_dir / "_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    sources: list[Path] = [
        PROJECT_ROOT / "wasm" / "wasm_bridge.cpp",
        PROJECT_ROOT / "engine" / "core" / "action_constraint.cpp",
        PROJECT_ROOT / "engine" / "core" / "mask_state_impl.cpp",
        PROJECT_ROOT / "engine" / "core" / "heuristic_registry.cpp",
        PROJECT_ROOT / "engine" / "core" / "belief_sequence.cpp",
        PROJECT_ROOT / "engine" / "search" / "net_mcts.cpp",
        PROJECT_ROOT / "engine" / "search" / "search_algorithm.cpp",
        PROJECT_ROOT / "engine" / "search" / "exact_bag_search.cpp",
        PROJECT_ROOT / "engine" / "search" / "rollout_search.cpp",
        PROJECT_ROOT / "engine" / "search" / "turn_beam_search.cpp",
        PROJECT_ROOT / "engine" / "search" / "tail_solver.cpp",
        PROJECT_ROOT / "engine" / "infer" / "onnx_policy_value_evaluator.cpp",
        PROJECT_ROOT / "heuristic" / "random_heuristic.cpp",
        PROJECT_ROOT / "heuristic" / "mcts_pv_heuristic.cpp",
    ]
    for entry in web_games:
        gid = entry["id"]
        for rel in entry["sources"]:
            sources.append(PROJECT_ROOT / "games" / gid / rel)

    cflags = [
        "-std=c++17",
        "-O2",
        "-fexceptions",
        "-DBOARD_AI_WASM_STUB_ONNX_HEURISTIC",
        f"-I{PROJECT_ROOT}",
        f"-I{PROJECT_ROOT / 'engine'}",
    ]

    # Parallel compile each .cpp -> .o
    from concurrent.futures import ThreadPoolExecutor

    def compile_one(src: Path) -> Path:
        rel_key = src.relative_to(PROJECT_ROOT).as_posix().replace("/", "__")
        obj = obj_dir / (rel_key + ".o")
        cmd = [empp, *cflags, "-c", str(src), "-o", str(obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed compiling {src}:\n{res.stderr}")
        return obj

    print(f"[wasm] Compiling {len(sources)} C++ translation units with {jobs} workers...")
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        objs = list(pool.map(compile_one, sources))

    # Embed games/<id>/config/heuristic.json so C++ load_mcts_pv_heuristic_config works in VFS.
    embed_flags: list[str] = []
    for entry in web_games:
        gid = entry["id"]
        hjson = PROJECT_ROOT / "games" / gid / "config" / "heuristic.json"
        if hjson.exists():
            rel = hjson.relative_to(PROJECT_ROOT).as_posix()
            embed_flags += ["--embed-file", f"{rel}@/{rel}"]

    exported_funcs = [
        "_malloc",
        "_free",
        "_dino_available_games",
        "_dino_create_session",
        "_dino_destroy_session",
        "_dino_configure_tail_solve",
        "_dino_get_snapshot",
        "_dino_get_full_state",
        "_dino_get_action_info",
        "_dino_apply_action",
        "_dino_run_mcts",
        "_dino_run_heuristic",
        "_dino_free_string",
    ]
    exported_rt = ["ccall", "UTF8ToString", "stringToUTF8", "lengthBytesUTF8", "HEAPF32"]

    out_js = wasm_out_dir / "dinoboard_wasm.js"
    link_cmd = [
        empp,
        "-std=c++17",
        "-O2",
        "-fexceptions",
        *[str(o) for o in objs],
        *embed_flags,
        "-sMODULARIZE=1",
        "-sEXPORT_NAME=createDinoBoardModule",
        "-sASYNCIFY=1",
        "-sASYNCIFY_STACK_SIZE=262144",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sINITIAL_MEMORY=67108864",
        "-sSTACK_SIZE=4194304",
        "-sENVIRONMENT=worker",
        f"-sEXPORTED_FUNCTIONS={json.dumps(exported_funcs)}",
        f"-sEXPORTED_RUNTIME_METHODS={json.dumps(exported_rt)}",
        "-o",
        str(out_js),
    ]
    print(f"[wasm] Linking {out_js.name} + dinoboard_wasm.wasm...")
    res = subprocess.run(link_cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"em++ link failed:\n{res.stderr}\n{res.stdout}")

    shutil.rmtree(obj_dir, ignore_errors=True)
    wasm_size = (wasm_out_dir / "dinoboard_wasm.wasm").stat().st_size / (1024 * 1024)
    print(f"[wasm] Built dinoboard_wasm.wasm ({wasm_size:.2f} MB)")


def build_catalog_and_models(web_games: list[dict], out_dir: Path) -> dict:
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    copied_models: dict[str, Path] = {}

    catalog_games = []
    for entry in web_games:
        gid = entry["id"]
        cfg = json.loads((PROJECT_ROOT / "games" / gid / "config" / "game.json").read_text(encoding="utf-8"))
        web_variants = cfg.get("web_variants", {})
        pl = cfg["players"]
        variants_cfg = cfg.get("variants", {})

        # Determine active variant ids (all player counts + Harmonies Side A).
        active_vids: list[str] = []
        supported_ai_players: list[int] = []
        for n in range(pl["min"], pl["max"] + 1):
            wv = web_variants.get(str(n))
            cand = f"{gid}_{n}p"
            if wv is not None:
                actual = wv
            elif cand in variants_cfg:
                actual = cand
            else:
                actual = gid
            if actual not in active_vids:
                active_vids.append(actual)
            if find_model_path(actual):
                supported_ai_players.append(n)

        if gid == "harmonies" and "harmonies_a_tok" not in active_vids:
            active_vids.append("harmonies_a_tok")

        variant_models: dict[str, dict[str, str | None]] = {}
        for vid in active_vids:
            mp = find_model_path(vid)
            bp = find_belief_model_path(vid)
            m_name = Path(mp).name if mp else None
            b_name = Path(bp).name if bp else None
            if mp and m_name not in copied_models:
                shutil.copy2(mp, models_dir / m_name)
                copied_models[m_name] = Path(mp)
            if bp and b_name not in copied_models:
                shutil.copy2(bp, models_dir / b_name)
                copied_models[b_name] = Path(bp)
            variant_models[vid] = {"model": m_name, "belief": b_name}

        live_prof = resolve_web_profile(gid, "web_expert")
        anal_prof = resolve_web_profile(gid, "analysis")
        h_web = load_heuristic_web_selector(gid)

        catalog_games.append({
            "game_id": gid,
            "display_name": cfg.get("display_name", gid),
            "display_name_en": cfg.get("display_name_en", cfg.get("display_name", gid)),
            "players": pl,
            "has_web": True,
            "supported_ai_players": supported_ai_players,
            "victory_mode": cfg.get("victory_mode", "winner_takes"),
            "web_variants": web_variants,
            "variant_models": variant_models,
            "web_expert": live_prof,
            "analysis": {
                "simulations": anal_prof["simulations"],
                "world_cap": anal_prof["world_cap"],
            },
            "heuristic_web": h_web,
        })

    total_mb = sum((models_dir / n).stat().st_size for n in copied_models) / (1024 * 1024)
    print(f"[models] Copied {len(copied_models)} active ONNX models ({total_mb:.1f} MB)")

    config_dir = out_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    catalog = {"games": catalog_games}
    (config_dir / "web_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return catalog


def rewrite_text_for_base_path(text: str, base_path: str, is_html: bool) -> str:
    if base_path:
        # Rewrite static root-relative /static/ and /games/ paths, skipping
        # dynamic expressions like `base + '/static/...'` or `basePath + '/games/...'`.
        text = re.sub(
            r"(?<!\+ )(['\"])(/(?:static|games)/)",
            lambda m: f"{m.group(1)}{base_path}{m.group(2)}",
            text,
        )
        text = text.replace('href="/"', f'href="{base_path}/"')
    if is_html:
        inject = f'<script>window.__DINOBOARD_PAGES__ = {{ basePath: {json.dumps(base_path)} }};</script>'
        if "<head>" in text:
            text = text.replace("<head>", "<head>\n  " + inject, 1)
        else:
            text = inject + "\n" + text
    return text


def copy_static_and_games(web_games: list[dict], out_dir: Path, base_path: str) -> None:
    static_src = PROJECT_ROOT / "platform" / "static"
    static_dst = out_dir / "static"
    if static_dst.exists():
        shutil.rmtree(static_dst)
    shutil.copytree(static_src, static_dst)

    # Move index.html to site root as well.
    index_src = static_dst / "index.html"
    if index_src.exists():
        raw_index = index_src.read_text(encoding="utf-8")
        (out_dir / "index.html").write_text(
            rewrite_text_for_base_path(raw_index, base_path, is_html=True),
            encoding="utf-8",
        )
        index_src.unlink()

    # Rewrite static JS files for basePath (e.g. sidebar.js /games/ and href="/").
    # Skip static/wasm/* because those files prepend basePath dynamically.
    for js_file in static_dst.rglob("*.js"):
        if js_file.parent.name == "wasm":
            continue
        txt = js_file.read_text(encoding="utf-8")
        js_file.write_text(rewrite_text_for_base_path(txt, base_path, is_html=False), encoding="utf-8")

    # Copy each game's web/ folder to out_dir/games/<id>/
    for entry in web_games:
        gid = entry["id"]
        src_web = PROJECT_ROOT / "games" / gid / "web"
        dst_web = out_dir / "games" / gid
        if dst_web.exists():
            shutil.rmtree(dst_web)
        shutil.copytree(src_web, dst_web)
        for fp in dst_web.rglob("*"):
            if not fp.is_file():
                continue
            if fp.suffix in (".html", ".js"):
                txt = fp.read_text(encoding="utf-8")
                fp.write_text(
                    rewrite_text_for_base_path(txt, base_path, is_html=(fp.suffix == ".html")),
                    encoding="utf-8",
                )

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"[site] Assembled static site in {out_dir} (base_path={base_path!r})")


def bundle_ort_web(wasm_dir: Path) -> None:
    """Bundle onnxruntime-web WASM runtime locally (zero external CDN dependency)."""
    ort_dir = wasm_dir / "ort"
    ort_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for fname in ORT_WEB_FILES:
        dst = ort_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            total_bytes += dst.stat().st_size
            continue
        last_err = None
        for mirror in ORT_WEB_MIRRORS:
            url = mirror + fname
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "DinoBoard-Pages-Builder/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if not data:
                    raise RuntimeError("empty response")
                dst.write_bytes(data)
                total_bytes += len(data)
                last_err = None
                break
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise RuntimeError(f"Failed to download {fname} from ORT mirrors: {last_err}")
    print(f"[ort] Bundled onnxruntime-web@{ORT_WEB_VERSION} ({total_bytes / (1024 * 1024):.2f} MB) -> {ort_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DinoBoard static GitHub Pages bundle")
    ap.add_argument("--out", default="dist_pages", help="Output directory (default: dist_pages)")
    ap.add_argument("--base-path", default="/DinoBoard", help="URL base path (e.g. /DinoBoard or '')")
    ap.add_argument("--skip-wasm", action="store_true", help="Skip em++ compile (reuse existing wasm)")
    ap.add_argument("--skip-ort", action="store_true", help="Skip downloading self-hosted onnxruntime-web")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4)), help="Parallel compile jobs")
    args = ap.parse_args()

    base_path = args.base_path.rstrip("/")
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    web_games = load_web_games()
    print(f"[pages] Found {len(web_games)} web-enabled games: {[g['id'] for g in web_games]}")

    # Preserve existing wasm artifacts if --skip-wasm
    saved_wasm = None
    wasm_dir = out_dir / "static" / "wasm"
    if args.skip_wasm and (wasm_dir / "dinoboard_wasm.wasm").exists():
        saved_wasm = (
            (wasm_dir / "dinoboard_wasm.js").read_bytes(),
            (wasm_dir / "dinoboard_wasm.wasm").read_bytes(),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    copy_static_and_games(web_games, out_dir, base_path)
    build_catalog_and_models(web_games, out_dir)

    if not args.skip_ort:
        bundle_ort_web(wasm_dir)

    if args.skip_wasm:
        if saved_wasm:
            (wasm_dir / "dinoboard_wasm.js").write_bytes(saved_wasm[0])
            (wasm_dir / "dinoboard_wasm.wasm").write_bytes(saved_wasm[1])
            print("[wasm] Reused existing dinoboard_wasm.{js,wasm}")
        else:
            print("[wasm] Skipped WASM build (--skip-wasm)")
    else:
        compile_wasm(web_games, wasm_dir, jobs=args.jobs)


if __name__ == "__main__":
    main()
