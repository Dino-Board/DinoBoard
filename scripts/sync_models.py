#!/usr/bin/env python3
"""Declarative ONNX model manager for DinoBoard (`models/manifest.json` + GitHub Releases).

Examples:
  # Pull all missing models in models/manifest.json and ensure GPU FP16 caches:
  python scripts/sync_models.py

  # Pull only one or more games (ideal for single-game cloud training servers):
  python scripts/sync_models.py --game arknova,burgundy

  # Pull with a GitHub download mirror on domestic cloud servers:
  GITHUB_MIRROR=https://ghfast.top python scripts/sync_models.py --game arknova

  # Refresh stale/missing local fp16/*.onnx caches (<0.05s no-op when fresh):
  python scripts/sync_models.py --fp16-only

  # Verify local models against models/manifest.json:
  python scripts/sync_models.py --verify

  # Publish newly trained FP32 ONNX model(s) to GitHub Release & update manifest.json:
  python scripts/sync_models.py --publish games/arknova/model/arknova_2p.onnx
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "models" / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(path: Path, doc: dict) -> None:
    doc["models"] = sorted(doc.get("models", []), key=lambda e: e["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def get_github_token() -> str:
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for cmd in (
        ["git", "-C", str(REPO_ROOT), "credential", "fill"],
        ["/mnt/d/Git/mingw64/bin/git-credential-manager.exe", "get"],
    ):
        if cmd[0].startswith("/") and not os.path.exists(cmd[0]):
            continue
        try:
            proc = subprocess.run(
                cmd,
                input="protocol=https\nhost=github.com\n\n",
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            for line in proc.stdout.splitlines():
                if line.startswith("password="):
                    tok = line.split("=", 1)[1].strip()
                    if tok:
                        return tok
        except Exception:
            continue
    raise RuntimeError(
        "No GitHub token found. Export GITHUB_TOKEN or authenticate `git credential` for github.com."
    )


def _candidate_urls(url: str, mirror: str) -> list[str]:
    urls: list[str] = []
    if mirror:
        m = mirror.rstrip("/")
        urls.append(f"{m}/{url}")
    urls.append(url)
    return urls


def download_entry(entry: dict, *, root: Path, mirror: str, timeout: int = 180) -> str:
    rel_path = entry["path"]
    dst = root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    exp_size = int(entry["size_bytes"])
    exp_sha = entry["sha256"]
    tmp = dst.with_name(f".{dst.name}.part.{os.getpid()}")

    last_err: Exception | None = None
    for cand_url in _candidate_urls(entry["url"], mirror):
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    cand_url,
                    headers={"User-Agent": "DinoBoard-ModelSync/1.0"},
                )
                h = hashlib.sha256()
                got = 0
                with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        got += len(chunk)
                if got != exp_size:
                    raise RuntimeError(f"size mismatch for {rel_path}: got {got}, expected {exp_size}")
                actual_sha = h.hexdigest()
                if actual_sha != exp_sha:
                    raise RuntimeError(f"sha256 mismatch for {rel_path}: got {actual_sha}, expected {exp_sha}")
                tmp.replace(dst)
                return rel_path
            except Exception as e:
                last_err = e
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {rel_path}: {last_err}")


def ensure_fp16_files(fp32_paths: list[Path], *, force: bool = False) -> tuple[int, int]:
    """Ensure `<dir>/fp16/<name>.onnx` exists and has mtime >= `<dir>/<name>.onnx`.
    Fast path performs only stat() calls and avoids importing onnx/torch when fresh."""
    stale: list[tuple[Path, Path]] = []
    fresh = 0
    for src in fp32_paths:
        if not src.is_file():
            continue
        dst = src.parent / "fp16" / src.name
        if not force and dst.is_file():
            if dst.stat().st_mtime_ns >= src.stat().st_mtime_ns and dst.stat().st_size > 0:
                fresh += 1
                continue
        stale.append((src, dst))

    if not stale:
        return 0, fresh

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from training.model import convert_onnx_fp16
    except ImportError as e:
        print(f"[warn] Skipping FP16 conversion ({len(stale)} file(s)): {e}", file=sys.stderr)
        return 0, fresh

    converted = 0
    for src, dst in stale:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.fp16tmp.{os.getpid()}")
        try:
            convert_onnx_fp16(src, tmp)
            src_ns = src.stat().st_mtime_ns
            now_ns = max(time.time_ns(), src_ns + 1_000_000)
            os.utime(tmp, ns=(now_ns, now_ns))
            tmp.replace(dst)
            converted += 1
            print(f"[fp16] generated {dst.relative_to(REPO_ROOT) if dst.is_relative_to(REPO_ROOT) else dst}")
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return converted, fresh


def filter_entries(entries: list[dict], games_arg: list[str], online_only: bool) -> list[dict]:
    wanted_games: set[str] = set()
    for item in games_arg:
        for g in item.split(","):
            g = g.strip()
            if g:
                wanted_games.add(g)
    out = []
    for e in entries:
        if wanted_games and e["game"] not in wanted_games:
            continue
        if online_only and e.get("role", "online") != "online":
            continue
        out.append(e)
    return out


def cmd_fp16_only(doc: dict, args: argparse.Namespace, root: Path) -> int:
    entries = filter_entries(doc.get("models", []), args.game, args.online_only)
    targets: set[Path] = set()
    for e in entries:
        if args.fp16_all or e.get("fp16", False):
            p = root / e["path"]
            if p.is_file():
                targets.add(p)
    # Also refresh any existing fp16/<name>.onnx on disk whose source FP32 is newer
    games_dir = root / "games"
    if games_dir.is_dir():
        for fp16_file in games_dir.glob("*/model/fp16/*.onnx"):
            src = fp16_file.parent.parent / fp16_file.name
            if src.is_file():
                if not args.game or src.parts[-3] in {g.strip() for item in args.game for g in item.split(",") if g.strip()}:
                    targets.add(src)
    converted, fresh = ensure_fp16_files(sorted(targets), force=args.force)
    if args.verbose or converted > 0:
        print(f"[fp16] converted={converted}, already_fresh={fresh}")
    return 0


def cmd_verify(doc: dict, args: argparse.Namespace, root: Path) -> int:
    entries = filter_entries(doc.get("models", []), args.game, args.online_only)
    ok = modified = missing = fp16_stale = 0
    for e in entries:
        p = root / e["path"]
        if not p.is_file():
            print(f"[MISSING] {e['path']}")
            missing += 1
            continue
        sha = sha256_file(p)
        if sha == e["sha256"]:
            ok += 1
        else:
            print(f"[LOCAL-MODIFIED] {e['path']} (local={sha[:12]}, manifest={e['sha256'][:12]})")
            modified += 1
        if e.get("fp16", False) and not args.no_fp16:
            fp16_p = p.parent / "fp16" / p.name
            if not fp16_p.is_file() or fp16_p.stat().st_mtime_ns < p.stat().st_mtime_ns:
                print(f"[FP16-STALE] {e['path']}")
                fp16_stale += 1
    print(f"[verify] total={len(entries)} ok={ok} local_modified={modified} missing={missing} fp16_stale={fp16_stale}")
    if missing > 0 or (args.strict and (modified > 0 or fp16_stale > 0)):
        return 1
    return 0


def cmd_sync(doc: dict, args: argparse.Namespace, root: Path) -> int:
    entries = filter_entries(doc.get("models", []), args.game, args.online_only)
    to_download: list[dict] = []
    skipped_ok = 0
    skipped_local = 0

    for e in entries:
        p = root / e["path"]
        if p.is_file():
            sha = sha256_file(p)
            if sha == e["sha256"]:
                skipped_ok += 1
                continue
            if not args.force:
                print(f"[keep-local] {e['path']} differs from manifest (pass --force to overwrite)")
                skipped_local += 1
                continue
        to_download.append(e)

    if to_download:
        mb = sum(int(e["size_bytes"]) for e in to_download) / (1024 * 1024)
        print(f"[sync] Downloading {len(to_download)} model(s) ({mb:.1f} MB)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(download_entry, e, root=root, mirror=args.mirror): e["path"] for e in to_download}
            for fut in concurrent.futures.as_completed(futs):
                rel = fut.result()
                print(f"[downloaded] {rel}")
    else:
        print(f"[sync] All {len(entries)} model(s) present (ok={skipped_ok}, local_modified={skipped_local}).")

    if not args.no_fp16:
        fp16_targets = [
            root / e["path"]
            for e in entries
            if (args.fp16_all or e.get("fp16", False)) and (root / e["path"]).is_file()
        ]
        converted, fresh = ensure_fp16_files(fp16_targets, force=False)
        print(f"[fp16] converted={converted}, fresh={fresh}")
    return 0


def _gh_api(url: str, token: str, *, method: str = "GET", payload: dict | None = None, raw: bytes | None = None) -> dict | list | None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "DinoBoard-ModelSync/1.0",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw is not None:
        data = raw
        headers["Content-Type"] = "application/octet-stream"
        headers["Content-Length"] = str(len(raw))
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = resp.read()
        return json.loads(body.decode("utf-8")) if body else None


def cmd_publish(manifest_path: Path, doc: dict, args: argparse.Namespace, root: Path) -> int:
    token = get_github_token()
    repo = doc.get("repository", "Dino-Board/DinoBoard")
    tag = args.tag or doc.get("default_release_tag", "models-v1")

    rel = _gh_api(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", token)
    assert isinstance(rel, dict)
    rel_id = rel["id"]
    upload_base = rel["upload_url"].split("{", 1)[0]

    existing: dict[str, dict] = {}
    page = 1
    while True:
        items = _gh_api(f"https://api.github.com/repos/{repo}/releases/{rel_id}/assets?per_page=100&page={page}", token)
        assert isinstance(items, list)
        for a in items:
            existing[a["name"]] = a
        if len(items) < 100:
            break
        page += 1

    by_path = {e["path"]: e for e in doc.get("models", [])}

    for raw_p in args.publish:
        p = Path(raw_p).resolve() if Path(raw_p).is_absolute() else (root / raw_p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        rel_p = p.relative_to(root.resolve()).as_posix()
        parts = rel_p.split("/")
        if len(parts) < 4 or parts[0] != "games" or parts[2] != "model" or "/fp16/" in rel_p:
            raise ValueError(f"Expected FP32 model path under games/<game>/model/<name>.onnx, got: {rel_p}")
        game = parts[1]
        fname = p.name
        sha = sha256_file(p)
        sz = p.stat().st_size
        asset_name = f"{game}__{sha[:12]}__{fname}"

        ex = existing.get(asset_name)
        if ex and ex.get("state") == "uploaded" and ex.get("size") == sz:
            print(f"[publish] Asset already on Release {tag}: {asset_name}")
        else:
            if ex:
                _gh_api(f"https://api.github.com/repos/{repo}/releases/assets/{ex['id']}", token, method="DELETE")
            print(f"[publish] Uploading {asset_name} ({sz/1024/1024:.2f} MB) to {repo}@{tag}...")
            res = _gh_api(
                f"{upload_base}?name={urllib.parse.quote(asset_name)}",
                token,
                method="POST",
                raw=p.read_bytes(),
            )
            assert isinstance(res, dict) and res.get("size") == sz
            print(f"[publish] Uploaded {asset_name}")

        prev = by_path.get(rel_p, {})
        want_fp16 = (not args.no_fp16) if args.no_fp16 else prev.get("fp16", True)
        role = args.role or prev.get("role", "online")
        by_path[rel_p] = {
            "game": game,
            "path": rel_p,
            "role": role,
            "fp16": want_fp16,
            "size_bytes": sz,
            "sha256": sha,
            "release_tag": tag,
            "asset_name": asset_name,
            "url": f"https://github.com/{repo}/releases/download/{tag}/{asset_name}",
        }
        if want_fp16:
            ensure_fp16_files([p], force=args.force)

    doc["models"] = list(by_path.values())
    save_manifest(manifest_path, doc)
    print(f"[publish] Updated {manifest_path.relative_to(root.resolve())}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Sync, verify, convert FP16, or publish DinoBoard ONNX models.")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to models/manifest.json")
    ap.add_argument("--root", default=str(REPO_ROOT), help="Target repository root (e.g. DinoBoard or DinoBoard-service)")
    ap.add_argument("--game", "-g", action="append", default=[], help="Filter by game id(s), comma-separated")
    ap.add_argument("--online-only", action="store_true", help="Skip benchmark/teacher-only models")
    ap.add_argument("--mirror", default=os.environ.get("GITHUB_MIRROR", ""), help="Optional URL prefix mirror for GitHub Releases")
    ap.add_argument("--jobs", "-j", type=int, default=4, help="Parallel download workers")
    ap.add_argument("--force", action="store_true", help="Overwrite locally modified models / force FP16 reconversion")
    ap.add_argument("--no-fp16", action="store_true", help="Skip local FP16 generation")
    ap.add_argument("--fp16-only", action="store_true", help="Only generate/refresh local fp16/*.onnx caches (offline)")
    ap.add_argument("--fp16-all", action="store_true", help="Generate FP16 for all models, even flat MLPs with fp16=false")
    ap.add_argument("--verify", action="store_true", help="Verify local model SHA256s against manifest.json")
    ap.add_argument("--strict", action="store_true", help="With --verify, fail on local-modified or stale-fp16 models")
    ap.add_argument("--publish", nargs="+", metavar="ONNX_PATH", help="Upload FP32 ONNX model(s) to Release and update manifest.json")
    ap.add_argument("--role", choices=["online", "benchmark"], default=None, help="Model role for --publish (default: online or existing)")
    ap.add_argument("--tag", default=None, help="Release tag for --publish (default: manifest default_release_tag)")
    ap.add_argument("--verbose", "-v", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    manifest_path = Path(args.manifest)
    root = Path(args.root)
    doc = load_manifest(manifest_path)

    if args.publish:
        return cmd_publish(manifest_path, doc, args, root)
    if args.fp16_only:
        return cmd_fp16_only(doc, args, root)
    if args.verify:
        return cmd_verify(doc, args, root)
    return cmd_sync(doc, args, root)


if __name__ == "__main__":
    raise SystemExit(main())
