#!/usr/bin/env bash
set -euo pipefail

SRC="/home/administrator/DinoBoard"
DST="/home/administrator/DinoBoard-service"
BACKUP="/home/administrator/DinoBoard-service_backup_20261229.tar.gz"
SO_NAME="dinoboard_engine.cpython-314-x86_64-linux-gnu.so"

if [[ ! -d "$SRC" || ! -d "$DST" ]]; then
  echo "ERROR: SRC ($SRC) or DST ($DST) missing" >&2
  exit 1
fi
if [[ ! -f "$SRC/$SO_NAME" ]]; then
  echo "ERROR: built $SRC/$SO_NAME missing" >&2
  exit 1
fi

echo "[1/4] Backing up DinoBoard-service uncommitted diff & modified files to $BACKUP ..."
META_DIR="$(mktemp -d /tmp/svc_backup_meta.XXXXXX)"
trap 'rm -rf "$META_DIR"' EXIT

git -C "$DST" status --short > "$META_DIR/git_status.txt"
git -C "$DST" diff HEAD -- ':(exclude)*.onnx' ':(exclude)*.onnx.*' ':(exclude)*.so' > "$META_DIR/git_diff_head.patch"

FILE_LIST="$META_DIR/files.txt"
git -C "$DST" status --porcelain -uall | python3 -c '
import sys, os
dst = sys.argv[1]
skip_parts = {".git", "model", "model_archived_random_init", "backup_v1_dec14", "build", "__pycache__"}
for line in sys.stdin:
    line = line.rstrip("\n")
    if len(line) < 4:
        continue
    status = line[:2]
    if "D" in status:
        continue
    path = line[3:]
    if " -> " in path:
        path = path.split(" -> ", 1)[1]
    if path.startswith("\"") and path.endswith("\""):
        path = path[1:-1]
    parts = set(path.split("/"))
    if parts & skip_parts:
        continue
    if path.endswith((".onnx", ".so", ".pyc")) or ".onnx." in path:
        continue
    full = os.path.join(dst, path)
    if os.path.isfile(full):
        print(path)
' "$DST" > "$FILE_LIST"

tar -czf "$BACKUP" \
  -C "$META_DIR" git_status.txt git_diff_head.patch \
  -C "$DST" -T "$FILE_LIST"
echo "Backup created: $(ls -lh "$BACKUP")"

echo "[2/4] Syncing code/configs from $SRC to $DST (preserving .git, model/, *.onnx, build/) ..."
RSYNC_EXCLUDES=(
  --exclude='.git'
  --exclude='model/'
  --exclude='model_archived_random_init/'
  --exclude='backup_v1_dec14/'
  --exclude='*.onnx'
  --exclude='*.onnx.*'
  --exclude='build/'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='.pytest_cache/'
)

for dir in engine bindings heuristic games training platform scripts; do
  rsync -a "${RSYNC_EXCLUDES[@]}" "$SRC/$dir/" "$DST/$dir/"
done

mkdir -p "$DST/models"
rsync -a "$SRC/models/manifest.json" "$DST/models/manifest.json"
rsync -a "$SRC/setup.py" "$DST/setup.py"
rsync -a "$SRC/CMakeLists.txt" "$DST/CMakeLists.txt"

echo "[3/4] Atomically staging and replacing $DST/$SO_NAME ..."
TMP_SO="$DST/.${SO_NAME}.tmp.$$"
cp -p "$SRC/$SO_NAME" "$TMP_SO"
mv -f "$TMP_SO" "$DST/$SO_NAME"

echo "[4/4] Verifying synced $DST/$SO_NAME ..."
ls -lh "$DST/$SO_NAME"
echo "Done. Note: running services (:8765 / :8768) were NOT restarted by this script."
