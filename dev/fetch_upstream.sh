#!/bin/bash
# Clone the pinned upstream tree (code + the 10 released policy checkpoints, about 0.75 GB) read-only into refs/upstream
# and check it against upstream.lock.json. Usage: dev/fetch_upstream.sh [target_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:-refs/upstream}
commit=$(python3 -c 'import json; print(json.load(open("upstream.lock.json"))["commit"])')
if [ ! -d "$dest/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet https://github.com/wangyenjen/MimicNow "$dest"
fi
git -C "$dest" -c advice.detachedHead=false checkout --quiet "$commit"
python3 - "$dest" <<'PY'
import hashlib, json, sys
root = sys.argv[1]
lock = json.load(open("upstream.lock.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
bad = [n for n, e in lock["checkpoints"].items() if sha(f"{root}/checkpoints/{n}") != e["sha256"]]
bad += [p for p, s in lock["files"].items() if sha(f"{root}/{p}") != s]
print("upstream", lock["commit"][:12], "OK" if not bad else f"MISMATCH {bad}")
sys.exit(1 if bad else 0)
PY
chmod -R a-w "$dest/mimicnow" "$dest/checkpoints"
