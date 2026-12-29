"""CPU references of GATES.md sections 4.1 (policy) and 4.2 (WM-STANDIN-v1) for one split, and their entries in the
v2 reference manifest.

    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    python -I code/scripts/refs.py <repo>/code --split gate [--roles fp32,bf16]

Writes eval/cache/<split>/ (git-ignored): inputs, the calibration of WM-STANDIN-v1 (from the dev split, fp32
policy), ref_<role>_policy.pt and ref_<role>_wm_standin.pt; merges the entries into
packaging/evidence/p150/wavefive-r7-9700x/refs/reference_manifest.v2.json. Refuses to run outside the canonical
environment, with uncommitted code or upstream at another commit, unless --smoke (then files go to eval/smoke/,
--limit is allowed, and no manifest is written).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--split", required=True, choices=["dev", "gate"])
ap.add_argument("--roles", default="fp32,bf16")
ap.add_argument("--limit", type=int)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.code)

import torch  # noqa: E402

from tt_mimicnow import evalrun, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import refmanifest  # noqa: E402

repo = Path(args.code).resolve().parent
host = refmanifest.host_env()
if not args.smoke:
    if host["deviations"]:
        sys.exit(f"not the canonical environment: {host['deviations']}")
    if args.limit:
        sys.exit("--limit is for --smoke runs only")
    if subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "code", "docs"], capture_output=True,
                      text=True).stdout.strip():
        sys.exit("code/ or docs/ has uncommitted changes")
commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                        text=True).stdout.strip()
up = upstream.load(check=not args.smoke)
ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
pi = evalrun.upstream_policy(up, ck)
cache = repo / ("eval/smoke" if args.smoke else "eval/cache") / args.split
cache.mkdir(parents=True, exist_ok=True)

t0 = time.time()
sp = evalrun.load_split(args.split, args.limit)
torch.save({"frames": sp.frames, "obs_hist": sp.obs_hist, "goal": sp.goal, "S": sp.S}, cache / "inputs.pt")
print(f"{args.split}: {len(sp.frames)} inputs ({time.time() - t0:.1f} s)", flush=True)

# WM-STANDIN-v1 calibration: all dev inputs, fp32 policy (GATES.md section 2)
cal = sp if args.split == "dev" and not args.limit else evalrun.load_split("dev")
a_cal = evalrun.policy_actions(pi, cal.obs_hist, cal.goal, "fp32")
calib_raw = evalrun.wm_raw_inputs(cal.S, a_cal)
wm = evalrun.standin(up, calib_raw)
torch.save({"calib_raw": calib_raw, "wm_state": wm.state_dict()}, cache / "wm_standin.pt")
print(f"calibration: {calib_raw.shape[0]} dev inputs; stand-in sha256 {refmanifest.file_sha256(cache / 'wm_standin.pt')}")

entries, a_fp32 = [], None
roles = args.roles.split(",")
for role in sorted(roles, key=lambda r: r != "fp32"):  # fp32 first: its actions are the world model's inputs
    t = time.time()
    a = evalrun.policy_actions(pi, sp.obs_hist, sp.goal, role)
    p = cache / f"ref_{role}_policy.pt"
    torch.save({"actions": a, "commit": commit, "seconds": time.time() - t}, p)
    entries.append(refmanifest.entry(repo, p, role=role, sample="policy", split=args.split, tensor=a))
    if role == "fp32":
        a_fp32 = a
    print(json.dumps({"role": role, "section": "4.1", "inputs": len(a), "seconds": round(time.time() - t, 2)}))
if a_fp32 is None:
    a_fp32 = evalrun.policy_actions(pi, sp.obs_hist, sp.goal, "fp32")
raw = evalrun.wm_raw_inputs(sp.S, a_fp32)
for role in roles:
    t = time.time()
    y = evalrun.wm_outputs(wm, raw, role)
    p = cache / f"ref_{role}_wm_standin.pt"
    torch.save({"y": y, "raw": raw, "commit": commit, "seconds": time.time() - t}, p)
    entries.append(refmanifest.entry(repo, p, role=role, sample="wm_standin", split=args.split, tensor=y))
    print(json.dumps({"role": role, "section": "4.2", "inputs": len(y), "seconds": round(time.time() - t, 2)}))

if not args.smoke:
    # GATES.md amendment 1: every run of a section reads these files; record what they are
    side = repo / f"packaging/evidence/p150/wavefive-r7-9700x/refs/inputs_{args.split}.json"
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(evalrun.input_record(sp, cache, commit, host), indent=1) + "\n")
    man = repo / "packaging/evidence/p150/wavefive-r7-9700x/refs/reference_manifest.v2.json"
    old = json.loads(man.read_text())["entries"] if man.exists() else []
    new = {(e["role"], e["sample"], e["split"]) for e in entries}
    keep = [e for e in old if (e["role"], e["sample"], e["split"]) not in new]
    doc = refmanifest.build("mimicnow-p150", commit, keep + entries, host)
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(doc, indent=1))
    print("manifest", man.relative_to(repo), "problems:", refmanifest.verify(doc, repo))
