"""Device outputs of GATES.md sections 4.1 (policy, b1 and wide) and 4.2 (WM-STANDIN-v1, one step) for one split.

    flock ~/.p150.lock timeout 3600 nice -n 5 python3 -I code/scripts/device_run.py <repo>/code --split gate \
        [--profiles accurate,fast]

Reads eval/cache/<split>/inputs.pt and wm_standin.pt (checked against refs/inputs_<split>.json) and, for the world
model's inputs, the ``raw`` tensor of ref_fp32_wm_standin.pt (the fp32 policy's actions, GATES.md section 2). Writes
device_<profile>.pt (with the input hashes read) into the run's own directory, eval/cache/<split>/runs/<run>/ (<run>:
``gate`` for the gate split, the commit for dev), and a summary JSON (timings, input and output hashes, output paths,
versions): packaging/evidence/p150/wavefive-r7-9700x/m3/device_run_gate.json for the gate split,
.../m1/dev_runs/device_run_dev_<commit>.json for dev. Refuses uncommitted code/ or docs/, an existing summary and an
existing run directory (the gate runs once; a dev run is not redone at the same commit; an interrupted run keeps what
it wrote). No file is ever overwritten. --smoke writes everything into a new directory under eval/smoke/ and can
--limit the inputs.

Policy ``b1``: one input per call through the captured trace, in input order, as the closed-loop demo calls it.
Policy ``wide``: all inputs in one eager call. World model: all inputs in one eager call.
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
ap.add_argument("--profiles", default="accurate,fast")
ap.add_argument("--limit", type=int)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
sys.path.insert(0, args.code)

import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_mimicnow import evalrun, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import device as tdev  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import refmanifest  # noqa: E402
from tt_mimicnow.tt.nets import TRACE_REGION, DevicePolicy, DeviceWorldModelNet  # noqa: E402

repo = Path(args.code).resolve().parent
git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
if not args.smoke:
    if args.limit:
        sys.exit("--limit is for --smoke runs only")
    if git("status", "--porcelain", "--", "code", "docs"):
        sys.exit("code/ or docs/ has uncommitted changes")
commit = git("rev-parse", "--short=7", "HEAD")
summary_path = None if args.smoke else repo / evalrun.EVIDENCE / (
    "m3/device_run_gate.json" if args.split == "gate" else f"m1/dev_runs/device_run_dev_{commit}.json")
if summary_path and summary_path.exists():
    sys.exit(f"{summary_path.relative_to(repo)} is on record: not redone, its outputs are not overwritten")
tt_metal = subprocess.run(["git", "-C", str(Path(ttnn.__file__).resolve().parents[2]), "rev-parse", "--short=8", "HEAD"],
                          capture_output=True, text=True).stdout.strip()

data = evalrun.load_inputs(repo, args.split)
if not data["hash_ok"] and not args.smoke:
    sys.exit(f"inputs differ from refs/inputs_{args.split}.json: {data['read_sha256']}")
cache = evalrun.cache_dir(repo, args.split)
out_root = repo / "eval/smoke" / args.split if args.smoke else cache
run_id = f"{commit}_{time.time_ns()}" if args.smoke else "gate" if args.split == "gate" else commit
inp = data["inputs"]
obs_hist, goal = inp["obs_hist"], inp["goal"]
raw = torch.load(cache / "ref_fp32_wm_standin.pt", weights_only=True)["raw"]
if args.limit:
    obs_hist, goal, raw = obs_hist[:args.limit], goal[:args.limit], raw[:args.limit]
n = obs_hist.shape[0]

ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
pi = weights.policy_from_checkpoint(ck)
up = upstream.load(check=not args.smoke)
wm_up = evalrun.host_world_model(up.networks.WorldModel, data["wm_state"])
with torch.no_grad():
    x_wm = wm_up.in_norm(raw)  # fp32 host, the reference's own normalizer (evalrun.wm_outputs)

summary = {"split": args.split, "commit": commit, "tt_metal": tt_metal, "inputs": n,
           "dispatch": tdev.resolve_dispatch(), "read_sha256": data["read_sha256"], "hash_ok": data["hash_ok"],
           "profiles": {}}
with tdev.open_p150(trace_region_size=TRACE_REGION) as device:
    try:  # after the device opened (a failed open leaves nothing behind), before the first output
        run_dir = evalrun.reserve_run(out_root, run_id)
    except FileExistsError as e:
        sys.exit(f"{Path(e.filename).relative_to(repo)} exists: an earlier run, finished or not. It is not redone; "
                 "its files stay as evidence")
    for prof in args.profiles.split(","):
        rec, t = {}, time.time()
        dp = DevicePolicy(device, pi, prof)
        wmn = DeviceWorldModelNet(device, wm_up.net, prof)
        rec["upload_s"] = round(time.time() - t, 2)
        with torch.no_grad():
            dp(obs_hist[:2], goal[:2])  # compile
            t = time.time()
            a_wide = dp(obs_hist, goal)
            rec["policy_wide_s"] = round(time.time() - t, 3)
            wmn(x_wm[:32])
            t = time.time()
            y = wmn(x_wm)
            rec["wm_s"] = round(time.time() - t, 3)
            dp.capture(1)
            t = time.time()
            a_b1 = torch.cat([dp.traced(obs_hist[i:i + 1], goal[i:i + 1]) for i in range(n)], 0)
            rec["policy_b1_s"] = round(time.time() - t, 3)
            dp.release()
        out = {"policy_b1": a_b1, "policy_wide": a_wide, "wm_y": y,
               "meta": {"commit": commit, "tt_metal": tt_metal, "profile": prof, "split": args.split,
                        **data["read_sha256"]}}
        p = run_dir / f"device_{prof}.pt"
        with open(p, "xb") as f:
            torch.save(out, f)
        rec["finite"] = bool(torch.isfinite(a_b1).all() and torch.isfinite(a_wide).all() and torch.isfinite(y).all())
        rec["b1_vs_wide_max_abs"] = float((a_b1 - a_wide).abs().max())
        rec["file"] = str(p.relative_to(repo))
        rec["file_sha256"] = refmanifest.file_sha256(p)
        summary["profiles"][prof] = rec
        print(json.dumps({prof: rec}), flush=True)
        for t_ in [*dp.enc, *dp.dec, *wmn.lin, *wmn.ln]:
            for x in t_:
                ttnn.deallocate(x)
        del dp, wmn

summary_path = summary_path or run_dir / "device_run.json"
summary_path.parent.mkdir(parents=True, exist_ok=True)
with open(summary_path, "x") as f:
    f.write(json.dumps(summary, indent=1) + "\n")
print("wrote", summary_path.relative_to(repo))
