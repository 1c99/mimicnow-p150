"""The v2 verdicts of docs/GATES.md for one split: sections 4.1 (policy, b1 and wide) and 4.2 (WM-STANDIN-v1) scored,
4.3 to 4.5 recorded NO-DATA (no trained world-model weights).

    python3 -I code/scripts/m3_gate.py <repo>/code --split gate [--profiles accurate,fast]

Reads eval/cache/<split>/{ref_fp32,ref_bf16}_{policy,wm_standin}.pt, the device outputs named by the summary of the
device run (the gate run's; for dev the run of commit --run, default HEAD), the reference manifest and
refs/inputs_<split>.json; writes
packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate_gate.json for the gate split and
.../m1/dev_runs/m3_rehearsal_dev_<commit>.json for dev (a development check, not the gate), or the file given with
--out (a re-check). It never overwrites a file: the first result stays (GATES.md), a re-check goes to a new file.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--split", required=True, choices=["dev", "gate"])
ap.add_argument("--profiles", default="accurate,fast")
ap.add_argument("--run", help="dev split: the commit of the device run to score (default: HEAD)")
ap.add_argument("--out", help="write the result here instead of the evidence file")
args = ap.parse_args()
sys.path.insert(0, args.code)

import torch  # noqa: E402

from tt_mimicnow import evalrun, gate, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import gates_v2, refmanifest  # noqa: E402

repo = Path(args.code).resolve().parent
cache = evalrun.cache_dir(repo, args.split)
ev = repo / evalrun.EVIDENCE
man = json.loads((ev / "refs/reference_manifest.v2.json").read_text())
rec = json.loads((ev / f"refs/inputs_{args.split}.json").read_text())
load = lambda name: torch.load(cache / name, weights_only=True)  # noqa: E731
head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip()
out = Path(args.out) if args.out else ev / ("m3/m3_gate_gate.json" if args.split == "gate"
                                            else f"m1/dev_runs/m3_rehearsal_dev_{head}.json")
if out.exists():  # any path, also the record's own under another name: results are never overwritten
    shown = out.resolve().relative_to(repo) if out.resolve().is_relative_to(repo) else out  # no home path in logs
    sys.exit(f"{shown} exists: results are never overwritten (GATES.md: the first result stays); give a new --out")


def run_summary(commit: str):
    """The summary JSON of the device run at ``commit`` (device_run.py), or None."""
    if args.split == "gate":
        f = ev / "m3/device_run_gate.json"
    else:
        f = ev / f"m1/dev_runs/device_run_dev_{commit}.json"
        f = f if f.exists() else ev / "m1/device_run_dev.json"  # the first dev run, 4c4f630
    return json.loads(f.read_text()) if f.exists() else None


run = run_summary(args.run or head)
if run is None or (args.split == "dev" and run["commit"] != (args.run or head)):
    sys.exit(f"no finished {args.split} device run on record" + ("" if args.split == "gate" else
             f" at commit {args.run or head}: give --run <commit of a run in m1/dev_runs/>"))


ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
alpha = ck["pi"]["prior.alpha"].float()
r32p, r16p = load("ref_fp32_policy.pt")["actions"], load("ref_bf16_policy.pt")["actions"]
r32y, r16y = load("ref_fp32_wm_standin.pt")["y"], load("ref_bf16_wm_standin.pt")["y"]
ref = {(role, s): refmanifest.ref_for(man, repo, role=role, sample=s, split=args.split)
       for role in ("fp32", "bf16") for s in ("policy", "wm_standin")}
inputs_ok = (refmanifest.file_sha256(cache / "inputs.pt") == rec["inputs_pt_sha256"]
             and refmanifest.file_sha256(cache / "wm_standin.pt") == rec["wm_standin_pt_sha256"])
if not inputs_ok:  # GATES.md amendment 1: a run on other files is INCONCLUSIVE
    ref = {k: gates_v2.Ref("checksum_mismatch", v.tensor_sha256) for k, v in ref.items()}
e_pol = gate.policy_metrics(r32p, r16p, alpha)
e_wm = gate.y_metrics(r32y, r16y, "wm1_standin", pooled_pcc=True)
nodata = gates_v2.Ref("not_computable", reason="no trained world-model weights")

res = {"split": args.split, "gate": "docs/GATES.md", "inputs_match_record": inputs_ok,
       "references": {f"{r}/{s}": {"status": v.status, "tensor_sha256": v.tensor_sha256} for (r, s), v in ref.items()},
       "e_ref": {"policy": e_pol, "wm_standin": e_wm}, "profiles": {}}
for prof in args.profiles.split(","):
    p = repo / run["profiles"][prof]["file"] if prof in run["profiles"] else None
    if p is None or not p.exists():
        res["profiles"][prof] = {"verdict": "missing"}
        continue
    dv = torch.load(p, weights_only=True)
    if not evalrun.output_of_run(run, prof, dv["meta"], refmanifest.file_sha256(p)):
        sys.exit(f"{run['profiles'][prof]['file']} is not the output of the run at {run['commit']}: nothing scored")
    # amendment 1: the output must be bound to the recorded input files, else its rows are INCONCLUSIVE
    prov = evalrun.device_provenance(dv["meta"], refmanifest.file_sha256(p), run_summary(dv["meta"].get("commit", "")),
                                     prof, rec)
    refs_p = ref if prov["ok"] else {k: gates_v2.Ref("checksum_mismatch", v.tensor_sha256) for k, v in ref.items()}
    sec = {}
    for mode in ("b1", "wide"):
        d = gate.policy_metrics(r32p, dv[f"policy_{mode}"], alpha)
        sec[f"4.1/{mode}"] = {"device": d, **gate.evaluate(gate.POLICY_ROWS, d, e_pol, refs_p[("fp32", "policy")],
                                                             refs_p[("bf16", "policy")], f"{prof}/4.1/{mode}")}
    d = gate.y_metrics(r32y, dv["wm_y"], "wm1_standin", pooled_pcc=True)
    sec["4.2"] = {"device": d, "note": "stand-in weights (WM-STANDIN-v1), not a trained world model",
                  **gate.evaluate(gate.WM_STANDIN_ROWS, d, e_wm, refs_p[("fp32", "wm_standin")],
                                  refs_p[("bf16", "wm_standin")], f"{prof}/4.2")}
    for name, rows in (("4.3", gate.WM_TRAINED_ROWS), ("4.4", gate.ROLLOUT_ROWS), ("4.5", gate.SCREEN_ROWS)):
        sec[name] = gate.evaluate(rows, {}, {}, nodata, nodata, f"{prof}/{name}")
    verdicts = [r["verdict"] for s in sec.values() for r in s["rows"]]
    verdict = next((v for v in ("FAIL", "INCONCLUSIVE", "PASS") if v in verdicts), "NO-DATA")
    counts = {v: verdicts.count(v) for v in sorted(set(verdicts))}
    res["profiles"][prof] = {"verdict": verdict, "row_counts": counts, "device_meta": dv["meta"],
                             "device_inputs_provenance": prov, "sections": sec}
    print(prof, verdict, counts, flush=True)

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "x") as f:  # exclusive create: a scorer started at the same time cannot overwrite this one
    f.write(json.dumps(res, indent=1) + "\n")
print("wrote", out.relative_to(repo) if out.is_relative_to(repo) else out)
