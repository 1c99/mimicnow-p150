"""M1 (development, dev split only): every layer of the device policy and world-model graphs against the same padded
graph in fp32 on the host (stages.py), per profile; wide batch (all dev inputs) and batch 1 (traced, first inputs).

    flock ~/.p150.lock timeout 1800 nice -n 5 python3 -I code/scripts/m1_layers.py <repo>/code [--b1 64]

Writes packaging/evidence/p150/wavefive-r7-9700x/m1/m1_layers.json. Not a gate: the gate is docs/GATES.md.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--profiles", default="accurate,fast")
ap.add_argument("--b1", type=int, default=64)
args = ap.parse_args()
sys.path.insert(0, args.code)

import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_mimicnow import evalrun, stages, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import device as tdev  # noqa: E402
from tt_mimicnow._vendor.tt_med_common.metrics import stage_metrics  # noqa: E402
from tt_mimicnow.model import WorldModel  # noqa: E402
from tt_mimicnow.tt.nets import TRACE_REGION, DevicePolicy, DeviceWorldModelNet  # noqa: E402

repo = Path(args.code).resolve().parent
commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                        text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "code"], capture_output=True,
                            text=True).stdout.strip())
data = evalrun.load_inputs(repo, "dev")
inp = data["inputs"]
obs, goal = inp["obs_hist"], inp["goal"]
raw = torch.load(evalrun.cache_dir(repo, "dev") / "ref_fp32_wm_standin.pt", weights_only=True)["raw"]
ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
pi = weights.policy_from_checkpoint(ck)
wm = evalrun.host_world_model(WorldModel, data["wm_state"])
torch.set_num_threads(8)

with torch.no_grad():
    lay_p, lay_w = stages.policy_layers(pi), stages.wm_layers(wm.net)
    gr, orow, g2 = stages.policy_host_rows(pi, obs, goal)
    host_p = {}
    res_h = stages.policy_graph_host(lay_p, gr, orow, host_p)
    a_host = stages.policy_finish(pi, res_h, g2)
    x = wm.in_norm(raw)
    xp = stages.pad_rows(x, x.shape[0] + (-x.shape[0]) % 32, 160)
    host_w = {}
    stages.wm_graph_host(lay_w, xp, host_w)
    a_ref = pi(obs, goal)

out = {"split": "dev", "commit": commit, "code_dirty": dirty, "hash_ok": data["hash_ok"], "inputs": int(obs.shape[0]),
       "host_padded_vs_host_model_actions_max_abs": float((a_host - a_ref).abs().max()), "profiles": {}}


def rows(st, n):  # compare only the real rows
    return {k: v[:n] for k, v in st.items()}


with tdev.open_p150(trace_region_size=TRACE_REGION) as device:
    for prof in args.profiles.split(","):
        rec = {}
        dp, dw = DevicePolicy(device, pi, prof), DeviceWorldModelNet(device, wm.net, prof)
        with torch.no_grad():
            st = {}
            t = time.time()
            a_dev = dp(obs, goal, stages=st)
            rec["policy_wide_with_stage_reads_s"] = round(time.time() - t, 2)
            n2 = 2 * obs.shape[0]
            rec["policy_wide"] = {k: stage_metrics(host_p[k][:n2], v[:n2]) for k, v in st.items()}
            rec["policy_wide"]["actions"] = stage_metrics(a_ref, a_dev)
            st = {}
            y = dw(x, stages=st)
            rec["wm_wide"] = {k: stage_metrics(host_w[k][:x.shape[0]], v[:x.shape[0]]) for k, v in st.items()}
            rec["wm_wide"]["y"] = stage_metrics(host_w["lin3"][:x.shape[0], :70], y)
            dp.capture(1)
            k = args.b1
            a_b1 = torch.cat([dp.traced(obs[i:i + 1], goal[i:i + 1]) for i in range(k)], 0)
            dp.release()
            rec["policy_b1_traced_first"] = {"inputs": k, "actions": stage_metrics(a_ref[:k], a_b1),
                                             "b1_vs_wide_max_abs": float((a_b1 - a_dev[:k]).abs().max())}
        out["profiles"][prof] = rec
        print(prof, json.dumps({"actions_wide": rec["policy_wide"]["actions"], "wm_y": rec["wm_wide"]["y"],
                                "b1": rec["policy_b1_traced_first"]}), flush=True)
        for t_ in [*dp.enc, *dp.dec, *dw.lin, *dw.ln]:
            for z in t_:
                ttnn.deallocate(z)

ev = repo / evalrun.EVIDENCE / "m1"
ev.mkdir(parents=True, exist_ok=True)
(ev / "m1_layers.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote", (ev / "m1_layers.json").relative_to(repo))
