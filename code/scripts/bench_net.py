"""Speed row S2, network-only part (docs/GATES.md section 6: "the network-only time of both on its own"), CPU fp32
and device alternated per round. Complements bench.py, whose S2 columns time the whole policy call (with its host
normalizers, mirror rows, transfers and prior) and the world-model network call.

    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    flock ~/.p150.lock timeout 5400 nice -n 5 python3 -I code/scripts/bench_net.py <repo>/code [--rounds 3]

Inputs per width W: the first step of the S2 fixed schedule (screenstep.py) on the gate split, normalized on the host.
CPU: the policy's MLPs on the normalized mirror rows (tanh(enc(goal rows)), dec([z, observation rows])) and the
world-model network on its normalized inputs, fp32. Device: the same graphs with their inputs already on the card
(tilize included), in the call sizes the eager path uses (policy 32,768 rows, world model 16,384 rows per call), timed
to a device synchronize. Writes packaging/evidence/p150/wavefive-r7-9700x/m2/bench_net.json.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--widths", default="1024,8192,32768")
ap.add_argument("--profiles", default="accurate,fast")
ap.add_argument("--calls", type=int, default=10)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--out", default="m2/bench_net.json")
args = ap.parse_args()
sys.path.insert(0, args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_mimicnow import evalrun, screenstep, stages, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import device as tdev  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import refmanifest  # noqa: E402
from tt_mimicnow.model import WorldModel  # noqa: E402
from tt_mimicnow.tt.nets import POLICY_MAX_BATCH, TRACE_REGION, WM_MAX_ROWS, DevicePolicy, DeviceWorldModelNet  # noqa: E402

repo = Path(args.code).resolve().parent
git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
host = refmanifest.host_env()
torch.set_num_threads(8)


def cpu_times():
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return v[3] + v[4], sum(v[:8])


def timed(fn):
    for _ in range(args.warmup):
        fn()
    ms = []
    for _ in range(args.calls):
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1e3)
    return {"n": len(ms), "median_ms": round(float(np.median(ms)), 3), "min_ms": round(float(min(ms)), 3)}


data = evalrun.load_inputs(repo, "gate")
ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
pi = weights.policy_from_checkpoint(ck)
wm = evalrun.host_world_model(WorldModel, data["wm_state"])
sp = evalrun.load_split("gate")
if refmanifest.tensor_sha256(sp.motion.states) != data["record"]["states_tensor_sha256"]:
    sys.exit("motion states differ from refs/inputs_gate.json")
profiles = [p for p in args.profiles.split(",") if p]
widths = [int(w) for w in args.widths.split(",")]

inputs = {}
with torch.no_grad():
    for w in widths:
        clip, f0 = screenstep.s2_slots(sp.motion, w)
        st = screenstep.start_state(sp.motion, sp.mdp, clip, f0)
        g = sp.motion.goal(st.f, 10)
        gr, orow, _ = stages.policy_host_rows(pi, st.hist, g)
        n2 = 2 * w
        x = wm.normed_inputs(tuple(st.S), pi(st.hist, g), st.xn)
        inputs[w] = {"gr": gr.clone(), "orow": orow.clone(), "gn": gr[:n2, :730].contiguous(),
                     "on": orow[:n2, :990].contiguous(), "x": x}

res = {"commit": git("rev-parse", "--short=7", "HEAD"), "code_dirty": bool(git("status", "--porcelain", "--", "code")),
       "host": {k: host[k] for k in ("cpu", "torch", "aten_cpu_capability", "torch_threads", "deviations")},
       "dispatch": tdev.resolve_dispatch(), "policy_rows_per_device_call": 2 * POLICY_MAX_BATCH,
       "wm_rows_per_device_call": WM_MAX_ROWS, "args": {k: v for k, v in vars(args).items() if k != "code"},
       "rounds": []}

with tdev.open_p150(trace_region_size=TRACE_REGION) as device, torch.no_grad():
    dps = {p: DevicePolicy(device, pi, p) for p in profiles}
    dws = {p: DeviceWorldModelNet(device, wm.net, p) for p in profiles}
    dev_in = {}
    for p in profiles:
        for w in widths:
            I, rp, rw = inputs[w], 2 * POLICY_MAX_BATCH, WM_MAX_ROWS
            gin = [ttnn.to_device(dps[p].host(I["gr"][i:i + rp]), device) for i in range(0, I["gr"].shape[0], rp)]
            oin = [ttnn.to_device(dps[p].host(I["orow"][i:i + rp]), device) for i in range(0, I["orow"].shape[0], rp)]
            xp = stages.pad_rows(I["x"], I["x"].shape[0], 160)
            xin = [ttnn.to_device(dws[p].host(xp[i:i + rw]), device) for i in range(0, xp.shape[0], rw)]
            dev_in[(p, w)] = (gin, oin, xin)

    def dev_policy(p, w):
        outs = [dps[p].graph(a, b) for a, b in zip(*dev_in[(p, w)][:2])]
        ttnn.synchronize_device(device)
        for o in outs:
            ttnn.deallocate(o)

    def dev_wm(p, w):
        outs = [dws[p].graph(a) for a in dev_in[(p, w)][2]]
        ttnn.synchronize_device(device)
        for o in outs:
            ttnn.deallocate(o)

    for r in range(args.rounds):
        rd = {"round": r}
        for w in widths:
            I, rec = inputs[w], {}
            for mode in ["cpu", *profiles]:
                t0 = cpu_times()
                if mode == "cpu":
                    rec["cpu"] = {"policy_net": timed(lambda: pi.dec(torch.cat((torch.tanh(pi.enc(I["gn"])), I["on"]), -1))),
                                  "wm_net": timed(lambda: wm.net(I["x"]))}
                else:
                    rec[mode] = {"policy_net": timed(lambda: dev_policy(mode, w)), "wm_net": timed(lambda: dev_wm(mode, w))}
                t1 = cpu_times()
                rec[mode]["idle_share"] = round((t1[0] - t0[0]) / max(1, t1[1] - t0[1]), 3)
                print(json.dumps({"round": r, "W": w, "mode": mode, **{k: (v["median_ms"] if isinstance(v, dict) else v)
                                                                      for k, v in rec[mode].items()}}), flush=True)
            rd[str(w)] = rec
        res["rounds"].append(rd)
        p = repo / evalrun.EVIDENCE / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1) + "\n")
print("wrote", (repo / evalrun.EVIDENCE / args.out).relative_to(repo))
