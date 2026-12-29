"""Speed rows S1 and S2 of docs/GATES.md section 6 (reported, not gated), CPU fp32 and device alternated per round.

    ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    flock ~/.p150.lock timeout 7200 nice -n 5 python3 -I code/scripts/bench.py <repo>/code [--rounds 3]

S1, policy at batch 1: per-call time over the 3,136 gate inputs, from the observation history and goal in host
memory to the 29 actions in host memory. CPU: this port's fp32 host policy (bit-identical to upstream's) at 8 and 1
threads. Device: the traced call (host normalizers, mirror rows, upload, trace replay, readback, prior, average),
per profile; plus the device-only replay time of the trace (no upload, no readback).
S2, screening step: whole steps at widths 1024, 8192, 32768 on the fixed schedule (screenstep.py), WM-STANDIN-v1,
5 warm-up steps then 50 timed; per step also the time spent in the policy call and in the world-model network call
(each with its own host-side parts); the rest is host math. CPU: fp32 host networks; device: eager wide calls.
Each round runs every mode once, in a fixed order; the host's idle share of its threads is read from /proc/stat
around every timed block. Writes packaging/evidence/p150/wavefive-r7-9700x/m2/bench.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("code")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--widths", default="1024,8192,32768")
ap.add_argument("--profiles", default="accurate,fast")
ap.add_argument("--s1-inputs", type=int)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--cpu-threads", type=int, default=8, help="threads of the CPU fp32 path (S1 cpuN and S2)")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--skip", default="", help="comma list of s1,s2 to skip (development)")
ap.add_argument("--out", default="m2/bench.json")
ap.add_argument("--split", default="gate", choices=["dev", "gate"], help="dev: development timing only")
args = ap.parse_args()
sys.path.insert(0, args.code)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_mimicnow import evalrun, screenstep, upstream, weights  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import bench as tbench  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import device as tdev  # noqa: E402
from tt_mimicnow._vendor.tt_med_common import refmanifest  # noqa: E402
from tt_mimicnow._vendor.tt_med_common.metrics import nrmse  # noqa: E402
from tt_mimicnow.model import WorldModel  # noqa: E402
from tt_mimicnow.tt.nets import TRACE_REGION, DevicePolicy, DeviceWorldModelNet  # noqa: E402

repo = Path(args.code).resolve().parent
git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
host = refmanifest.host_env()


def cpu_times():
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return v[3] + v[4], sum(v[:8])  # idle + iowait, total


def idle_share(t0, t1):
    return round((t1[0] - t0[0]) / max(1, t1[1] - t0[1]), 3)


def summ(ms):
    a = np.asarray(ms, dtype=float)
    return {"n": len(a), "median_ms": round(float(np.median(a)), 4), "p99_ms": round(float(np.percentile(a, 99)), 4),
            "min_ms": round(float(a.min()), 4), "mean_ms": round(float(a.mean()), 4)}


data = evalrun.load_inputs(repo, args.split)
inp = data["inputs"]
obs, goal = inp["obs_hist"], inp["goal"]
n1 = args.s1_inputs or obs.shape[0]
ck = weights.load_checkpoint(upstream.checkpoint_path(0), verify_seed=0)
pi = weights.policy_from_checkpoint(ck)
wm = evalrun.host_world_model(WorldModel, data["wm_state"])
sp = evalrun.load_split(args.split)  # motion library and MDP of the split (same construction as the inputs)
if refmanifest.tensor_sha256(sp.motion.states) != data["record"]["states_tensor_sha256"]:
    sys.exit(f"motion states differ from refs/inputs_{args.split}.json")
profiles = [p for p in args.profiles.split(",") if p]  # --profiles "" : CPU modes only, no device opened
widths = [int(w) for w in args.widths.split(",")]
res = {"split": args.split, "commit": git("rev-parse", "--short=7", "HEAD"), "code_dirty": bool(git("status", "--porcelain", "--", "code")),
       "host": {k: host[k] for k in ("cpu", "torch", "aten_cpu_capability", "torch_threads", "deviations")},
       "nproc": os.cpu_count(), "dispatch": tdev.resolve_dispatch(), "rounds": [], "args": {k: v for k, v in vars(args).items() if k != "code"}}  # no host path


def s1_cpu(threads):
    torch.set_num_threads(threads)
    ms = []
    with torch.no_grad():
        for i in range(n1):
            t = time.perf_counter()
            pi(obs[i:i + 1], goal[i:i + 1])
            ms.append((time.perf_counter() - t) * 1e3)
    torch.set_num_threads(args.cpu_threads)
    return ms


def s1_dev(dp):
    dp.capture(1)
    ms = []
    try:
        with torch.no_grad():
            for i in range(n1):
                t = time.perf_counter()
                dp.traced(obs[i:i + 1], goal[i:i + 1])
                ms.append((time.perf_counter() - t) * 1e3)
        replay = tbench.trace_replay_ms(ttnn, dp.device, dp._trace, n=500, warmup=20)
    finally:
        dp.release()
    return ms, replay


def s2_run(width, policy_fn, wm_net):
    clip, f0 = screenstep.s2_slots(sp.motion, width)
    st = screenstep.start_state(sp.motion, sp.mdp, clip, f0)
    pf, wf = screenstep.Timed(policy_fn), screenstep.Timed(wm_net if wm_net is not None else wm.net)
    sanity = None
    if wm_net is not None:  # not gated: the device path against the CPU fp32 path on this width's first step inputs
        with torch.no_grad():
            g = sp.motion.goal(st.f, 10)
            a_cpu, a_dev = pi(st.hist, g), policy_fn(st.hist, g)
            x = wm.normed_inputs(tuple(st.S), a_cpu, st.xn)
            y_cpu, y_dev = wm.net(x), wm_net(x)
        sanity = {"policy_nrmse": round(nrmse(a_cpu, a_dev), 6), "policy_max_abs": float((a_cpu - a_dev).abs().max()),
                  "wm_y_nrmse": round(nrmse(y_cpu, y_dev), 6)}
    steps = []
    for k in range(args.warmup + args.steps):
        p0, w0 = pf.s, wf.s
        t = time.perf_counter()
        screenstep.step(st, sp.motion, sp.mdp, pf, wm, wf)
        dt = time.perf_counter() - t
        if k >= args.warmup:
            steps.append((dt * 1e3, (pf.s - p0) * 1e3, (wf.s - w0) * 1e3))
    a = np.asarray(steps)
    return {"sanity": sanity, "step": summ(a[:, 0]), "policy_call": summ(a[:, 1]), "wm_net_call": summ(a[:, 2]),
            "host_rest": summ(a[:, 0] - a[:, 1] - a[:, 2]),
            "slot_steps_per_s_median": round(width / (float(np.median(a[:, 0])) / 1e3), 1),
            "final_state_finite": bool(all(torch.isfinite(x).all() for x in st.S))}


skip = set(filter(None, args.skip.split(",")))
torch.set_num_threads(args.cpu_threads)
import contextlib  # noqa: E402

with (tdev.open_p150(trace_region_size=TRACE_REGION) if profiles else contextlib.nullcontext()) as device:
    dps = {p: DevicePolicy(device, pi, p) for p in profiles}
    dws = {p: DeviceWorldModelNet(device, wm.net, p) for p in profiles}
    with torch.no_grad():
        for p in profiles:  # compile every shape once before any timing
            for w in widths:
                dps[p](obs[:1].expand(w, -1, -1), goal[:1].expand(w, -1))
                dws[p](torch.zeros(w, 133))
    for r in range(args.rounds):
        rd = {"round": r, "s1": {}, "s2": {}}
        if "s1" not in skip:
            for mode in [f"cpu{args.cpu_threads}", "cpu1", *profiles]:
                t0 = cpu_times()
                if mode.startswith("cpu"):
                    rd["s1"][mode] = summ(s1_cpu(int(mode[3:])))
                else:
                    ms, rep = s1_dev(dps[mode])
                    rd["s1"][f"device_{mode}"] = summ(ms) | {"replay_only": tbench.summarize(rep)}
                rd["s1"][f"{mode}_idle_share"] = idle_share(t0, cpu_times())
                print(json.dumps({"round": r, "s1": mode, **{k: v for k, v in rd["s1"].items() if mode in k}}),
                      flush=True)
        if "s2" not in skip:
            for w in widths:
                rd["s2"][w] = {}
                for mode in ["cpu", *profiles]:
                    t0 = cpu_times()
                    if mode == "cpu":
                        out = s2_run(w, pi, None)
                    else:
                        out = s2_run(w, dps[mode], dws[mode])
                    out["idle_share"] = idle_share(t0, cpu_times())
                    rd["s2"][w][mode] = out
                    print(json.dumps({"round": r, "s2": w, "mode": mode, "step_median_ms": out["step"]["median_ms"],
                                      "policy_ms": out["policy_call"]["median_ms"],
                                      "wm_ms": out["wm_net_call"]["median_ms"],
                                      "idle": out["idle_share"]}), flush=True)
        res["rounds"].append(rd)
        p = repo / evalrun.EVIDENCE / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1) + "\n")
print("wrote", (repo / evalrun.EVIDENCE / args.out).relative_to(repo))
