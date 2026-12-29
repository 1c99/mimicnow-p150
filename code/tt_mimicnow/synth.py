"""SYN-v1: synthetic G1 reference motions this port may use without BONES-SEED (docs/GATES.md section 2).

BONES-SEED, the library the released policies were trained on, is gated and was not downloaded. SYN-v1 is made here
from the G1 model alone: eight families of simple whole-body motions at 50 Hz, eight clips each per split, drawn
from ``numpy.random.default_rng([SPLIT_SEED[split], family, clip])``. Feet stay on the ground: each frame's pelvis
height puts the lowest foot contact sphere on z = 0 and the pelvis moves so that the feet's centroid stays where
it was at the first frame (the ``turn`` family excepted: there the whole robot turns about the pelvis, a motion the
robot can only follow by stepping). Velocities are central differences (one-sided at the ends), angular velocity
from consecutive rotations, as upstream tools/prepare_bones_seed.py:94-122 converts BONES-SEED.

The families are not human motion and are not a benchmark of tracking quality. They are inputs on which the device
and the CPU references are compared, and a mix of easy and hard clips for the screening rows.
"""

from __future__ import annotations

import numpy as np
import torch

from .arch import CONTROL_DT, STATE_WIDTH
from .g1 import FOOT_SPHERE_RADIUS, G1_JOINT_NAMES, default_joint_pos_list
from .rotations import so3_log

VERSION = "SYN-v1"
FAMILIES = ("stand", "arms", "waist", "squat", "squat_arms", "sway", "turn", "reach")
CLIPS_PER_FAMILY = 8
FRAMES = 400  # 8 s at 50 Hz
SPLIT_SEED = {"dev": 1, "gate": 2}
RAMP_S = 1.0

J = {n.replace("_joint", ""): i for i, n in enumerate(G1_JOINT_NAMES)}
ARM = [J[f"{s}_{k}"] for s in ("left", "right") for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
ARM_ALL = list(range(15, 29))
WAIST = [J["waist_yaw"], J["waist_roll"], J["waist_pitch"]]


def _ramp(t):
    """Smooth 0 -> 1 over RAMP_S seconds (raised cosine), then 1."""
    return 0.5 * (1 - np.cos(np.pi * np.minimum(t / RAMP_S, 1.0)))


def _gradient(x, dt):  # tools/prepare_bones_seed.py:94-100
    g = np.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def _rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    R = np.zeros(psi.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    return R


def joint_track(family: str, rng: np.random.Generator, t: np.ndarray):
    """Joint angles (T, 29) and root yaw (T,) of one clip, float64."""
    q0 = np.array(default_joint_pos_list(), dtype=np.float64)
    q = np.repeat(q0[None], len(t), 0)
    yaw = np.zeros(len(t))
    e = _ramp(t)

    def arms():
        f = rng.uniform(0.2, 0.8)
        for j in ARM:
            q[:, j] += e * rng.uniform(0.1, 0.6) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))

    def squat():
        D, f = rng.uniform(0.2, 0.9), rng.uniform(0.15, 0.35)
        dk = D * (1 - np.cos(2 * np.pi * f * t)) / 2
        for s in ("left", "right"):
            q[:, J[f"{s}_knee"]] += dk
            q[:, J[f"{s}_hip_pitch"]] -= dk / 2
            q[:, J[f"{s}_ankle_pitch"]] -= dk / 2

    if family == "stand":
        q[:, ARM_ALL] += rng.uniform(-0.3, 0.3, size=len(ARM_ALL))
        q[:, WAIST] += rng.uniform(-0.1, 0.1, size=3)
    elif family == "arms":
        arms()
    elif family == "waist":
        f = rng.uniform(0.1, 0.4)
        amp = (rng.uniform(0.1, 0.5), rng.uniform(0.0, 0.15), rng.uniform(0.0, 0.15))
        for j, A in zip(WAIST, amp):
            q[:, j] += e * A * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    elif family == "squat":
        squat()
    elif family == "squat_arms":
        squat()
        arms()
    elif family == "sway":
        A, f = rng.uniform(0.03, 0.12), rng.uniform(0.2, 0.5)
        d = e * A * np.sin(2 * np.pi * f * t)
        for s in ("left", "right"):
            q[:, J[f"{s}_hip_roll"]] += d
            q[:, J[f"{s}_ankle_roll"]] -= d
    elif family == "turn":
        omega = rng.uniform(0.2, 0.8) * rng.choice([-1.0, 1.0])
        yaw = omega * np.concatenate(([0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(t))))
    elif family == "reach":
        f = rng.uniform(0.1, 0.3)
        s2 = e * np.sin(np.pi * f * t) ** 2
        q[:, J["waist_pitch"]] += rng.uniform(0.1, 0.45) * s2
        for s in ("left", "right"):
            q[:, J[f"{s}_shoulder_pitch"]] -= rng.uniform(0.3, 1.2) * s2
    else:
        raise ValueError(family)
    return q, yaw


def make_clip(kin, family: str, split: str, clip: int, frames: int = FRAMES) -> np.ndarray:
    """One clip as (frames, 76) float32 rows in the upstream store layout."""
    rng = np.random.default_rng([SPLIT_SEED[split], FAMILIES.index(family), clip])
    t = np.arange(frames) * CONTROL_DT
    q, yaw = joint_track(family, rng, t)
    q = np.clip(q, kin.q_lo.double().numpy(), kin.q_hi.double().numpy())
    R = _rz(yaw)
    with torch.no_grad():
        pts = kin_foot_points(kin, np.zeros((frames, 3)), R, q)  # (T, 8, 3) with the pelvis at the origin
    p = np.zeros((frames, 3))
    p[:, 2] = FOOT_SPHERE_RADIUS - pts[..., 2].min(-1)
    if family != "turn":
        c = pts[..., :2].mean(-2)
        p[:, :2] = c[0] - c
    v, qd = _gradient(p, CONTROL_DT), _gradient(q, CONTROL_DT)
    Rt = torch.from_numpy(R)
    w = np.zeros((frames, 3))
    w[1:-1] = (so3_log(Rt[2:] @ Rt[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)).numpy()
    w[0] = (so3_log(Rt[1] @ Rt[0].T) / CONTROL_DT).numpy()
    w[-1] = (so3_log(Rt[-1] @ Rt[-2].T) / CONTROL_DT).numpy()
    out = np.concatenate((p, R.reshape(frames, 9), v, w, q, qd), -1).astype(np.float32)
    assert out.shape == (frames, STATE_WIDTH)
    return out


def kin_foot_points(kin, p, R, q) -> np.ndarray:
    """Foot contact points in float64 (FK on float64 copies of the kinematic constants)."""
    pts = kin.astype(torch.float64).foot_points(torch.from_numpy(p), torch.from_numpy(R), torch.from_numpy(q))
    return pts.numpy()


def library(kin, split: str, families=FAMILIES, clips: int = CLIPS_PER_FAMILY, frames: int = FRAMES):
    """All clips of a split: (states (N*frames, 76) float32, lengths, names), families in FAMILIES order."""
    states, lengths, names = [], [], []
    for fam in families:
        for k in range(clips):
            states.append(make_clip(kin, fam, split, k, frames))
            lengths.append(frames)
            names.append(f"syn1_{split}_{fam}_{k:02d}")
    return np.concatenate(states, 0), lengths, names


def gate_frames(motion, hist: int = 10, stride: int = 8) -> torch.Tensor:
    """Input frames of the per-call rows: from each clip's frame ``hist - 1`` every ``stride`` frames, up to the
    clip's second-to-last frame (docs/GATES.md section 2)."""
    out = []
    for s, e in zip(motion.clip_start.tolist(), motion.clip_end.tolist()):
        out.extend(range(s + hist - 1, e, stride))
    return torch.tensor(out, dtype=torch.int64)


def reference_inputs(motion, mdp, kin, prior, frames: torch.Tensor, hist: int = 10, goal_frames: int = 10):
    """Policy inputs at ``frames`` with the robot on the reference (docs/GATES.md section 2).

    History entry for frame r: S = reference state at r (joints clamped to their limits), previous action = the
    reference prior's action at r, the evaluator's context. Goal: the reference's next ``goal_frames`` frames.
    Returns (obs_hist (B, hist, 99), goal (B, 730), S at the frames)."""
    from .mdp import evaluator_xi
    offs = torch.arange(-(hist - 1), 1)
    fr = (frames.unsqueeze(1) + offs).reshape(-1)
    p, R, v, w, q, qd = motion.ref_state(fr)
    q = torch.clamp(q, kin.q_lo, kin.q_hi)
    a_prev = (motion.q[fr] - prior.default_q + prior.rho * prior.kd_over_kp * motion.qd[fr]) / prior.alpha
    o = mdp.obs((p, R, v, w, q, qd), a_prev, evaluator_xi(len(fr)), fr)
    obs_hist = o.reshape(len(frames), hist, -1)
    S = motion.ref_state(frames)
    S = (S[0], S[1], S[2], S[3], torch.clamp(S[4], kin.q_lo, kin.q_hi), S[5])
    return obs_hist, motion.goal(frames, goal_frames), S
