"""Unitree G1 (29 DoF) constants and forward kinematics, without Isaac Lab or MuJoCo.

Constants follow upstream mimicnow/robot.py (Apache-2.0; the robot model itself is Unitree's g1_29dof_rev_1_0, BSD-3).
The kinematic tree is read from the MJCF (refs/upstream/data/g1_description/g1_29dof.xml) with the standard library
XML parser, in MuJoCo's body order (depth-first, document order), and ``G1Kinematics.forward`` is the same
computation as upstream mimicnow/kinematics.py:62-90. tests/test_kinematics.py compares both, MuJoCo included,
when they are installed.
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from .rotations import axis_angle_to_mat, quat_to_mat

G1_JOINT_NAMES = [  # robot.py:40-50 (Unitree SDK order; the policy's joint order)
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip

TRACKED_BODIES = [  # robot.py:53-58
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]  # fmt: skip

ARMATURE_5020, ARMATURE_7520_14, ARMATURE_7520_22, ARMATURE_4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # robot.py:27 (10 Hz, with upstream's value of pi)
DAMPING_RATIO = 2.0

_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS = {  # robot.py:63-80: (effort limit, velocity limit, armature)
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14), "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14), "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020), "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14), "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020), "shoulder_pitch": _M5020, "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020, "elbow": _M5020, "wrist_roll": _M5020, "wrist_pitch": _M4010, "wrist_yaw": _M4010,
}

DEFAULT_JOINT_POS = {  # robot.py:93-102
    ".*_hip_pitch_joint": -0.312, ".*_knee_joint": 0.669, ".*_ankle_pitch_joint": -0.363, ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2, "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2, "right_shoulder_pitch_joint": 0.2,
}
INIT_PELVIS_HEIGHT = 0.76  # robot.py:139 (the articulation's initial root height)
FOOT_SPHERE_RADIUS = 0.005  # g1_29dof.xml: four contact spheres per ankle_roll_link


def kp(arm: float) -> float:
    return arm * NATURAL_FREQ**2


def kd(arm: float) -> float:
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


def motor_of(joint_name: str) -> tuple[float, float, float]:
    return JOINT_MOTORS[joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")]


def action_scale(joint_name: str) -> float:  # robot.py:88-90
    effort, _, arm = motor_of(joint_name)
    return 0.25 * effort / kp(arm)


def default_joint_pos_list() -> list[float]:  # robot.py:105-113
    out = []
    for name in G1_JOINT_NAMES:
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pat, name):
                val = v
        out.append(val)
    return out


def _vec(s: str | None, default) -> np.ndarray:
    return np.array([float(x) for x in s.split()] if s else default, dtype=np.float64)


def parse_mjcf(path: str | Path) -> dict:
    """Moving bodies of the MJCF in MuJoCo body order: name, parent (local index or -1), joint, axis, offsets, range."""
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("expected <compiler angle=\"radian\">")
    out = {"bodies": [], "parent": [], "joint": [], "axis": [], "pos": [], "quat": [], "range": {},
           "contact_points": {}}

    def walk(el, jointed_parent: int, parent_is_jointed: bool):
        for body in el.findall("body"):
            name = body.get("name")
            joints = body.findall("joint") + body.findall("freejoint")
            for g in body.findall("geom"):  # contact spheres of the feet (no type: MuJoCo's default sphere)
                if g.get("type") is None and g.get("size") is not None and g.get("pos") is not None:
                    out["contact_points"].setdefault(name, []).append(_vec(g.get("pos"), None))
            if not joints:
                walk(body, jointed_parent, False)  # fixed links carry no tracked body (kinematics.py:28-29)
                continue
            if len(joints) != 1:
                raise ValueError(f"{name}: expected one joint")
            j = joints[0]
            idx = len(out["bodies"])
            q = _vec(body.get("quat"), [1.0, 0.0, 0.0, 0.0])
            out["bodies"].append(name)
            out["pos"].append(_vec(body.get("pos"), [0.0, 0.0, 0.0]))
            out["quat"].append(q / np.linalg.norm(q))  # MuJoCo normalizes quaternions when compiling
            if j.tag == "freejoint":
                out["parent"].append(-1)
                out["joint"].append(None)
                out["axis"].append(np.array([0.0, 0.0, 1.0]))
            else:
                if not parent_is_jointed:
                    raise RuntimeError(f"fixed parent for {name}")  # as kinematics.py:38-39
                a = _vec(j.get("axis"), [0.0, 0.0, 1.0])  # MuJoCo's default joint axis
                out["parent"].append(jointed_parent)
                out["joint"].append(j.get("name"))
                out["axis"].append(a / np.linalg.norm(a))
                out["range"][j.get("name")] = _vec(j.get("range"), None)
            walk(body, idx, True)

    walk(root.find("worldbody"), -1, False)
    return out


class G1Kinematics:
    """Tracked-body FK of the G1, the same arithmetic as upstream G1Kinematics (kinematics.py:18-90)."""

    def __init__(self, mjcf_path: str | Path, device: str = "cpu", tracked: list[str] = TRACKED_BODIES):
        t = parse_mjcf(mjcf_path)
        jidx = {n: i for i, n in enumerate(G1_JOINT_NAMES)}
        self.device = device
        self.body_names = t["bodies"]
        self.parent = t["parent"]
        self.joint_idx = [-1 if j is None else jidx[j] for j in t["joint"]]
        self.axes = torch.tensor(np.array(t["axis"]), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(t["pos"]), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(t["quat"]), dtype=torch.float32, device=device))
        self.tracked_idx = [self.body_names.index(n) for n in tracked]
        self.num_bodies = len(self.body_names)
        lo, hi = np.zeros(29), np.zeros(29)
        for n, (a, b) in t["range"].items():
            lo[jidx[n]], hi[jidx[n]] = a, b
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)
        self.contact_points = {k: torch.tensor(np.array(v), dtype=torch.float32) for k, v in t["contact_points"].items()}

    def astype(self, dtype) -> "G1Kinematics":
        """A copy with the kinematic constants in ``dtype`` (float64 for the synthetic-motion generator)."""
        k = copy.copy(self)
        for name in ("axes", "off_p", "off_R", "q_lo", "q_hi"):
            setattr(k, name, getattr(self, name).to(dtype))
        k.contact_points = {n: v.to(dtype) for n, v in self.contact_points.items()}
        return k

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):  # kinematics.py:62-90
        n = self.num_bodies
        P, Rs, V, W = [None] * n, [None] * n, [None] * n, [None] * n
        for i in range(n):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + (Rp @ self.off_p[i].unsqueeze(-1)).squeeze(-1)
            R_off = Rp @ self.off_R[i]
            Ri = R_off @ axis_angle_to_mat(self.axes[i], q[..., j])
            axis_w = (R_off @ self.axes[i].unsqueeze(-1)).squeeze(-1)
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(n) if all_bodies else self.tracked_idx
        return (torch.stack([P[i] for i in idx], -2), torch.stack([Rs[i] for i in idx], -3),
                torch.stack([V[i] for i in idx], -2), torch.stack([W[i] for i in idx], -2))

    def foot_points(self, p, R, q) -> torch.Tensor:
        """World positions (..., 8, 3) of the eight foot contact-sphere centres (four per ankle_roll_link)."""
        z = torch.zeros_like(p)
        P, Rs, _, _ = self.forward(p, R, z, z, q, torch.zeros_like(q), all_bodies=True)
        pts = []
        for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
            i = self.body_names.index(name)
            c = self.contact_points[name].to(p.dtype)
            pts.append(P[..., i, None, :] + (Rs[..., i, None, :, :] @ c.unsqueeze(-1)).squeeze(-1))
        return torch.cat(pts, -2)


def prior_buffers() -> dict:
    """The reference_pd prior's buffers (action_prior.py:16-20), float32."""
    return {
        "default_q": torch.tensor(default_joint_pos_list(), dtype=torch.float32),
        "alpha": torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32),
        "kd_over_kp": torch.tensor([kd(motor_of(n)[2]) / kp(motor_of(n)[2]) for n in G1_JOINT_NAMES],
                                   dtype=torch.float32),
    }
