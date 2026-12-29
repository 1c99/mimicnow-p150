"""Left-right mirror maps of the policy's observation, goal and action (upstream mimicnow/symmetry.py, Apache-2.0).

The released policy is exactly reflection-equivariant (networks.py:205-242): pi(o, g) = (f(o, g) + M f(M o, M g)) / 2.
Every map is a permutation with signs, so it is exact in any float format.
"""

from __future__ import annotations

import torch

from .arch import GOAL_FRAME_DIM, NUM_J, OBS_DIM
from .g1 import G1_JOINT_NAMES


def joint_maps() -> tuple[list[int], list[float]]:  # symmetry.py:15-21
    perm, sign = [], []
    for name in G1_JOINT_NAMES:
        other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(G1_JOINT_NAMES.index(other))
        sign.append(-1.0 if ("_roll_" in name or "_yaw_" in name) else 1.0)
    return perm, sign


JOINT_PERM, JOINT_SIGN = joint_maps()
VEC = (1.0, -1.0, 1.0)  # polar vectors
AXIAL = (-1.0, 1.0, -1.0)  # angular velocities
ROT6 = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)  # mat_to_6d of M R M


class Mirror:
    """Index/sign maps of the observation, the goal (``goal_frames`` frames) and the action (symmetry.py:30-49)."""

    def __init__(self, goal_frames: int, device="cpu"):
        J = range(NUM_J)
        jp = lambda off: [off + JOINT_PERM[i] for i in J]  # noqa: E731
        js = list(JOINT_SIGN)
        obs_perm = jp(0) + jp(29) + [58, 59, 60] + [61, 62, 63] + jp(64) + list(range(93, 99))
        obs_sign = js + js + list(AXIAL) + list(VEC) + js + list(ROT6)
        g_perm = [0, 1, 2] + list(range(3, 9)) + [9, 10, 11] + [12, 13, 14] + jp(15) + jp(44)
        g_sign = list(VEC) + list(ROT6) + list(VEC) + list(AXIAL) + js + js
        assert len(obs_perm) == OBS_DIM and len(g_perm) == GOAL_FRAME_DIM
        G = len(g_perm)
        goal_perm = [k * G + i for k in range(goal_frames) for i in g_perm]
        t = lambda x, dt=torch.long: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        self.obs_perm, self.obs_sign = t(obs_perm), t(obs_sign, torch.float32)
        self.goal_perm, self.goal_sign = t(goal_perm), t(g_sign * goal_frames, torch.float32)
        self.act_perm, self.act_sign = t(JOINT_PERM), t(JOINT_SIGN, torch.float32)
