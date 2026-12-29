"""The analytic MDP heads that the policy and the world model read (upstream mimicnow/mdp.py, Apache-2.0).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear and angular velocity, joint
positions and velocities. Only the evaluator-protocol parts are here: observation (no noise), invariant features,
termination margin, the anchored body error of the world-model exam, and the context normalization.
"""

from __future__ import annotations

import torch

from .arch import TERM_HEIGHT, TERM_TILT
from .rotations import mat_to_6d, yaw_mat


def invariant_features(S) -> torch.Tensor:  # mdp.py:61-76
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(H.transpose(-1, -2) @ R), (Rt @ v.unsqueeze(-1)).squeeze(-1),
                      (Rt @ w.unsqueeze(-1)).squeeze(-1), q, qd), -1)


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:  # mdp.py:182-183
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:30] / 0.01, xi[..., 30:33] / 0.05), -1)


def evaluator_xi(n: int, device="cpu") -> torch.Tensor:
    """The evaluator's context: friction 1, no joint or CoM offsets (env.py:71-72, wm_screen.py:69-70)."""
    xi = torch.zeros(n, 33, device=device)
    xi[:, 0] = 1.0
    return xi


class MDP:
    """Duck-typed stand-in for upstream mdp.MDP where screen_clips needs it: ``obs``, ``kin``, ``cfg``."""

    class Cfg:
        term_height, term_tilt = TERM_HEIGHT, TERM_TILT

    def __init__(self, kin, motion, default_q: torch.Tensor):
        self.kin, self.motion, self.default_q, self.cfg = kin, motion, default_q, MDP.Cfg()

    def obs(self, S, a_prev, xi, f) -> torch.Tensor:  # mdp.py:92-99
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:30]
        g_b = -R[..., 2, :]
        rel = mat_to_6d(Rt @ self.motion.root_R[f])
        return torch.cat((q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel), -1)


def termination_margin(motion, S, f) -> torch.Tensor:
    """max(|height error| / 0.25 m, |R_zz error| / 0.8) against reference frame f (wm_screen.py:109-110)."""
    return torch.maximum((motion.root_p[f, 2] - S[0][:, 2]).abs() / TERM_HEIGHT,
                         (motion.root_R[f, 2, 2] - S[1][:, 2, 2]).abs() / TERM_TILT)


def anchored_body_error(motion, kin, S, f) -> torch.Tensor:
    """RMS anchored tracked-body position error [m] (wm_screen.py:87-97)."""
    p, R = S[0], S[1]
    ref_bp = motion.reference_bodies(f)[0]
    bp = kin.forward(*S)[0]
    rp, rR = motion.root_p[f], motion.root_R[f]
    dR = yaw_mat(R @ rR.transpose(-1, -2))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (ref_bp - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    return ((ref - bp) ** 2).sum(-1).mean(-1).sqrt()
