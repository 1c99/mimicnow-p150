"""Host float32 mirror of MimicNow's networks (upstream mimicnow/networks.py, Apache-2.0).

Same module structure and state-dict keys as upstream, so a released checkpoint's ``pi`` loads unchanged and the
outputs match upstream op for op on the CPU (tests/test_model.py). The device version reuses the weights from here;
the v2 references are computed with the upstream modules themselves (code/tt_mimicnow/upstream.py).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .arch import CONTROL_DT, GOAL_FRAME_DIM, NUM_J, OBS_DIM, SEMI_IMPLICIT, WM_HIDDEN, WM_IN, WM_OUT, Z_DIM
from .g1 import prior_buffers
from .mdp import invariant_features
from .mirror import Mirror
from .rotations import so3_exp, yaw_mat


def mlp(inp: int, hidden, out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:  # networks.py:12-21
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):  # networks.py:24-57 (frozen here: no update)
    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = eps

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


class ReferenceActionPrior(nn.Module):  # action_prior.py:7-31, mode reference_pd
    def __init__(self, rho: float = 0.25):
        super().__init__()
        self.rho = rho
        for k, v in prior_buffers().items():
            self.register_buffer(k, v)

    def forward(self, residual, raw_goal):
        reference_velocity = raw_goal[..., 44:73].float() * 10.
        q = raw_goal[..., 15:44]
        prior = (q.float() - self.default_q + self.rho * self.kd_over_kp * reference_velocity) / self.alpha
        return prior + residual.float()


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}) + reference prior, mirrored and averaged (networks.py:184-266)."""

    def __init__(self, obs_dim: int = OBS_DIM, goal_dim: int = GOAL_FRAME_DIM * 10, hist: int = 10,
                 z_dim: int = Z_DIM, hidden=(2048, 1024, 512, 256), rho: float = 0.25):
        super().__init__()
        self.hist = hist
        self.enc = mlp(goal_dim, list(hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(hidden), NUM_J)
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.prior = ReferenceActionPrior(rho)
        self.symmetric = False

    def set_symmetric(self, on: bool = True):
        self.symmetric = bool(on)
        if self.symmetric and not hasattr(self, "m_obs_perm"):
            m = Mirror(self.enc[0].in_features // GOAL_FRAME_DIM, "cpu")
            dev = self.dec[-1].weight.device
            for name in ("obs_perm", "obs_sign", "goal_perm", "goal_sign", "act_perm", "act_sign"):
                self.register_buffer("m_" + name, getattr(m, name).to(dev), persistent=False)
        return self

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        flag = sd.pop("symmetric_policy", None)
        self.set_symmetric(flag is not None and bool(flag))
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def encode(self, goal):
        return torch.tanh(self.enc(self.goal_norm(goal)))

    def decode(self, obs_hist, z):
        return self.dec(torch.cat((z, self.obs_norm(obs_hist).flatten(-2)), -1))

    def mirror_inputs(self, obs_hist, goal):
        """The batch of both passes: inputs and their mirror images (networks.py:237-238)."""
        o2 = torch.cat((obs_hist, obs_hist[..., self.m_obs_perm] * self.m_obs_sign), 0)
        g2 = torch.cat((goal, goal[..., self.m_goal_perm] * self.m_goal_sign), 0)
        return o2, g2

    def combine(self, a2, n):
        """Average of the first pass and the mirrored second pass (networks.py:240)."""
        return 0.5 * (a2[:n] + a2[n:][..., self.m_act_perm] * self.m_act_sign)

    def forward(self, obs_hist, goal):
        if self.symmetric:
            n = obs_hist.shape[0]
            o2, g2 = self.mirror_inputs(obs_hist, goal)
            return self.combine(self.prior(self.decode(o2, self.encode(g2)), g2), n)
        return self.prior(self.decode(obs_hist, self.encode(goal)), goal)


class WorldModel(nn.Module):
    """s_{t+1} = f_phi(s_t, a_t, xi) with semi-implicit integration (networks.py:73-160)."""

    def __init__(self, hidden=WM_HIDDEN, semi_implicit: float = SEMI_IMPLICIT):
        super().__init__()
        self.in_dim, self.semi_implicit = WM_IN, float(semi_implicit)
        self.net = mlp(WM_IN, list(hidden), WM_OUT, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(WM_IN)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)
        self.inc_norm = RunningNorm(WM_OUT, eps=1e-4)

    def _drift(self, S, v1, w1, qd1):  # networks.py:95-105
        p, R, v, w, q, qd = S
        b = CONTROL_DT * self.semi_implicit
        a = CONTROL_DT - b
        H = yaw_mat(R)
        return ((H.transpose(-1, -2) @ (a * v + b * v1).unsqueeze(-1)).squeeze(-1),
                (R.transpose(-1, -2) @ (a * w + b * w1).unsqueeze(-1)).squeeze(-1), a * qd + b * qd1)

    def add_drift(self, S, d):  # networks.py:113-119
        p, R, v, w, q, qd = S
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        gp, gth, gq = self._drift(S, v + (R @ dv.unsqueeze(-1)).squeeze(-1), w + (R @ dw.unsqueeze(-1)).squeeze(-1),
                                  qd + dqd)
        return torch.cat((dp + gp, dth + gth, dv, dw, dq + gq, dqd), -1)

    def inputs(self, S, a, xi_n):  # networks.py:124-125
        return torch.cat((invariant_features(S), a, xi_n), -1)

    def normed_inputs(self, S, a, xi_n):
        return self.in_norm(self.inputs(S, a, xi_n))

    def integrate(self, S, y):
        """Network output y -> next state (networks.py:151-160): denormalize, add the drift, integrate."""
        p, R, v, w, q, qd = S
        d = y * self.out_norm.std() + self.out_norm.mean
        d = self.add_drift(S, d)
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        return (p + (H @ dp.unsqueeze(-1)).squeeze(-1), R @ so3_exp(dth), v + (R @ dv.unsqueeze(-1)).squeeze(-1),
                w + (R @ dw.unsqueeze(-1)).squeeze(-1), q + dq, qd + dqd)

    def step(self, S, a, xi_n, net=None):
        """One step; ``net`` (callable on the normalized inputs) replaces self.net, e.g. a bf16 or device copy."""
        x = self.normed_inputs(S, a, xi_n)
        y = self.net(x) if net is None else net(x)
        return self.integrate(S, y)


def bf16_net(net: nn.Module):
    """The upstream screen's world-model network: a bf16 weight copy, input cast to bf16, output to float32
    (wm_screen.py:51-59)."""
    n16 = copy.deepcopy(net).to(torch.bfloat16)
    return lambda x: n16(x.to(torch.bfloat16)).float()


STANDIN_SEED = 20261224


def standin_world_model(calib_inputs: torch.Tensor, seed: int = STANDIN_SEED, module=WorldModel) -> nn.Module:
    """WM-STANDIN-v1 (docs/GATES.md section 2): upstream's architecture with seeded weights, not a trained model.

    ``torch.manual_seed(seed)``; build ``module()`` (PyTorch's default Linear and LayerNorm init; the last layer is
    zeroed by the constructor as upstream does) and re-draw the last layer with ``reset_parameters()`` from the same
    generator. ``in_norm`` takes the mean and biased variance of ``calib_inputs`` (rows of the 133 raw inputs);
    ``out_norm`` and ``inc_norm`` stay mean 0, variance 1. ``module`` may be upstream's WorldModel class.
    """
    torch.manual_seed(seed)
    wm = module()
    wm.net[-1].reset_parameters()
    x = calib_inputs.reshape(-1, WM_IN).double()
    with torch.no_grad():
        wm.in_norm.mean.copy_(x.mean(0).float())
        wm.in_norm.var.copy_(x.var(0, unbiased=False).float())
        wm.in_norm.count.fill_(float(x.shape[0]))
    return wm.eval().requires_grad_(False)
