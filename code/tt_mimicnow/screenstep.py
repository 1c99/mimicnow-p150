"""The screening step of screen.screen_clips on a fixed schedule, for speed row S2 of docs/GATES.md section 6.

Slot ``i`` of a width-W batch holds gate clip ``i mod 64`` from frame ``clip_start + (i div 64) mod 200``; no
refills. One step is the body of screen_clips' loop without the body error (FK) and the refill bookkeeping: goal,
policy, world model (normalizer, network, drift, integration), termination margin and peak, done flags, observation
update. ``tests/test_screenstep.py`` checks it against screen_clips on the same slots.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .arch import NUM_J, XI_DIM
from .mdp import normalize_xi, termination_margin

S2_CLIPS, S2_FRAME_SPAN = 64, 200


def s2_slots(motion, width: int, clips: int = S2_CLIPS, span: int = S2_FRAME_SPAN):
    i = torch.arange(width)
    c = i % clips
    return c, motion.clip_start[c] + (i // clips) % span


@dataclass
class StepState:
    f: torch.Tensor
    end: torch.Tensor
    S: list
    hist: torch.Tensor
    xi: torch.Tensor
    xn: torch.Tensor
    speak: torch.Tensor
    done: torch.Tensor


@torch.no_grad()
def start_state(motion, mdp, clip: torch.Tensor, f0: torch.Tensor, hist_len: int = 10) -> StepState:
    """As screen_clips' start(): reference state (joints clamped), zero previous action, the evaluator's context,
    the first observation repeated."""
    W = len(clip)
    xi = torch.zeros(W, XI_DIM)
    xi[:, 0] = 1.
    p, R, v, w, q, qd = motion.ref_state(f0)
    q = torch.clamp(q, mdp.kin.q_lo, mdp.kin.q_hi)
    S = [p, R, v, w, q, qd]
    o = mdp.obs(tuple(S), torch.zeros(W, NUM_J), xi, f0)
    return StepState(f0.clone(), motion.clip_end[clip].clone(), S, o.unsqueeze(1).repeat(1, hist_len, 1), xi,
                     normalize_xi(xi), torch.zeros(W), torch.zeros(W, dtype=torch.bool))


class Timed:
    """Wraps a callable and adds its wall time to ``self.s``."""

    def __init__(self, fn):
        self.fn, self.s = fn, 0.0

    def __call__(self, *a):
        t = time.perf_counter()
        out = self.fn(*a)
        self.s += time.perf_counter() - t
        return out


@torch.no_grad()
def step(st: StepState, motion, mdp, policy_fn, wm, wm_net=None, goal_frames: int = 10):
    """One screening step in place (screen.py loop body, no body error, no refill). Returns the action."""
    g = motion.goal(st.f, goal_frames)
    a = policy_fn(st.hist, g).float()
    st.S = list(wm.step(tuple(st.S), a, st.xn, net=wm_net))
    f1 = torch.minimum(st.f + 1, st.end)
    m = termination_margin(motion, st.S, f1)
    live = ~st.done
    st.speak = torch.where(live, torch.maximum(st.speak, m.clamp(max=1.)), st.speak)
    st.done = st.done | (live & ((m > 1) | (st.f + 1 >= st.end)))
    st.f = f1
    st.hist = torch.cat((st.hist[:, 1:], mdp.obs(tuple(st.S), a, st.xi, st.f).unsqueeze(1)), 1)
    return a
