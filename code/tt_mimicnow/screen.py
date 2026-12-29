"""World-model screening of a clip library (upstream mimicnow/wm_screen.py:screen_clips, Apache-2.0).

The same schedule as upstream: every clip (or segment) starts from its first reference frame at rest with the
evaluator's context, the policy acts deterministically on a repeated-observation history, the world model predicts
the next state, and each clip's score is its peak termination margin (capped at 1). Slots refill every 8 steps,
longest clips first; once the library is exhausted the batch narrows.

Differences from upstream, all on purpose: the policy and the world-model network are callables (``policy_fn``,
``wm_net``), so the same loop runs the float32 reference, the bfloat16 reference and the device; upstream hard-codes
a bf16 copy of the network (wm_screen.py:53) and a CUDA autocast region around the policy (wm_screen.py:104-106).
``tests/test_screen.py`` checks that with upstream's choices plugged in this loop returns upstream's result.
"""

from __future__ import annotations

import torch

from .arch import NUM_J, SCREEN_BODY_EVERY, SCREEN_REFILL_EVERY, SCREEN_WIDTH, XI_DIM
from .mdp import anchored_body_error, normalize_xi, termination_margin


@torch.no_grad()
def screen_clips(motion, mdp, policy_fn, wm, wm_net=None, goal_frames=10, hist_len=10, width=SCREEN_WIDTH,
                 segment=0, runup=0, body_peak=None, step_hook=None):
    """Peak termination margin of every clip -> (peak over clips, steps run). ``body_peak`` as upstream."""
    dev = motion.clip_start.device
    n = len(motion.clip_start)
    lengths = motion.clip_end - motion.clip_start + 1
    clips = torch.arange(n, device=dev)
    seg_clip, seg_start = clips, motion.clip_start[clips]
    if segment:
        pieces = (lengths[clips] + segment - 1) // segment
        seg_clip = torch.repeat_interleave(clips, pieces)
        first = torch.cumsum(pieces, 0) - pieces
        k = torch.arange(len(seg_clip), device=dev) - torch.repeat_interleave(first, pieces)
        seg_start = torch.clamp(motion.clip_start[seg_clip] + k * segment - runup, min=motion.clip_start[seg_clip])
    seg_end = motion.clip_end[seg_clip]
    if segment:
        seg_end = torch.minimum(seg_end, motion.clip_start[seg_clip] + (k + 1) * segment - 1)
    order = torch.argsort(seg_end - seg_start, descending=True)
    total = len(order)
    W = min(width, total)
    kin = mdp.kin

    peak = torch.zeros(n, device=dev)
    xi = torch.zeros(W, XI_DIM, device=dev)
    xi[:, 0] = 1.
    xn = normalize_xi(xi)

    def start(ids, sg):
        f0 = seg_start[sg]
        p, R, v, w, q, qd = motion.ref_state(f0)
        q = torch.clamp(q, kin.q_lo, kin.q_hi)
        o = mdp.obs((p, R, v, w, q, qd), torch.zeros(len(ids), NUM_J, device=dev), xi[:len(ids)], f0)
        return f0, (p, R, v, w, q, qd), o.unsqueeze(1).repeat(1, hist_len, 1)

    slot_seg = order[:W].clone()
    f, S, hist = start(torch.arange(W, device=dev), slot_seg)
    S = list(S)
    end = seg_end[slot_seg].clone()
    speak = torch.zeros(W, device=dev)
    sbody = torch.zeros(W, device=dev)
    done = torch.zeros(W, dtype=torch.bool, device=dev)
    active = torch.ones(W, dtype=torch.bool, device=dev)
    nxt, steps = W, 0
    while True:
        g = motion.goal(f, goal_frames)
        a = policy_fn(hist, g).float()
        S = list(wm.step(tuple(S), a, xn, net=wm_net))
        if step_hook is not None:
            step_hook(steps, f, a, S)
        f1 = torch.minimum(f + 1, end)
        m = termination_margin(motion, S, f1)
        live = active & ~done
        speak = torch.where(live, torch.maximum(speak, m.clamp(max=1.)), speak)
        if body_peak is not None and steps % SCREEN_BODY_EVERY == 0:
            sbody = torch.where(live, torch.maximum(sbody, anchored_body_error(motion, kin, S, f1)), sbody)
        done = done | (live & ((m > 1) | (f + 1 >= end)))
        f = f1
        hist = torch.cat((hist[:, 1:], mdp.obs(tuple(S), a, xi, f).unsqueeze(1)), 1)
        steps += 1
        if steps % SCREEN_REFILL_EVERY:
            continue
        fin = (done & active).nonzero().flatten()
        if len(fin):
            peak.scatter_reduce_(0, seg_clip[slot_seg[fin]], speak[fin], 'amax')
            if body_peak is not None:
                body_peak.scatter_reduce_(0, seg_clip[slot_seg[fin]], sbody[fin], 'amax')
            take = min(len(fin), total - nxt)
            if take:
                ids, sg = fin[:take], order[nxt:nxt + take]
                nxt += take
                f0, S0, h0 = start(ids, sg)
                f[ids], hist[ids], end[ids], slot_seg[ids] = f0, h0, seg_end[sg], sg
                for x, x0 in zip(S, S0):
                    x[ids] = x0
                speak[ids], done[ids] = 0., False
                sbody[ids] = 0.
            active[fin[take:]] = False
        if nxt == total:
            alive = active.nonzero().flatten()
            if not len(alive):
                break
            if len(alive) <= len(active) // 2:
                f, hist, end, slot_seg = f[alive], hist[alive], end[alive], slot_seg[alive]
                S = [x[alive] for x in S]
                speak, done, active = speak[alive], done[alive], active[alive]
                sbody = sbody[alive]
                xi, xn = xi[:len(alive)], xn[:len(alive)]
    return peak, steps


def exam_risk(peak: torch.Tensor, body_peak: torch.Tensor, term_height: float = 0.25) -> torch.Tensor:
    """The world-model exam's per-clip risk (train.py:258): peak margin + peak body error in termination heights."""
    return peak + body_peak / term_height
