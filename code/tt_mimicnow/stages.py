"""Host (ttnn-free) halves of the device networks: padded layer tensors, the host side of a policy call, and an fp32
host copy of the padded device graphs for the per-layer comparison (scripts/m1_layers.py) and the host tests.

Padding (docs/OP_MAP.md): rows to a multiple of 32 with zeros; goal 730 -> 736 and observation 990 -> 992 columns;
the decoder's first layer reads [z (32), observation rows (992)] = 1024 columns, so the 2 padded columns carry zero
weights; outputs 29 -> 32 (policy) and 70 -> 96 (world model) with zero weights and biases.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .arch import DEC_IN, GOAL_DIM, HIST, NUM_J, OBS_DIM, WM_IN, WM_OUT
from .profiles import pad_to_tile

LN_EPS = 1e-5  # torch.nn.LayerNorm default, as upstream builds it (networks.py:12-21)
GOAL_COLS, OBS_COLS = pad_to_tile(GOAL_DIM), pad_to_tile(OBS_DIM * HIST)  # 736, 992


def linear_t(w: torch.Tensor, b: torch.Tensor):
    """torch Linear (out, in) -> zero-padded (in_pad, out_pad) weight and (1, out_pad) bias, fp32."""
    n, k = w.shape
    wt = torch.zeros(pad_to_tile(k), pad_to_tile(n))
    wt[:k, :n] = w.detach().float().t()
    bt = torch.zeros(1, pad_to_tile(n))
    bt[0, :n] = b.detach().float()
    return wt, bt


def policy_layers(pi) -> dict:
    """The policy's ten Linear layers (enc 5, dec 5), padded; ``pi`` is model.Policy or upstream's Policy."""
    enc = [pi.enc[i] for i in range(0, len(pi.enc), 2)]
    dec = [pi.dec[i] for i in range(0, len(pi.dec), 2)]
    if enc[0].in_features != GOAL_DIM or dec[0].in_features != DEC_IN or len(enc) != 5 or len(dec) != 5:
        raise ValueError("unexpected policy layout")
    return {"enc": [linear_t(m.weight, m.bias) for m in enc], "dec": [linear_t(m.weight, m.bias) for m in dec]}


def wm_layers(net) -> dict:
    """The world-model network's 4 Linear and 3 LayerNorm layers (net.0, 3, 6, 9 and net.1, 4, 7), padded."""
    lin = [net[i] for i in (0, 3, 6, 9)]
    lns = [net[i] for i in (1, 4, 7)]
    if lin[0].in_features != WM_IN or lin[-1].out_features != WM_OUT:
        raise ValueError("unexpected world-model layout")
    for m in lns:
        if m.eps != LN_EPS or not m.elementwise_affine:
            raise ValueError("unexpected LayerNorm")
    return {"lin": [linear_t(m.weight, m.bias) for m in lin],
            "ln": [(m.weight.detach().float().reshape(1, -1), m.bias.detach().float().reshape(1, -1)) for m in lns]}


def pad_rows(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    out = torch.zeros(rows, cols, dtype=torch.float32)
    out[:x.shape[0], :x.shape[1]] = x
    return out


def policy_host_rows_ref(pi, obs_hist: torch.Tensor, goal: torch.Tensor):
    """(B, 10, 99), (B, 730) -> normalized goal rows (R, 736), observation rows (R, 992), the mirrored raw goal (2B,
    730). fp32, model.Policy's own mirror and normalizers (networks.py:236-238, 260-264). The reference for
    ``policy_host_rows``, which writes the same values with fewer copies."""
    o2, g2 = pi.mirror_inputs(obs_hist.float(), goal.float())
    gn, on = pi.goal_norm(g2), pi.obs_norm(o2).flatten(-2)
    r = pad_to_tile(gn.shape[0])
    return pad_rows(gn, r, GOAL_COLS), pad_rows(on, r, OBS_COLS), g2


PRIOR_COLS = 73  # the prior reads the goal's first frame only (action_prior.py:25-31: raw_goal[15:44], [44:73])


def _norm_into(x: torch.Tensor, norm, out: torch.Tensor):
    """out = (x - mean) / sqrt(var + eps^2), the same two IEEE operations as RunningNorm.forward."""
    torch.sub(x, norm.mean, out=out)
    out.div_(torch.sqrt(norm.var + norm.eps ** 2))


def policy_host_rows(pi, obs_hist: torch.Tensor, goal: torch.Tensor, bufs: dict | None = None):
    """The values of ``policy_host_rows_ref`` (bit for bit, tests/test_stages.py), written straight into the padded
    row blocks: goal rows (R, 736), observation rows (R, 992), and the mirrored first goal frame (2B, 73) that the
    prior needs. ``bufs`` (optional) holds zeroed blocks of the right size to reuse; their pad stays zero."""
    obs_hist, goal = obs_hist.float(), goal.float()
    b = goal.shape[0]
    n2, r = 2 * b, pad_to_tile(2 * b)
    if bufs is not None and bufs.get("n2") == n2:  # same row count: the pad rows and columns are still zero
        gr, orow = bufs["g"], bufs["o"]
    else:
        gr, orow = torch.zeros(r, GOAL_COLS), torch.zeros(r, OBS_COLS)
        if bufs is not None:
            bufs.update(n2=n2, g=gr, o=orow)
    gm = torch.index_select(goal, 1, pi.m_goal_perm).mul_(pi.m_goal_sign)
    _norm_into(goal, pi.goal_norm, gr[:b, :GOAL_DIM])
    _norm_into(gm, pi.goal_norm, gr[b:n2, :GOAL_DIM])
    ov = orow[:n2, :OBS_DIM * HIST].view(n2, HIST, OBS_DIM)
    om = torch.index_select(obs_hist, 2, pi.m_obs_perm).mul_(pi.m_obs_sign)
    _norm_into(obs_hist, pi.obs_norm, ov[:b])
    _norm_into(om, pi.obs_norm, ov[b:])
    g2 = torch.cat((goal[:, :PRIOR_COLS], gm[:, :PRIOR_COLS]), 0)
    return gr, orow, g2


def policy_finish(pi, res: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
    """Residual rows (R, >= 29) -> actions (B, 29): the prior on both passes, then the mirror average (fp32). ``g2``:
    the mirrored raw goal, or its first ``PRIOR_COLS`` columns."""
    n2 = g2.shape[0]
    return pi.combine(pi.prior(res[:n2, :NUM_J].float(), g2), n2 // 2)


def policy_graph_host(lay: dict, gr: torch.Tensor, orow: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
    """fp32 host copy of the device policy graph on padded rows -> (R, 32) residual rows."""
    x = gr
    for i, (w, b) in enumerate(lay["enc"]):
        y = x @ w + b
        x = torch.tanh(y) if i == len(lay["enc"]) - 1 else F.elu(y)
        if stages is not None:
            stages[f"enc{i}"] = x
    x = torch.cat((x, orow), -1)
    for i, (w, b) in enumerate(lay["dec"]):
        y = x @ w + b
        x = y if i == len(lay["dec"]) - 1 else F.elu(y)
        if stages is not None:
            stages[f"dec{i}"] = x
    return x


def wm_graph_host(lay: dict, x: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
    """fp32 host copy of the device world-model graph on padded rows -> (N, 96)."""
    for i, (w, b) in enumerate(lay["lin"]):
        y = x @ w + b
        if i == len(lay["lin"]) - 1:
            x = y
        else:
            g, bb = lay["ln"][i]
            h = F.layer_norm(y, (y.shape[-1],), g[0], bb[0], LN_EPS)
            if stages is not None:
                stages[f"ln{i}"] = h
            x = F.silu(h)
        if stages is not None:
            stages[f"lin{i}"] = x
    return x
