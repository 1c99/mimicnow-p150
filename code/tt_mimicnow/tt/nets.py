"""The MimicNow policy and world-model networks on the p150a (docs/OP_MAP.md, phase 1).

Only the MLPs run on the card. The host keeps, in fp32 and with the host mirror's own code (model.py, bit-identical to
upstream on the CPU): the input normalizers, the mirror pass (both rows built on the host), the reference action
prior, the mirror average, and everything the world model does around its network (input normalizer, output
denormalizer, drift, integration). Profiles: ``tt_mimicnow.profiles``.

Shapes on the card (rows padded to a multiple of 32 with zeros; padded columns carry zero weights):
  policy  goal rows (R, 736) -> enc 2048, 1024, 512, 256 (ELU) -> 32 (tanh) = z
          [z, obs rows (R, 992)] (R, 1024) -> dec 2048, 1024, 512, 256 (ELU) -> 32 (29 used)
  world   inputs (N, 160) -> 3 x [2048, LayerNorm, SiLU] -> 96 (70 used)
"""

from __future__ import annotations

import torch
import ttnn

from ..arch import WM_IN, WM_OUT, Z_DIM
from ..profiles import PROFILES, TILE, pad_to_tile
from ..stages import GOAL_COLS, LN_EPS, OBS_COLS, pad_rows, policy_finish, policy_host_rows, policy_layers, wm_layers

TRACE_REGION = 16 << 20
# Largest single device call: above these the pinned ttnn's matmuls slowed down more than linearly in development
# runs of dev/profile_wide.py (output not saved), so wider calls are split. The gate's calls (6,272 policy rows,
# 3,136 world-model rows) are single calls either way.
POLICY_MAX_BATCH = 16384  # inputs, 2 rows each
WM_MAX_ROWS = 16384


class _Net:
    def __init__(self, device, profile: str):
        self.device = device
        self.p = PROFILES[profile]
        self.act = getattr(ttnn, self.p.act)
        self.mm = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, self.p.fidelity),
                                                   math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.ln_cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                       fp32_dest_acc_en=True, packer_l1_acc=False)

    def up(self, t: torch.Tensor, dtype):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def up_linear(self, wb):
        return self.up(wb[0], getattr(ttnn, self.p.weight)), self.up(wb[1], getattr(ttnn, self.p.param))

    def host(self, t: torch.Tensor):
        """Host-side ttnn tensor of an input block, row-major in the profile's activation dtype (bf16: torch's
        round-to-nearest-even, the same values ttnn.from_torch makes). The graph tilizes it on the card, which is
        bit-identical to a host tilize (dev/check_upload.py)."""
        if self.act == ttnn.bfloat16:
            t = t.to(torch.bfloat16)
        return ttnn.from_torch(t.contiguous(), dtype=self.act, layout=ttnn.ROW_MAJOR_LAYOUT)

    @staticmethod
    def tile(x_in):
        return ttnn.to_layout(x_in, ttnn.TILE_LAYOUT)

    def linear(self, x, wb):
        return ttnn.linear(x, wb[0], bias=wb[1], compute_kernel_config=self.mm, dtype=self.act)


class DevicePolicy(_Net):
    """The released policy with its MLPs on the card. ``pi`` is the host model.Policy (fp32), which supplies the
    normalizers, mirror maps and the action prior."""

    def __init__(self, device, pi, profile: str = "accurate"):
        super().__init__(device, profile)
        if not pi.symmetric:
            raise ValueError("the released policies are symmetric")
        self.pi = pi
        lay = policy_layers(pi)
        self.enc = [self.up_linear(wb) for wb in lay["enc"]]
        self.dec = [self.up_linear(wb) for wb in lay["dec"]]
        self.gk, self.ok = GOAL_COLS, OBS_COLS
        assert self.enc[-1][0].shape[-1] == Z_DIM == TILE and self.gk == 736 and self.ok == 992
        self._trace = None
        self._bufs: dict = {}  # padded host row blocks, reused while the row count stays the same

    # --- host halves (fp32, model.Policy's own code; stages.py) ------------------------------------------------
    def host_rows(self, obs_hist: torch.Tensor, goal: torch.Tensor):
        return policy_host_rows(self.pi, obs_hist, goal, self._bufs)

    def finish(self, res: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        return policy_finish(self.pi, res, g2)

    # --- device graph --------------------------------------------------------------------------------------------
    def graph(self, g_in, o_in, stages: dict | None = None):
        """Device row-major (R, 736) goal rows and (R, 992) observation rows (kept) -> (R, 32) residual rows."""
        x = self.tile(g_in)
        for i, wb in enumerate(self.enc):
            y = self.linear(x, wb)
            ttnn.deallocate(x)
            x = ttnn.tanh(y, fast_and_approximate_mode=False) if i == len(self.enc) - 1 else ttnn.elu(y, alpha=1.0)
            ttnn.deallocate(y)
            if stages is not None:
                stages[f"enc{i}"] = ttnn.to_torch(x).float()
        o = self.tile(o_in)
        h = ttnn.concat([x, o], dim=-1)
        ttnn.deallocate(x), ttnn.deallocate(o)
        x = h
        for i, wb in enumerate(self.dec):
            y = self.linear(x, wb)
            ttnn.deallocate(x)
            if i == len(self.dec) - 1:
                x = y
            else:
                x = ttnn.elu(y, alpha=1.0)
                ttnn.deallocate(y)
            if stages is not None:
                stages[f"dec{i}"] = ttnn.to_torch(x).float()
        return x

    def __call__(self, obs_hist: torch.Tensor, goal: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
        """Eager call on any batch: (B, 10, 99), (B, 730) host fp32 -> (B, 29) host fp32 actions."""
        b, step = obs_hist.shape[0], POLICY_MAX_BATCH
        if b > step and stages is None:
            return torch.cat([self(obs_hist[i:i + step], goal[i:i + step]) for i in range(0, b, step)], 0)
        gr, orow, g2 = self.host_rows(obs_hist, goal)
        g_in = ttnn.to_device(self.host(gr), self.device)
        o_in = ttnn.to_device(self.host(orow), self.device)
        out = self.graph(g_in, o_in, stages)
        res = ttnn.to_torch(out).float()
        for t in (g_in, o_in, out):
            ttnn.deallocate(t)
        return self.finish(res, g2)

    # --- traced fixed batch (the closed-loop call) ---------------------------------------------------------------
    def capture(self, batch: int = 1):
        """Record the graph for ``batch`` inputs as one metal trace (device opened with a trace region). No device
        buffer may be allocated after this while the trace is in use."""
        if self._trace is not None:
            raise RuntimeError("already captured")
        r = pad_to_tile(2 * batch)
        self._g = ttnn.to_device(self.host(torch.zeros(r, self.gk)), self.device)
        self._o = ttnn.to_device(self.host(torch.zeros(r, self.ok)), self.device)
        ttnn.deallocate(self.graph(self._g, self._o))  # compile once, eagerly
        ttnn.synchronize_device(self.device)
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        self._out = self.graph(self._g, self._o)
        ttnn.end_trace_capture(self.device, tid, cq_id=0)
        self._trace, self._batch = tid, batch

    def traced(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self._trace is None or obs_hist.shape[0] != self._batch:
            raise RuntimeError("capture(batch) first, with this batch")
        gr, orow, g2 = self.host_rows(obs_hist, goal)
        ttnn.copy_host_to_device_tensor(self.host(gr), self._g, cq_id=0)
        ttnn.copy_host_to_device_tensor(self.host(orow), self._o, cq_id=0)
        ttnn.execute_trace(self.device, self._trace, cq_id=0, blocking=False)
        res = ttnn.to_torch(self._out).float()
        return self.finish(res, g2)

    def release(self):
        if self._trace is not None:
            ttnn.release_trace(self.device, self._trace)
            for t in (self._g, self._o, self._out):
                ttnn.deallocate(t)
            self._trace = None


class DeviceWorldModelNet(_Net):
    """The world model's network (net) on the card: normalized inputs (N, 133) host fp32 -> outputs y (N, 70) host
    fp32. A drop-in for ``WorldModel.step(..., net=...)``: the host keeps the normalizers and the integration."""

    def __init__(self, device, net, profile: str = "accurate"):
        super().__init__(device, profile)
        lay = wm_layers(net)
        self.lin = [self.up_linear(wb) for wb in lay["lin"]]
        pdt = getattr(ttnn, self.p.param)
        self.ln = [(self.up(g, pdt), self.up(b, pdt)) for g, b in lay["ln"]]
        self.k = pad_to_tile(WM_IN)

    def layer_norm(self, x, gb):
        g, b = gb
        if self.p.ln == "fused":
            return ttnn.layer_norm(x, weight=g, bias=b, epsilon=LN_EPS, compute_kernel_config=self.ln_cfg)
        mu = ttnn.mean(x, dim=-1, keepdim=True)
        xc = ttnn.subtract(x, mu)
        ttnn.deallocate(mu)
        sq = ttnn.multiply(xc, xc)
        var = ttnn.mean(sq, dim=-1, keepdim=True)
        ttnn.deallocate(sq)
        ve = ttnn.add(var, LN_EPS)
        ttnn.deallocate(var)
        inv = ttnn.rsqrt(ve, fast_and_approximate_mode=False)
        ttnn.deallocate(ve)
        y = ttnn.multiply(xc, inv)
        ttnn.deallocate(xc), ttnn.deallocate(inv)
        yg = ttnn.multiply(y, g)
        ttnn.deallocate(y)
        out = ttnn.add(yg, b)
        ttnn.deallocate(yg)
        return out

    def graph(self, x_in, stages: dict | None = None):
        x = self.tile(x_in)
        for i, wb in enumerate(self.lin):
            y = self.linear(x, wb)
            ttnn.deallocate(x)
            if i == len(self.lin) - 1:
                x = y
            else:
                h = self.layer_norm(y, self.ln[i])
                ttnn.deallocate(y)
                if stages is not None:
                    stages[f"ln{i}"] = ttnn.to_torch(h).float()
                x = ttnn.silu(h)
                ttnn.deallocate(h)
            if stages is not None:
                stages[f"lin{i}"] = ttnn.to_torch(x).float()
        return x

    def __call__(self, x: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
        n = x.shape[0]
        if n > WM_MAX_ROWS and stages is None:
            return torch.cat([self(x[i:i + WM_MAX_ROWS]) for i in range(0, n, WM_MAX_ROWS)], 0)
        x_in = ttnn.to_device(self.host(pad_rows(x.float(), pad_to_tile(n), self.k)), self.device)
        out = self.graph(x_in, stages)
        y = ttnn.to_torch(out).float()[:n, :WM_OUT]
        ttnn.deallocate(x_in), ttnn.deallocate(out)
        return y
