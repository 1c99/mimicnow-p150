"""The pre-registered accuracy check of docs/GATES.md: metric definitions, row lists and the v2 rule.

Every metric compares a run's output with ref_fp32's on the same inputs. The constants and row names here are
fixed by docs/GATES.md and checked by tests/test_gate.py (also against the v2 type rules of tt_med_common.gates_v2);
they are not edited after the first measured run.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._vendor.tt_med_common import gates_v2
from ._vendor.tt_med_common.metrics import nrmse, pcc
from .rotations import geodesic_deg

K = 1.5
FLOORS = {"relative_error": 2e-3, "similarity": 1e-5, "agreement": 1e-3, "abs_unitless": 2e-3, "abs_mm": 0.1,
          "abs_deg": 0.1}
EXAM_FAIL_RISK = 0.6  # mimicnow/config.py:79
ROLLOUT_K = 32  # mimicnow/config.py:50 (imagined steps per actor rollout)
ROLLOUT_START_STRIDE = 4  # every 4th gate input starts a rollout
PROFILES = ("accurate", "fast")
DEFAULT_PROFILE = "accurate"

# Row sets: name -> v2 type. Section numbers refer to docs/GATES.md.
POLICY_ROWS = {  # section 4.1: released seed-0 policy, per batching mode b1 and wide
    "policy_action_nrmse": "relative_error",
    "policy_action_nrmse_p95": "relative_error",
    "policy_action_pcc_min": "similarity",
    "policy_target_p95_deg": "abs_deg",
}
WM_STANDIN_ROWS = {  # section 4.2: WM-STANDIN-v1, one step, network output y
    "wm1_standin_y_nrmse": "relative_error",
    "wm1_standin_y_nrmse_p95": "relative_error",
    "wm1_standin_y_pcc": "similarity",
}
WM_TRAINED_ROWS = {  # section 4.3: a trained world model W*, one step
    "wm1_y_nrmse": "relative_error",
    "wm1_y_nrmse_p95": "relative_error",
    "wm1_root_pos_p95_mm": "abs_mm",
    "wm1_root_rot_p95_deg": "abs_deg",
    "wm1_joint_max_p95_deg": "abs_deg",
}
ROLLOUT_ROWS = {  # section 4.4: W* + policy, K = 32 imagined steps
    "rollout32_root_pos_p95_mm": "abs_mm",
    "rollout32_root_rot_p95_deg": "abs_deg",
    "rollout32_joint_max_p95_deg": "abs_deg",
}
SCREEN_ROWS = {  # section 4.5: W* + policy, screen of the 64 gate clips
    "screen_flag_agreement": "agreement",
    "screen_peak_abs_err_p95": "abs_unitless",
}
ALL_ROWS = {**POLICY_ROWS, **WM_STANDIN_ROWS, **WM_TRAINED_ROWS, **ROLLOUT_ROWS, **SCREEN_ROWS}


def _p95(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(np.percentile(a, 95)) if np.isfinite(a).all() else float("nan")


def _check(ref: torch.Tensor, x: torch.Tensor):
    if ref.shape != x.shape:
        raise ValueError(f"shape {tuple(x.shape)} != reference {tuple(ref.shape)}")


def per_row_nrmse(ref: torch.Tensor, x: torch.Tensor) -> np.ndarray:
    """NRMSE of each input's output vector: rms(x - r) / std(r) over the last dim, float64."""
    _check(ref, x)
    r, a = ref.double(), x.double()
    return ((a - r).pow(2).mean(-1).sqrt() / r.std(-1)).numpy()


def per_row_pcc(ref: torch.Tensor, x: torch.Tensor) -> np.ndarray:
    _check(ref, x)
    r, a = ref.double(), x.double()
    r, a = r - r.mean(-1, keepdim=True), a - a.mean(-1, keepdim=True)
    return ((r * a).sum(-1) / (r.norm(dim=-1) * a.norm(dim=-1))).numpy()


def policy_metrics(ref_a: torch.Tensor, a: torch.Tensor, alpha: torch.Tensor) -> dict:
    """Actions (N, 29) against ref_fp32's. Joint target = default_q + alpha * a (env.py:190), so the target
    difference is alpha * (a - ref) radians."""
    _check(ref_a, a)
    dtarget = torch.rad2deg((a.double() - ref_a.double()).abs() * alpha.double()).amax(-1).numpy()
    pr = per_row_pcc(ref_a, a)
    return {
        "policy_action_nrmse": nrmse(ref_a, a),
        "policy_action_nrmse_p95": _p95(per_row_nrmse(ref_a, a)),
        "policy_action_pcc_min": float(pr.min()) if np.isfinite(pr).all() else float("nan"),
        "policy_target_p95_deg": _p95(dtarget),
    }


def y_metrics(ref_y: torch.Tensor, y: torch.Tensor, prefix: str, pooled_pcc: bool) -> dict:
    out = {f"{prefix}_y_nrmse": nrmse(ref_y, y), f"{prefix}_y_nrmse_p95": _p95(per_row_nrmse(ref_y, y))}
    if pooled_pcc:
        out[f"{prefix}_y_pcc"] = pcc(ref_y, y)
    return out


def state_metrics(ref_S, S, prefix: str) -> dict:
    """Root position [mm], root rotation [deg] and largest joint angle [deg] differences, p95 over inputs."""
    pos = ((S[0].double() - ref_S[0].double()).norm(dim=-1) * 1000).numpy()
    rot = geodesic_deg(S[1], ref_S[1]).numpy()
    joint = torch.rad2deg((S[4].double() - ref_S[4].double()).abs().amax(-1)).numpy()
    return {f"{prefix}_root_pos_p95_mm": _p95(pos), f"{prefix}_root_rot_p95_deg": _p95(rot),
            f"{prefix}_joint_max_p95_deg": _p95(joint)}


def screen_metrics(ref_peak, ref_body, peak, body, term_height: float = 0.25) -> dict:
    """Clip flags (exam risk > 0.6, train.py:258-259) and peak termination margins against ref_fp32's."""
    _check(ref_peak, peak)
    ref_fail = (ref_peak + ref_body / term_height) > EXAM_FAIL_RISK
    fail = (peak + body / term_height) > EXAM_FAIL_RISK
    finite = bool(torch.isfinite(peak).all() and torch.isfinite(body).all())
    return {
        "screen_flag_agreement": float((ref_fail == fail).double().mean()) if finite else float("nan"),
        "screen_peak_abs_err_p95": _p95((peak.double() - ref_peak.double()).abs().numpy()),
    }


def evaluate(rows: dict, device: dict, bf16: dict, fp32_ref: gates_v2.Ref, bf16_ref: gates_v2.Ref, key: str):
    """The v2 verdict of each row of ``rows`` (name -> type) and their combined verdict."""
    res = []
    for name in rows:
        dv, bv = device.get(name), bf16.get(name)
        dv = None if dv is None or (isinstance(dv, float) and math.isnan(dv)) else dv
        res.append(gates_v2.evaluate(gates_v2.Row(key=f"{key}/{name}", metric=name, device=dv, ref_bf16=bv,
                                                  fp32=fp32_ref, bf16=bf16_ref)))
    return {"verdict": gates_v2.port_verdict(res),
            "rows": [{"key": r.key, "verdict": r.verdict, "type": r.type, "d_device": r.d_device, "e_ref": r.e_ref,
                      "bound": r.bound, "reason": r.reason} for r in res]}
