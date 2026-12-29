"""MimicNow network and interface dimensions, from the upstream code (refs/upstream at the commit in upstream.lock.json).

Every constant cites the upstream line it comes from; tests/test_arch.py checks them against the released checkpoint
and, when refs/upstream is present, against the upstream modules themselves.
"""

from __future__ import annotations

NUM_J = 29  # mimicnow/mdp.py:21
OBS_DIM = 29 + 29 + 3 + 3 + 29 + 6  # mimicnow/mdp.py:19 -> 99
XI_DIM = 33  # mimicnow/mdp.py:20 (friction 1, joint offsets 29, torso CoM offset 3; env.py:68)
INV_DIM = 1 + 6 + 3 + 3 + 29 + 29  # mimicnow/mdp.py:79 -> 71 (height, tilt 6D, body lin/ang vel, q, qd)
STATE_DIM = 71  # mimicnow/mdp.py:18 (flattened p 3, quat 4, v 3, w 3, q 29, qd 29)
STATE_WIDTH = 76  # mimicnow/motion.py:21 (reference frame: p 3, R 9, v 3, w 3, q 29, qd 29)
GOAL_FRAME_DIM = 3 + 6 + 3 + 3 + 29 + 29  # mimicnow/motion.py:84-94 -> 73
GOAL_FRAMES = 10  # mimicnow/config.py:36, checked at config.py:113
HIST = 10  # mimicnow/config.py:37
GOAL_DIM = GOAL_FRAME_DIM * GOAL_FRAMES  # 730 (networks.py:214 reads it back as in_features // 73)
Z_DIM = 32  # mimicnow/networks.py:187
POLICY_HIDDEN = (2048, 1024, 512, 256)  # mimicnow/config.py:34; the encoder uses the same widths (networks.py:192)
DEC_IN = Z_DIM + OBS_DIM * HIST  # mimicnow/networks.py:196 -> 1022
WM_HIDDEN = (2048, 2048, 2048)  # mimicnow/config.py:35
WM_IN = INV_DIM + NUM_J + XI_DIM  # mimicnow/networks.py:85 -> 133
WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J  # mimicnow/networks.py:60 -> 70
CRITIC_EXTRA = 29 + 14 * 3 + 3 + 6 + XI_DIM  # mimicnow/mdp.py:179 -> 113
CRITIC_IN = INV_DIM + CRITIC_EXTRA + GOAL_DIM  # mimicnow/train.py:108 -> 914
CRITIC_HIDDEN = (256, 128)  # mimicnow/networks.py:279

CONTROL_DT = 0.02  # mimicnow/motion.py:19 (50 Hz control)
SIM_SUBSTEPS = 4  # mimicnow/env.py:40 (physics at 200 Hz)
SEMI_IMPLICIT = 0.625  # mimicnow/config.py:47
TERM_HEIGHT, TERM_TILT = 0.25, 0.8  # mimicnow/mdp.py:48-49
ACTION_PRIOR_RHO = 0.25  # mimicnow/config.py:39 (mode reference_pd, config.py:38)
SCREEN_WIDTH = 32768  # mimicnow/wm_screen.py:30
SCREEN_REFILL_EVERY = 8  # mimicnow/wm_screen.py:25
SCREEN_BODY_EVERY = 4  # mimicnow/wm_screen.py:26
EXAM_FAIL_RISK = 0.6  # mimicnow/config.py:79 (a clip fails the world-model exam above this risk)
EXAM_SEGMENT, EXAM_RUNUP = 500, 100  # mimicnow/config.py:80-81


def _mlp_shapes(prefix: str, inp: int, hidden, out: int, layer_norm: bool = False) -> dict:
    """State-dict shapes of networks.mlp (networks.py:12-21): Linear [, LayerNorm], act per hidden layer, then Linear."""
    shapes, d, i = {}, inp, 0
    for h in hidden:
        shapes[f"{prefix}.{i}.weight"], shapes[f"{prefix}.{i}.bias"] = (h, d), (h,)
        i += 1
        if layer_norm:
            shapes[f"{prefix}.{i}.weight"], shapes[f"{prefix}.{i}.bias"] = (h,), (h,)
            i += 1
        i += 1  # the activation has no parameters
        d = h
    shapes[f"{prefix}.{i}.weight"], shapes[f"{prefix}.{i}.bias"] = (out, d), (out,)
    return shapes


def _norm_shapes(prefix: str, dim: int) -> dict:
    return {f"{prefix}.mean": (dim,), f"{prefix}.var": (dim,), f"{prefix}.count": ()}


def policy_state_shapes() -> dict:
    """The state dict of a released checkpoint's ``pi`` (networks.Policy with the reference_pd prior, symmetric)."""
    shapes = {}
    shapes.update(_mlp_shapes("enc", GOAL_DIM, POLICY_HIDDEN, Z_DIM))
    shapes.update(_mlp_shapes("dec", DEC_IN, POLICY_HIDDEN, NUM_J))
    shapes.update(_norm_shapes("obs_norm", OBS_DIM))
    shapes.update(_norm_shapes("goal_norm", GOAL_DIM))
    shapes.update({"prior.default_q": (NUM_J,), "prior.alpha": (NUM_J,), "prior.kd_over_kp": (NUM_J,)})
    shapes["symmetric_policy"] = ()
    return shapes


def world_model_state_shapes() -> dict:
    """The state dict of networks.WorldModel (not in the released checkpoints)."""
    shapes = _mlp_shapes("net", WM_IN, WM_HIDDEN, WM_OUT, layer_norm=True)
    for name, dim in (("in_norm", WM_IN), ("out_norm", WM_OUT), ("inc_norm", WM_OUT)):
        shapes.update(_norm_shapes(name, dim))
    return shapes


def linear_macs(shapes: dict) -> int:
    """Multiply-accumulates of one forward pass through the 2-D weights of ``shapes`` (one sample)."""
    return sum(s[0] * s[1] for k, s in shapes.items() if k.endswith(".weight") and len(s) == 2)


def param_count(shapes: dict, buffers: bool = False) -> int:
    keep = (lambda k: True) if buffers else (lambda k: k.endswith(".weight") or k.endswith(".bias"))
    n = 0
    for k, s in shapes.items():
        if keep(k):
            p = 1
            for x in s:
                p *= x
            n += p
    return n
