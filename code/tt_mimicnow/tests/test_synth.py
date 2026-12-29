import numpy as np
import pytest
import torch

from tt_mimicnow import synth
from tt_mimicnow.arch import CONTROL_DT
from tt_mimicnow.g1 import FOOT_SPHERE_RADIUS


@pytest.fixture(scope="module")
def gate(kin):
    return synth.library(kin, "gate")


def test_shapes_and_names(gate):
    states, lengths, names = gate
    assert states.shape == (64 * 400, 76) and states.dtype == np.float32
    assert lengths == [400] * 64 and len(set(names)) == 64 and names[0] == "syn1_gate_stand_00"
    assert np.isfinite(states).all()


def test_deterministic_and_splits_differ(kin):
    a = synth.make_clip(kin, "squat_arms", "gate", 3)
    assert np.array_equal(a, synth.make_clip(kin, "squat_arms", "gate", 3))
    assert not np.array_equal(a, synth.make_clip(kin, "squat_arms", "dev", 3))


@pytest.mark.parametrize("family", synth.FAMILIES)
def test_feet_on_ground_and_limits(kin, family):
    x = synth.make_clip(kin, family, "gate", 0).astype(np.float64)
    p, R, q = x[:, :3], x[:, 3:12].reshape(-1, 3, 3), x[:, 18:47]
    pts = synth.kin_foot_points(kin, p, R, q)
    assert np.allclose(pts[..., 2].min(-1), FOOT_SPHERE_RADIUS, atol=1e-6)  # lowest sphere touches z = 0
    if family != "turn":
        c = pts[..., :2].mean(-2)
        assert np.abs(c - c[0]).max() < 1e-5  # feet do not slide
    lo, hi = kin.q_lo.double().numpy(), kin.q_hi.double().numpy()
    assert (q >= lo - 1e-6).all() and (q <= hi + 1e-6).all()
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-6)


def test_velocities_are_central_differences(kin):
    x = synth.make_clip(kin, "squat", "gate", 1).astype(np.float64)
    q, qd, p, v = x[:, 18:47], x[:, 47:76], x[:, :3], x[:, 12:15]
    assert np.allclose(qd[1:-1], (q[2:] - q[:-2]) / (2 * CONTROL_DT), atol=1e-4)
    assert np.allclose(v[1:-1], (p[2:] - p[:-2]) / (2 * CONTROL_DT), atol=1e-4)


def test_turn_angular_velocity(kin):
    x = synth.make_clip(kin, "turn", "gate", 0).astype(np.float64)
    w = x[:, 15:18]
    assert np.abs(w[:, :2]).max() < 1e-6 and 0.2 <= np.abs(w[-1, 2]) <= 0.8


def test_gate_frames_and_inputs(kin, gate):
    from tt_mimicnow.g1 import default_joint_pos_list
    from tt_mimicnow.mdp import MDP
    from tt_mimicnow.model import ReferenceActionPrior
    from tt_mimicnow.motion import MotionStore
    motion = MotionStore(*gate, kin=kin)
    fr = synth.gate_frames(motion)
    assert len(fr) == 64 * 49 and int(fr[0]) == 9 and int(fr[48]) == 9 + 48 * 8
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()))
    o, g, S = synth.reference_inputs(motion, mdp, kin, ReferenceActionPrior(), fr[:100])
    assert o.shape == (100, 10, 99) and g.shape == (100, 730) and S[1].shape == (100, 3, 3)
    assert torch.isfinite(o).all() and torch.isfinite(g).all()
