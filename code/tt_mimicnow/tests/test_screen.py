"""The screening loop against upstream wm_screen.screen_clips on a small SYN-v1 library."""
import pytest
import torch

from tt_mimicnow import synth
from tt_mimicnow.g1 import default_joint_pos_list
from tt_mimicnow.mdp import MDP
from tt_mimicnow.model import ReferenceActionPrior, bf16_net, standin_world_model
from tt_mimicnow.motion import MotionStore
from tt_mimicnow.screen import exam_risk, screen_clips
from tt_mimicnow.weights import policy_from_checkpoint


@pytest.fixture(scope="module")
def setup(kin, ckpt0):
    states, lengths, names = synth.library(kin, "dev", families=("stand", "squat", "turn"), clips=2, frames=120)
    motion = MotionStore(states, lengths, names, kin=kin)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()))
    pi = policy_from_checkpoint(ckpt0)
    fr = synth.gate_frames(motion)
    o, g, S = synth.reference_inputs(motion, mdp, kin, ReferenceActionPrior(), fr)
    with torch.no_grad():
        a = pi(o, g)
    from tt_mimicnow.mdp import evaluator_xi, normalize_xi
    from tt_mimicnow.model import WorldModel
    calib = WorldModel().inputs(S, a, normalize_xi(evaluator_xi(len(fr))))
    return motion, mdp, pi, calib


def test_screen_runs_and_scores(setup):
    motion, mdp, pi, calib = setup
    wm = standin_world_model(calib)
    body = torch.zeros(len(motion.clip_start))
    peak, steps = screen_clips(motion, mdp, pi, wm, width=4, body_peak=body)
    assert peak.shape == (6,) and steps > 0 and (peak >= 0).all() and (peak <= 1).all()
    assert torch.isfinite(exam_risk(peak, body)).all()


def test_equals_upstream_screen(setup, up):
    """With upstream's own choices (bf16 network copy, policy outside autocast on the CPU) both loops agree."""
    motion, mdp, pi, calib = setup
    wm_ours = standin_world_model(calib)
    wm_up = standin_world_model(calib, module=up.networks.WorldModel)
    umdp = up.mdp.MDP(mdp.kin, motion, mdp.default_q)  # upstream MDP on this port's kinematics and motion store
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.autocast('cuda') without CUDA warns and is disabled
        body_u = torch.zeros(len(motion.clip_start))
        ref_peak, ref_steps = up.wm_screen.screen_clips(motion, umdp, pi, wm_up, 10, 10, width=4, body_peak=body_u)
    body = torch.zeros(len(motion.clip_start))
    peak, steps = screen_clips(motion, mdp, pi, wm_ours, wm_net=bf16_net(wm_ours.net), width=4, body_peak=body)
    assert steps == ref_steps
    assert torch.equal(peak, ref_peak) and torch.equal(body, body_u)
