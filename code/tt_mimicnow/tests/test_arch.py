import json

import pytest

from tt_mimicnow import arch
from tt_mimicnow.upstream import LOCK


def test_dimensions():
    assert (arch.OBS_DIM, arch.INV_DIM, arch.GOAL_DIM, arch.DEC_IN, arch.WM_IN, arch.WM_OUT, arch.CRITIC_IN) == (
        99, 71, 730, 1022, 133, 70, 914)


def test_policy_counts():
    s = arch.policy_state_shapes()
    assert arch.param_count(s) == 9_116_477  # weights + biases of enc and dec
    assert arch.param_count(s, buffers=True) == 9_118_225  # + normalizers, prior buffers, the symmetric flag
    assert arch.linear_macs(s) == 9_108_736  # one pass; the symmetric policy runs two per action


def test_world_model_counts():
    s = arch.world_model_state_shapes()
    assert arch.param_count(s) == 8_822_854
    assert arch.linear_macs(s) == 8_804_352


def test_checkpoint_matches_expected_shapes(ckpt0):
    sd = ckpt0["pi"]
    assert {k: tuple(v.shape) for k, v in sd.items()} == arch.policy_state_shapes()
    assert sum(v.numel() for v in sd.values()) == 9_118_225
    assert ckpt0["checkpoint_type"] == "evaluation" and ckpt0["policy_source"].startswith("ema")
    assert not any(k.startswith(("wm", "net.", "critic")) for k in ckpt0), "a world model in the checkpoint?"


def test_args_restate_constants(ckpt0):
    a = ckpt0["args"]
    assert a["wm_hidden"] == list(arch.WM_HIDDEN) and a["policy_hidden"] == list(arch.POLICY_HIDDEN)
    assert (a["hist"], a["goal_frames"], a["horizon"]) == (arch.HIST, arch.GOAL_FRAMES, 32)
    assert a["wm_semi_implicit"] == arch.SEMI_IMPLICIT and a["certify_wm_exam"] == arch.EXAM_FAIL_RISK
    assert (a["certify_screen_segment"], a["certify_screen_runup"]) == (arch.EXAM_SEGMENT, arch.EXAM_RUNUP)


def test_upstream_constants(up):
    from tt_mimicnow.g1 import G1_JOINT_NAMES, TRACKED_BODIES, default_joint_pos_list
    assert (up.mdp.OBS_DIM, up.mdp.INV_DIM, up.mdp.XI_DIM, up.mdp.NUM_J) == (99, 71, 33, 29)
    assert up.networks.WM_OUT == arch.WM_OUT
    assert up.mdp.CRITIC_EXTRA == arch.CRITIC_EXTRA
    assert up.robot.G1_JOINT_NAMES == G1_JOINT_NAMES and up.robot.TRACKED_BODIES == TRACKED_BODIES
    assert up.robot.default_joint_pos_list() == default_joint_pos_list()
    assert (up.wm_screen.REFILL_EVERY, up.wm_screen.BODY_EVERY) == (8, 4)


@pytest.mark.parametrize("seed", range(10))
def test_lock_lists_every_checkpoint(seed):
    ck = json.loads(LOCK.read_text())["checkpoints"][f"mimicnow_seed{seed}.pt"]
    assert ck["bytes"] == 36_485_893 and len(ck["sha256"]) == 64
