"""The fixed-schedule screening step (speed row S2) is screen_clips' step on the same slots."""
import torch

from tt_mimicnow import screen, screenstep, synth
from tt_mimicnow.g1 import default_joint_pos_list
from tt_mimicnow.mdp import MDP
from tt_mimicnow.model import Policy, standin_world_model
from tt_mimicnow.motion import MotionStore


def test_step_equals_screen_clips(kin):
    states, lengths, names = synth.library(kin, "dev", families=("stand", "arms"), clips=2, frames=60)
    motion = MotionStore(states, lengths, names, kin=kin)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()))
    torch.manual_seed(1)
    pi = Policy().eval()
    pi.set_symmetric(True)
    wm = standin_world_model(torch.randn(64, 133))
    seen = []
    torch.manual_seed(0)
    screen.screen_clips(motion, mdp, pi, wm, width=4, step_hook=lambda k, f, a, S: seen.append((a, S)) if k < 3
                        else None)
    # screen_clips orders equal-length clips by argsort; rebuild its slot order from its first frames
    n = len(motion.clip_start)
    order = torch.argsort(motion.clip_end - motion.clip_start, descending=True)
    st = screenstep.start_state(motion, mdp, order[:n], motion.clip_start[order[:n]])
    for k in range(3):
        a = screenstep.step(st, motion, mdp, pi, wm)
        assert torch.equal(a, seen[k][0])
        for x, y in zip(st.S, seen[k][1]):
            assert torch.equal(x, y)


def test_s2_slots(kin):
    states, lengths, names = synth.library(kin, "dev", families=("stand",), clips=2, frames=30)
    motion = MotionStore(states, lengths, names, kin=kin)
    c, f = screenstep.s2_slots(motion, 7, clips=2, span=3)
    assert c.tolist() == [0, 1, 0, 1, 0, 1, 0]
    assert (f - motion.clip_start[c]).tolist() == [0, 0, 1, 1, 2, 2, 0]
