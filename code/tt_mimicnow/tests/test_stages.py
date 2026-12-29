"""The padded host graphs that the device code mirrors give the host model's outputs (fp32 summation order aside)."""
import torch

from tt_mimicnow import arch, profiles, stages
from tt_mimicnow.model import WorldModel
from tt_mimicnow.weights import policy_from_checkpoint


def test_profiles_follow_gates_md():
    a, f = profiles.PROFILES["accurate"], profiles.PROFILES["fast"]
    assert (a.fidelity, a.act, a.weight) == ("HiFi4", "float32", "bfloat16")
    assert (f.fidelity, f.act, f.weight) == ("HiFi2", "bfloat16", "bfloat16")
    assert set(profiles.PROFILES) == {"accurate", "fast"}


def test_policy_padded_graph_matches_host_policy(ckpt0):
    pi = policy_from_checkpoint(ckpt0)
    g = torch.Generator().manual_seed(3)
    obs, goal = torch.randn(5, 10, arch.OBS_DIM, generator=g), torch.randn(5, arch.GOAL_DIM, generator=g)
    lay = stages.policy_layers(pi)
    gr, orow, g2 = stages.policy_host_rows(pi, obs, goal)
    assert gr.shape == (32, 736) and orow.shape == (32, 992) and g2.shape == (10, stages.PRIOR_COLS)
    assert torch.count_nonzero(gr[10:]) == 0 and torch.count_nonzero(gr[:, 730:]) == 0
    st = {}
    res = stages.policy_graph_host(lay, gr, orow, st)
    assert res.shape == (32, 32) and torch.count_nonzero(res[:10, 29:]) == 0
    assert st["enc4"].shape == (32, 32) and st["dec0"].shape == (32, 2048)
    a = stages.policy_finish(pi, res, g2)
    with torch.no_grad():
        ref = pi(obs, goal)
    assert a.shape == (5, 29)
    torch.testing.assert_close(a, ref, rtol=0, atol=2e-5)


def test_wm_padded_graph_matches_host_net():
    torch.manual_seed(0)
    wm = WorldModel()
    wm.net[-1].reset_parameters()
    for m in (wm.net[1], wm.net[4], wm.net[7]):  # non-trivial affine parameters
        m.weight.data.uniform_(0.5, 1.5)
        m.bias.data.uniform_(-0.1, 0.1)
    x = torch.randn(7, arch.WM_IN)
    lay = stages.wm_layers(wm.net)
    xp = stages.pad_rows(x, 32, 160)
    y = stages.wm_graph_host(lay, xp)
    assert y.shape == (32, 96)
    with torch.no_grad():
        ref = wm.net(x)
    torch.testing.assert_close(y[:7, :arch.WM_OUT], ref, rtol=0, atol=2e-5)
    assert torch.count_nonzero(y[:7, arch.WM_OUT:]) == 0


def test_fast_host_rows_are_bit_identical(ckpt0):
    pi = policy_from_checkpoint(ckpt0)
    g = torch.Generator().manual_seed(5)
    bufs = {}
    for n in (1, 5, 16, 33):
        obs = torch.randn(n, 10, arch.OBS_DIM, generator=g) * 3
        goal = torch.randn(n, arch.GOAL_DIM, generator=g) * 3
        gr0, or0, g20 = stages.policy_host_rows_ref(pi, obs, goal)
        for b in (None, bufs, bufs):
            gr, orow, g2 = stages.policy_host_rows(pi, obs, goal, b)
            assert torch.equal(gr, gr0) and torch.equal(orow, or0)
            assert torch.equal(g2, g20[:, :stages.PRIOR_COLS])
        res = torch.randn(gr.shape[0], 32, generator=g)
        assert torch.equal(stages.policy_finish(pi, res, g2), stages.policy_finish(pi, res, g20))
