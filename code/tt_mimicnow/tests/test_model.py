import torch

from tt_mimicnow import arch
from tt_mimicnow.mdp import evaluator_xi, normalize_xi
from tt_mimicnow.mirror import Mirror
from tt_mimicnow.model import Policy, WorldModel, standin_world_model
from tt_mimicnow.rotations import so3_exp
from tt_mimicnow.weights import policy_from_checkpoint


def _inputs(n, g):
    return torch.randn(n, 10, arch.OBS_DIM, generator=g), torch.randn(n, arch.GOAL_DIM, generator=g)


def _upstream_policy(up, sd):
    pi = up.networks.Policy(arch.OBS_DIM, arch.GOAL_DIM, hist=10, hidden=arch.POLICY_HIDDEN, encoder_hidden=None,
                            action_prior="reference_pd", action_prior_rho=0.25)
    pi.load_state_dict(sd)
    return pi.eval()


def _random_policy_sd(seed=0):
    torch.manual_seed(seed)
    pi = Policy()
    sd = pi.state_dict()
    g = torch.Generator().manual_seed(seed)
    for k in ("obs_norm", "goal_norm"):
        sd[f"{k}.mean"] = torch.randn(sd[f"{k}.mean"].shape, generator=g)
        sd[f"{k}.var"] = torch.rand(sd[f"{k}.var"].shape, generator=g) + 0.1
    sd["symmetric_policy"] = torch.ones(())
    return sd


def test_policy_equals_upstream_random_weights(up):
    sd = _random_policy_sd()
    ours = Policy()
    ours.load_state_dict(sd)
    theirs = _upstream_policy(up, sd)
    o, g = _inputs(37, torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(ours(o, g), theirs(o, g))


def test_policy_equals_upstream_released(up, ckpt0):
    ours = policy_from_checkpoint(ckpt0)
    theirs = _upstream_policy(up, ckpt0["pi"])
    o, g = _inputs(64, torch.Generator().manual_seed(2))
    with torch.no_grad():
        a = ours(o, g)
        assert torch.equal(a, theirs(o, g))
        assert torch.equal(ours(o[:1], g[:1]), theirs(o[:1], g[:1]))  # batch 1, as the closed-loop demo calls it
    assert a.shape == (64, 29) and torch.isfinite(a).all()


def test_policy_is_reflection_equivariant(ckpt0):
    pi = policy_from_checkpoint(ckpt0)
    m = Mirror(10)
    o, g = _inputs(16, torch.Generator().manual_seed(3))
    with torch.no_grad():
        a = pi(o, g)
        am = pi(o[..., m.obs_perm] * m.obs_sign, g[..., m.goal_perm] * m.goal_sign)
    assert torch.allclose(am, a[..., m.act_perm] * m.act_sign, atol=1e-5)


def test_mirror_maps_are_involutions():
    m = Mirror(10)
    for perm, sign in ((m.obs_perm, m.obs_sign), (m.goal_perm, m.goal_sign), (m.act_perm, m.act_sign)):
        assert torch.equal(perm[perm], torch.arange(len(perm)))
        assert torch.equal(sign[perm] * sign, torch.ones(len(perm)))


def test_mirror_maps_equal_upstream(up):
    a, b = Mirror(10), up.symmetry.Mirror(10, "cpu")
    for name in ("obs_perm", "obs_sign", "goal_perm", "goal_sign", "act_perm", "act_sign"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def _state(n, g):
    q = torch.randn(n, 29, generator=g) * 0.3
    return (torch.randn(n, 3, generator=g), so3_exp(torch.randn(n, 3, generator=g) * 0.3),
            torch.randn(n, 3, generator=g), torch.randn(n, 3, generator=g), q, torch.randn(n, 29, generator=g))


def test_standin_world_model_equals_upstream(up):
    g = torch.Generator().manual_seed(4)
    calib = torch.randn(500, arch.WM_IN, generator=g) * 2 + 1
    ours = standin_world_model(calib)
    theirs = standin_world_model(calib, module=up.networks.WorldModel)
    sd_o, sd_t = ours.state_dict(), theirs.state_dict()
    assert sd_o.keys() == sd_t.keys() and all(torch.equal(sd_o[k], sd_t[k]) for k in sd_o)
    assert sd_o["net.9.weight"].abs().sum() > 0  # the last layer was re-drawn, not left at zero
    S = _state(33, g)
    a = torch.randn(33, 29, generator=g)
    xn = normalize_xi(evaluator_xi(33))
    with torch.no_grad():
        for x, y in zip(ours.step(S, a, xn), theirs.step(S, a, xn)):
            assert torch.equal(x, y)


def test_world_model_state_shapes():
    assert {k: tuple(v.shape) for k, v in WorldModel().state_dict().items()} == arch.world_model_state_shapes()
