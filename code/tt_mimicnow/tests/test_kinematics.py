import pytest
import torch

from tt_mimicnow import g1
from tt_mimicnow.upstream import mjcf_path


def _state(n, gen, kin):
    from tt_mimicnow.rotations import so3_exp
    q = kin.q_lo + (kin.q_hi - kin.q_lo) * torch.rand(n, 29, generator=gen)
    return (torch.randn(n, 3, generator=gen), so3_exp(torch.randn(n, 3, generator=gen)),
            torch.randn(n, 3, generator=gen), torch.randn(n, 3, generator=gen), q, torch.randn(n, 29, generator=gen))


def test_tree(kin):
    assert kin.body_names[0] == "pelvis" and kin.parent[0] == -1
    assert kin.num_bodies == 30  # the pelvis + 29 jointed links
    assert sorted(j for j in kin.joint_idx if j >= 0) == list(range(29))
    assert set(kin.contact_points) == {"left_ankle_roll_link", "right_ankle_roll_link"}
    assert all(v.shape == (4, 3) for v in kin.contact_points.values())


def test_default_pose_stands_near_init_height(kin):
    q = torch.tensor([g1.default_joint_pos_list()])
    pts = kin.foot_points(torch.zeros(1, 3), torch.eye(3)[None], q)
    z0 = g1.FOOT_SPHERE_RADIUS - pts[..., 2].min()
    # the articulation starts at 0.76 m (robot.py:139); with the feet's spheres on the ground the pelvis is near it
    assert 0.70 < float(z0) < 0.82


def test_matches_upstream_with_mujoco(up):
    pytest.importorskip("mujoco")
    if "mujoco" in up.stubbed:
        pytest.skip("MuJoCo stubbed")
    import importlib
    ukin = importlib.import_module("mimicnow.kinematics").G1Kinematics("cpu")
    ours = g1.G1Kinematics(mjcf_path())
    assert ukin.body_names == ours.body_names and ukin.parent == ours.parent and ukin.joint_idx == ours.joint_idx
    for name in ("axes", "off_p", "off_R", "q_lo", "q_hi"):
        assert torch.equal(getattr(ukin, name), getattr(ours, name)), name
    S = _state(64, torch.Generator().manual_seed(0), ours)
    for a, b in zip(ukin.forward(*S, all_bodies=True), ours.forward(*S, all_bodies=True)):
        assert torch.equal(a, b)
