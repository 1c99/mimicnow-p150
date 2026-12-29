import torch

from tt_mimicnow import rotations as rot


def _rand_R(n, g):
    return rot.so3_exp(torch.randn(n, 3, generator=g) * 1.5)


def test_exp_log_roundtrip():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(256, 3, generator=g)
    v = v / v.norm(dim=-1, keepdim=True) * torch.rand(256, 1, generator=g) * 3.0  # angles below pi
    assert torch.allclose(rot.so3_log(rot.so3_exp(v)), v, atol=2e-5)


def test_rotation_properties():
    g = torch.Generator().manual_seed(1)
    R = _rand_R(128, g)
    eye = torch.eye(3).expand(128, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    H = rot.yaw_mat(R)
    assert torch.allclose(H @ H.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(H[..., 2, :2], torch.zeros(128, 2)) and torch.allclose(H[..., 2, 2], torch.ones(128))
    assert torch.allclose(rot.quat_to_mat(rot.mat_to_quat(R)), R, atol=1e-5)


def test_geodesic_deg():
    v = torch.tensor([[0.0, 0.0, 0.1], [0.3, 0.0, 0.0]])
    R = rot.so3_exp(v)
    d = rot.geodesic_deg(R, torch.eye(3).expand(2, 3, 3))
    assert torch.allclose(d, torch.rad2deg(v.norm(dim=-1)).double(), atol=1e-4)


def test_bitwise_equal_to_upstream(up):
    u = up.rotations
    g = torch.Generator().manual_seed(2)
    v = torch.randn(512, 3, generator=g)
    R = rot.so3_exp(v)
    q = torch.randn(512, 4, generator=g)
    ax = torch.nn.functional.normalize(torch.randn(3, generator=g), dim=0)
    ang = torch.randn(512, generator=g)
    for ours, theirs, args in (
        (rot.so3_exp, u.so3_exp, (v,)), (rot.so3_log, u.so3_log, (R,)), (rot.quat_to_mat, u.quat_to_mat, (q,)),
        (rot.mat_to_quat, u.mat_to_quat, (R,)), (rot.yaw_mat, u.yaw_mat, (R,)), (rot.mat_to_6d, u.mat_to_6d, (R,)),
        (rot.skew, u.skew, (v,)), (rot.rot_angle_sq, u.rot_angle_sq, (R, R.flip(0))),
        (rot.axis_angle_to_mat, u.axis_angle_to_mat, (ax, ang)),
    ):
        assert torch.equal(ours(*args), theirs(*args)), ours.__name__
