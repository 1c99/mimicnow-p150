"""Shared fixtures. Tests that need the upstream tree (refs/upstream, git-ignored) or a released checkpoint skip
when it is absent; dev/fetch_upstream.sh fetches the pinned commit."""
import pytest
import torch

from tt_mimicnow import upstream


@pytest.fixture(scope="session")
def up():
    if not upstream.available():
        pytest.skip("refs/upstream not present")
    return upstream.load()


@pytest.fixture(scope="session")
def kin():
    if not upstream.mjcf_path().is_file():
        pytest.skip("refs/upstream not present (the MJCF comes from it)")
    from tt_mimicnow.g1 import G1Kinematics
    return G1Kinematics(upstream.mjcf_path())


@pytest.fixture(scope="session")
def ckpt0():
    p = upstream.checkpoint_path(0)
    if not p.is_file():
        pytest.skip("released checkpoint not present")
    from tt_mimicnow.weights import load_checkpoint
    return load_checkpoint(p, verify_seed=0)


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(4)
