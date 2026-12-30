"""The reference runs of GATES.md sections 4.1 and 4.2 on a few dev inputs (no gate-split output is made here)."""
import pytest
import torch

from tt_mimicnow import evalrun, upstream
from tt_mimicnow.weights import policy_from_checkpoint


def test_reference_runs_on_dev(up, ckpt0):
    sp = evalrun.load_split("dev", limit=32)
    pi = evalrun.upstream_policy(up, ckpt0)
    a32 = evalrun.policy_actions(pi, sp.obs_hist, sp.goal, "fp32")
    with torch.no_grad():
        assert torch.equal(a32, policy_from_checkpoint(ckpt0)(sp.obs_hist, sp.goal))
    a16 = evalrun.policy_actions(pi, sp.obs_hist, sp.goal, "bf16")
    assert a16.dtype == torch.float32 and torch.isfinite(a16).all() and not torch.equal(a16, a32)
    raw = evalrun.wm_raw_inputs(sp.S, a32)
    assert raw.shape == (32, 133)
    wm = evalrun.standin(up, raw)
    y32, y16 = evalrun.wm_outputs(wm, raw, "fp32"), evalrun.wm_outputs(wm, raw, "bf16")
    assert y32.shape == y16.shape == (32, 70) and torch.isfinite(y16).all() and not torch.equal(y16, y32)


@pytest.mark.skipif(not upstream.mjcf_path().is_file(),
                    reason="refs/upstream not present (the MJCF comes from it); run dev/fetch_upstream.sh")
def test_input_record(tmp_path):
    sp = evalrun.load_split("dev", limit=8)
    torch.save({"x": 1}, tmp_path / "inputs.pt")
    torch.save({"y": 2}, tmp_path / "wm_standin.pt")
    rec = evalrun.input_record(sp, tmp_path, "abc1234", {"numpy": "n", "torch": "t"})
    assert rec["inputs"] == 8 and rec["synthetic_motions"] == "SYN-v1"
    assert all(len(rec[k]) == 64 for k in rec if k.endswith("sha256"))
