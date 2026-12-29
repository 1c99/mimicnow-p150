import json
import re
from pathlib import Path

import pytest
import torch

from tt_mimicnow import gate
from tt_mimicnow._vendor.tt_med_common import gates_v2

DOCS = Path(__file__).resolve().parents[3] / "docs"


def test_constants_follow_v2():
    assert gate.K == gates_v2.K == 1.5
    for kind, floor in gate.FLOORS.items():
        assert gates_v2.FLOORS[kind] == floor


@pytest.mark.parametrize("name", sorted(gate.ALL_ROWS))
def test_row_names_resolve_to_their_types(name):
    assert gates_v2.metric_type(name) == gate.ALL_ROWS[name]


def test_gates_md_lists_every_row_with_its_type():
    text = (DOCS / "GATES.md").read_text()
    table = dict(re.findall(r"^\| `([a-z0-9_]+)` \| [^|]+ \| ([a-z_]+) \|", text, flags=re.M))
    assert table == gate.ALL_ROWS
    block = json.loads(re.search(r"```json\n(.*?)\n```", text, flags=re.S).group(1))
    assert block["K"] == gate.K and block["floors"] == gate.FLOORS
    assert block["exam_fail_risk"] == gate.EXAM_FAIL_RISK and block["rollout_k"] == gate.ROLLOUT_K
    assert block["rollout_start_stride"] == gate.ROLLOUT_START_STRIDE
    assert block["profiles"] == list(gate.PROFILES) and block["default_profile"] == gate.DEFAULT_PROFILE
    from tt_mimicnow import synth
    from tt_mimicnow.model import STANDIN_SEED
    assert block["synthetic_motions"] == {"version": synth.VERSION, "families": list(synth.FAMILIES),
                                          "clips_per_family": synth.CLIPS_PER_FAMILY, "frames": synth.FRAMES,
                                          "split_seed": synth.SPLIT_SEED}
    assert block["standin_seed"] == STANDIN_SEED


def test_metrics_on_known_values():
    ref = torch.zeros(4, 29)
    ref[:, 0] = torch.arange(4.0)
    ref[:, 1] = 1.0
    m = gate.policy_metrics(ref, ref.clone(), torch.ones(29))
    assert m["policy_action_nrmse"] == 0 and m["policy_action_pcc_min"] == pytest.approx(1.0)
    assert m["policy_target_p95_deg"] == 0
    x = ref.clone()
    x[:, 0] += 0.01
    m = gate.policy_metrics(ref, x, torch.full((29,), 0.5))
    assert m["policy_target_p95_deg"] == pytest.approx(torch.rad2deg(torch.tensor(0.005)).item(), rel=1e-6)


def test_screen_metrics():
    rp, rb = torch.tensor([0.1, 0.5, 1.0, 0.2]), torch.tensor([0.0, 0.05, 0.0, 0.2])
    m = gate.screen_metrics(rp, rb, rp.clone(), rb.clone())
    assert m["screen_flag_agreement"] == 1.0 and m["screen_peak_abs_err_p95"] == 0.0
    m = gate.screen_metrics(rp, rb, rp + torch.tensor([0.55, 0.0, 0.0, 0.0]), rb)  # clip 0 crosses 0.6
    assert m["screen_flag_agreement"] == 0.75


def test_evaluate_rule():
    ok = gates_v2.Ref("ok", "a" * 64)
    ok2 = gates_v2.Ref("ok", "b" * 64)
    out = gate.evaluate(gate.POLICY_ROWS, {"policy_action_nrmse": 0.004, "policy_action_nrmse_p95": 0.016,
                                           "policy_action_pcc_min": 0.99999, "policy_target_p95_deg": 0.5},
                        {"policy_action_nrmse": 0.002, "policy_action_nrmse_p95": 0.01,
                         "policy_action_pcc_min": 0.99999, "policy_target_p95_deg": 0.2}, ok, ok2, "accurate/b1")
    v = {r["key"].split("/")[-1]: r["verdict"] for r in out["rows"]}
    assert v == {"policy_action_nrmse": "PASS", "policy_action_nrmse_p95": "PASS", "policy_action_pcc_min": "PASS",
                 "policy_target_p95_deg": "FAIL"}  # 0.5 > 1.5 * 0.2 + 0.1
    assert out["verdict"] == "FAIL"
    nd = gate.evaluate(gate.SCREEN_ROWS, {}, {}, gates_v2.Ref("not_computable", reason="no trained WM"), ok2, "x")
    assert nd["verdict"] == "NO-DATA"
