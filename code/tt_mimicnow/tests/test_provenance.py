"""evalrun.device_provenance: which device outputs the scorer may score (GATES.md amendment 1)."""

from tt_mimicnow import evalrun

REC = {"inputs_pt_sha256": "a" * 64, "wm_standin_pt_sha256": "b" * 64}
OTHER = {"inputs_pt_sha256": "c" * 64, "wm_standin_pt_sha256": "b" * 64}


def summary(read, file_sha="f" * 64, commit="1234567"):
    return {"commit": commit, "read_sha256": read, "profiles": {"accurate": {"file_sha256": file_sha}}}


def test_meta_hashes_bind_the_output():
    p = evalrun.device_provenance({"commit": "1234567", **REC}, "f" * 64, None, "accurate", REC)
    assert p["source"] == "meta" and p["ok"]
    p = evalrun.device_provenance({"commit": "1234567", **OTHER}, "f" * 64, summary(REC), "accurate", REC)
    assert p["source"] == "meta" and not p["ok"]  # the output's own hashes win over a summary


def test_summary_binds_only_with_the_output_hash():
    meta = {"commit": "1234567"}
    assert evalrun.device_provenance(meta, "f" * 64, summary(REC), "accurate", REC)["ok"]
    assert not evalrun.device_provenance(meta, "f" * 64, summary(OTHER), "accurate", REC)["ok"]
    for s in (summary(REC, file_sha="e" * 64), summary(REC, commit="7654321"), {"commit": "1234567",
              "read_sha256": REC, "profiles": {"accurate": {}}}, None):
        p = evalrun.device_provenance(meta, "f" * 64, s, "accurate", REC)
        assert p["source"] == "unbound" and not p["ok"]


def test_a_named_file_holding_another_runs_output_is_not_that_runs():
    run = summary(REC)
    assert evalrun.output_of_run(run, "accurate", {"commit": "1234567"}, "f" * 64)
    assert not evalrun.output_of_run(run, "accurate", {"commit": "7654321"}, "f" * 64)
    assert not evalrun.output_of_run(run, "accurate", {"commit": "1234567"}, "e" * 64)
    del run["profiles"]["accurate"]["file_sha256"]  # early summaries: the commit is all there is
    assert evalrun.output_of_run(run, "accurate", {"commit": "1234567"}, "e" * 64)
    assert not evalrun.output_of_run(run, "accurate", {"commit": "7654321"}, "e" * 64)
