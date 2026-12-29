"""code/scripts/device_run.py run for real on a fake card: a later or concurrent run never changes what an earlier run
wrote, and an interrupted run is kept."""
import contextlib
import hashlib
import itertools
import json
import runpy
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import tt_mimicnow._vendor.tt_med_common as common
from tt_mimicnow import evalrun, upstream, weights
from tt_mimicnow._vendor.tt_med_common import refmanifest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "device_run.py"


class FakeCard:
    """The device modules device_run.py imports. Every policy it builds answers with its own value, so a rewritten
    output file has other bytes. ``on_policy(profile)`` runs as each profile starts."""

    def __init__(self, monkeypatch, tmp_path):
        self.on_policy = lambda prof: None
        values = itertools.count(1)
        card = self

        class Policy:
            def __init__(self, device, pi, prof):
                card.on_policy(prof)
                self.value, self.enc, self.dec = float(next(values)), [], []

            def __call__(self, obs, goal):
                return torch.full((len(obs), 2), self.value)

            traced = __call__

            def capture(self, batch):
                pass

            def release(self):
                pass

        class WorldModelNet:
            def __init__(self, device, net, prof):
                self.lin, self.ln = [], []

            def __call__(self, x):
                return torch.zeros(len(x), 2)

        ttnn = types.ModuleType("ttnn")
        ttnn.__file__ = str(tmp_path / "tt-metal/ttnn/ttnn/__init__.py")
        ttnn.deallocate = lambda t: None
        nets = types.ModuleType("tt_mimicnow.tt.nets")
        nets.TRACE_REGION, nets.DevicePolicy, nets.DeviceWorldModelNet = 0, Policy, WorldModelNet
        dev = types.ModuleType("tt_mimicnow._vendor.tt_med_common.device")
        dev.resolve_dispatch = lambda: "fake"
        dev.open_p150 = lambda **kw: contextlib.nullcontext()
        for mod in (ttnn, nets, dev):
            monkeypatch.setitem(sys.modules, mod.__name__, mod)
        monkeypatch.setattr(common, "device", dev, raising=False)
        monkeypatch.setattr(weights, "load_checkpoint", lambda *a, **kw: {})
        monkeypatch.setattr(weights, "policy_from_checkpoint", lambda ck: None)
        monkeypatch.setattr(upstream, "load", lambda **kw: types.SimpleNamespace(
            networks=types.SimpleNamespace(WorldModel=None)))
        monkeypatch.setattr(evalrun, "host_world_model",
                            lambda module, state: types.SimpleNamespace(in_norm=lambda r: r, net=None))


def git_commit(repo):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                    "commit", "-q", "--allow-empty", "--no-verify", "-m", "c"], check=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    cache = repo / "eval/cache/dev"
    cache.mkdir(parents=True)
    torch.save({"obs_hist": torch.zeros(3, 4), "goal": torch.zeros(3, 4)}, cache / "inputs.pt")
    torch.save({"wm_state": {}}, cache / "wm_standin.pt")
    torch.save({"raw": torch.zeros(3, 4)}, cache / "ref_fp32_wm_standin.pt")
    record = repo / evalrun.EVIDENCE / "refs/inputs_dev.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({k: refmanifest.file_sha256(cache / f"{k.split('_pt_')[0]}.pt")
                                  for k in evalrun.INPUT_HASH_KEYS}))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git_commit(repo)
    return repo


@pytest.fixture
def card(monkeypatch, tmp_path):
    return FakeCard(monkeypatch, tmp_path)


@pytest.fixture
def device_run(repo, card, monkeypatch):
    def run():
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(repo / "code"), "--split", "dev"])
        monkeypatch.setattr(sys, "path", list(sys.path))
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return run


def outputs(repo):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in repo.rglob("device_*.pt")}


def test_a_second_run_started_during_the_first_is_refused_and_changes_nothing(repo, card, device_run):
    def start_second(prof):
        if prof != "fast":  # the first run has written its accurate output and no summary yet
            return
        card.on_policy = lambda prof: None
        before = outputs(repo)
        assert len(before) == 1
        with pytest.raises(SystemExit) as refused:
            device_run()
        assert refused.value.code and outputs(repo) == before

    card.on_policy = start_second
    device_run()
    assert len(outputs(repo)) == 2
    summary, = (repo / evalrun.EVIDENCE / "m1/dev_runs").glob("*.json")
    for rec in json.loads(summary.read_text())["profiles"].values():
        assert outputs(repo)[repo / rec["file"]] == rec["file_sha256"]


def test_an_interrupted_run_is_kept_and_not_redone(repo, card, device_run):
    def hang(prof):
        if prof == "fast":
            raise RuntimeError("card hung")

    card.on_policy = hang
    with pytest.raises(RuntimeError):
        device_run()
    partial = outputs(repo)
    assert len(partial) == 1
    card.on_policy = lambda prof: None
    with pytest.raises(SystemExit) as refused:
        device_run()
    assert refused.value.code and outputs(repo) == partial


def test_a_run_at_a_new_commit_leaves_the_earlier_outputs(repo, device_run):
    device_run()
    first = outputs(repo)
    git_commit(repo)
    device_run()
    assert len(outputs(repo)) == 4 and first.items() <= outputs(repo).items()
