"""Host side of the docs/GATES.md runs: inputs of a split, and the CPU reference runs built from upstream modules.

The references use upstream's own ``Policy`` and ``WorldModel`` classes (imported through ``upstream.py``); the
device runs reuse the same inputs. Sections 4.1 and 4.2 are implemented here; 4.3 to 4.5 wait for W* (GATES.md
section 1).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from . import arch, synth, upstream
from .g1 import G1Kinematics, default_joint_pos_list
from .mdp import MDP, evaluator_xi, invariant_features, normalize_xi
from .model import ReferenceActionPrior, bf16_net, standin_world_model
from .motion import MotionStore


@dataclass
class Split:
    name: str
    kin: G1Kinematics
    motion: MotionStore
    mdp: MDP
    frames: torch.Tensor
    obs_hist: torch.Tensor
    goal: torch.Tensor
    S: tuple


def load_split(name: str, limit: int | None = None) -> Split:
    """SYN-v1 split ``name`` and its per-call inputs (GATES.md section 2). ``limit`` (smoke runs only) keeps the
    first inputs."""
    kin = G1Kinematics(upstream.mjcf_path())
    motion = MotionStore(*synth.library(kin, name), kin=kin)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list()))
    frames = synth.gate_frames(motion)
    if limit:
        frames = frames[:limit]
    o, g, S = synth.reference_inputs(motion, mdp, kin, ReferenceActionPrior(arch.ACTION_PRIOR_RHO), frames)
    return Split(name, kin, motion, mdp, frames, o, g, S)


def upstream_policy(up, ck: dict):
    pi = up.networks.Policy(arch.OBS_DIM, arch.GOAL_DIM, hist=arch.HIST, hidden=arch.POLICY_HIDDEN,
                            encoder_hidden=ck["architecture"].get("encoder_hidden"),
                            action_prior=ck["architecture"]["action_prior"],
                            action_prior_rho=ck["architecture"]["action_prior_rho"])
    pi.load_state_dict(ck["pi"])
    if not pi.symmetric:
        raise ValueError("expected the symmetric policy")
    return pi.eval().requires_grad_(False)


@torch.no_grad()
def policy_actions(pi, obs_hist, goal, role: str) -> torch.Tensor:
    """ref_fp32: the upstream policy in fp32. ref_bf16: ``pi.to(torch.bfloat16)`` on bf16 inputs (GATES.md 3)."""
    if role == "fp32":
        return pi(obs_hist, goal).float()
    if role == "bf16":
        p16 = copy.deepcopy(pi).to(torch.bfloat16)
        return p16(obs_hist.to(torch.bfloat16), goal.to(torch.bfloat16)).float()
    raise ValueError(role)


def wm_raw_inputs(S, a) -> torch.Tensor:
    """The world model's 133 raw inputs for state S, action a and the evaluator's context (networks.py:124-125)."""
    return torch.cat((invariant_features(S), a, normalize_xi(evaluator_xi(a.shape[0]))), -1)


def standin(up, calib_raw: torch.Tensor):
    """WM-STANDIN-v1 built on upstream's WorldModel class (GATES.md section 1)."""
    return standin_world_model(calib_raw, module=up.networks.WorldModel)


@torch.no_grad()
def wm_outputs(wm, raw: torch.Tensor, role: str) -> torch.Tensor:
    """Network outputs y on the fp32-normalized inputs: fp32 network, or upstream's screen bf16 copy."""
    x = wm.in_norm(raw)
    if role == "fp32":
        return wm.net(x).float()
    if role == "bf16":
        return bf16_net(wm.net)(x)
    raise ValueError(role)


def input_record(sp: Split, cache, commit: str, host: dict) -> dict:
    """What GATES.md amendment 1 records about a split's saved inputs and stand-in weights."""
    from pathlib import Path

    from ._vendor.tt_med_common import refmanifest
    cache = Path(cache)
    return {"split": sp.name, "commit": commit, "synthetic_motions": synth.VERSION,
            "inputs_pt_sha256": refmanifest.file_sha256(cache / "inputs.pt"),
            "wm_standin_pt_sha256": refmanifest.file_sha256(cache / "wm_standin.pt"),
            "states_tensor_sha256": refmanifest.tensor_sha256(sp.motion.states),
            "obs_hist_tensor_sha256": refmanifest.tensor_sha256(sp.obs_hist),
            "goal_tensor_sha256": refmanifest.tensor_sha256(sp.goal),
            "inputs": int(len(sp.frames)), "numpy": host["numpy"], "torch": host["torch"]}


# --- files of a split (GATES.md amendment 1) and the device runs ------------------------------------------------------
EVIDENCE = "/".join(("packaging/evidence/p150", "wavefive-r7-9700x"))


def cache_dir(repo, split: str):
    from pathlib import Path
    return Path(repo) / "eval/cache" / split


def reserve_run(out_root, run_id: str):
    """The output directory of one device run, ``<out_root>/runs/<run_id>``, created exclusively before the run writes
    anything. A second run with the same id raises FileExistsError here, also after an interrupted first run, whose
    files stay as evidence."""
    from pathlib import Path
    d = Path(out_root) / "runs" / run_id
    d.parent.mkdir(parents=True, exist_ok=True)
    d.mkdir()
    return d


def load_inputs(repo, split: str) -> dict:
    """The saved inputs and WM-STANDIN-v1 state of a split, and whether both files have the sha256 that
    refs.py recorded in ``inputs_<split>.json`` (a run on other files is INCONCLUSIVE, GATES.md amendment 1)."""
    import json
    from pathlib import Path

    from ._vendor.tt_med_common import refmanifest
    cache = cache_dir(repo, split)
    rec = json.loads((Path(repo) / EVIDENCE / f"refs/inputs_{split}.json").read_text())
    got = {"inputs_pt_sha256": refmanifest.file_sha256(cache / "inputs.pt"),
           "wm_standin_pt_sha256": refmanifest.file_sha256(cache / "wm_standin.pt")}
    inp = torch.load(cache / "inputs.pt", weights_only=True)
    wm = torch.load(cache / "wm_standin.pt", weights_only=True)
    return {"inputs": inp, "wm_state": wm["wm_state"], "read_sha256": got,
            "hash_ok": all(rec[k] == v for k, v in got.items()), "record": rec}


INPUT_HASH_KEYS = ("inputs_pt_sha256", "wm_standin_pt_sha256")


def device_provenance(meta: dict, out_sha256: str, summary: dict | None, profile: str, record: dict) -> dict:
    """Which input files a saved device output was made from (GATES.md amendment 1). Source ``meta``: the output
    carries the input hashes its run read (device runs after cdc2d12); ``summary``: the run summary of the same commit
    records this output file's sha256 and the input hashes read; otherwise ``unbound``. ``ok`` only if bound and equal
    to the recorded hashes; the scorer treats anything else as INCONCLUSIVE."""
    read, source = {}, "unbound"
    if all(k in meta for k in INPUT_HASH_KEYS):
        read, source = {k: meta[k] for k in INPUT_HASH_KEYS}, "meta"
    elif (summary and summary.get("commit") == meta.get("commit")
          and summary.get("profiles", {}).get(profile, {}).get("file_sha256") == out_sha256):
        read, source = dict(summary.get("read_sha256", {})), "summary"
    ok = source != "unbound" and all(read.get(k) == record[k] for k in INPUT_HASH_KEYS)
    return {"source": source, "ok": ok, "read_sha256": read}


def output_of_run(run: dict, profile: str, meta: dict, out_sha256: str) -> bool:
    """Whether a loaded device output is the one ``run`` (a device run summary) wrote for ``profile``: the output's
    commit is the run's, and its sha256 too where the summary records one. Runs before the per-run directories shared
    one path per profile, so the file a summary names may since hold a later run's output."""
    return (meta.get("commit") == run["commit"]
            and run["profiles"][profile].get("file_sha256", out_sha256) == out_sha256)


def host_world_model(module, wm_state: dict):
    """A WorldModel (``module``: this port's or upstream's class) with a saved state dict, eval mode, no grad."""
    wm = module()
    wm.load_state_dict(wm_state)
    return wm.eval().requires_grad_(False)
