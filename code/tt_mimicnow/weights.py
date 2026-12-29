"""Released MimicNow checkpoints: safe loading, shape check, and the policy built from them.

The checkpoints (upstream checkpoints/mimicnow_seed{0..9}.pt, written by runtime.py:73-108) hold the hand-in policy
only: ``pi`` (the EMA of the policy weights, policy_average.py), the run's ``args`` and the ``architecture``. There is
no world model and no critic in them. They are read with ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .arch import policy_state_shapes
from .model import Policy
from .upstream import LOCK


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned_sha256(seed: int) -> str:
    return json.loads(Path(LOCK).read_text())["checkpoints"][f"mimicnow_seed{seed}.pt"]["sha256"]


def load_checkpoint(path, verify_seed: int | None = None) -> dict:
    if verify_seed is not None and sha256(path) != pinned_sha256(verify_seed):
        raise ValueError(f"{path}: sha256 differs from upstream.lock.json")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["pi"]
    want = policy_state_shapes()
    got = {k: tuple(v.shape) for k, v in sd.items()}
    if got != want:
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        wrong = sorted(k for k in set(want) & set(got) if want[k] != got[k])
        raise ValueError(f"policy state dict mismatch: missing {missing}, extra {extra}, shape {wrong}")
    arch = ck["architecture"]
    if (arch["policy_hidden"], arch["hist"], arch["goal_frames"], arch["obs_dim"], arch["z_dim"],
            arch["action_prior"], arch["action_prior_rho"]) != ([2048, 1024, 512, 256], 10, 10, 99, 32,
                                                               "reference_pd", 0.25):
        raise ValueError(f"unexpected architecture {arch}")
    return ck


def policy_from_checkpoint(ck: dict) -> Policy:
    pi = Policy(rho=ck["architecture"]["action_prior_rho"])
    pi.load_state_dict(ck["pi"])
    if not pi.symmetric:
        raise ValueError("the released policies are symmetric (symmetric_policy flag)")
    return pi.eval().requires_grad_(False)
