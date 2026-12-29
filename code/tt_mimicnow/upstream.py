"""Import the upstream ``mimicnow`` package from refs/upstream without Isaac Lab, for the v2 references and tests.

Upstream's policy and world model need no simulator, but their modules import Isaac Lab at module level
(robot.py:14-16, through action_prior.py) and MuJoCo (kinematics.py:10). When those are not installed, inert stand-in
modules are put in ``sys.modules`` before the import; nothing from them is ever called by the code paths used here
(Policy, WorldModel, mdp, rotations, symmetry, wm_screen; G1Kinematics needs the real MuJoCo). The upstream tree is
read-only and pinned (upstream.lock.json); this module refuses another commit.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "upstream.lock.json"


def upstream_dir() -> Path:
    return Path(os.environ.get("MIMICNOW_UPSTREAM", REPO / "refs" / "upstream"))


def available() -> bool:
    return (upstream_dir() / "mimicnow" / "networks.py").is_file()


def checkpoint_path(seed: int = 0) -> Path:
    return upstream_dir() / "checkpoints" / f"mimicnow_seed{seed}.pt"


def mjcf_path() -> Path:
    return upstream_dir() / "data" / "g1_description" / "g1_29dof.xml"


def locked_commit() -> str:
    return json.loads(LOCK.read_text())["commit"]


def check_commit(root: Path) -> str:
    if (root / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if head != locked_commit():
            raise RuntimeError(f"refs/upstream is at {head}, upstream.lock.json pins {locked_commit()}")
        return head
    return "unknown (no .git; files checked by sha256 where pinned)"


class _InertMeta(type):
    def __getattr__(cls, name):  # class attributes (e.g. ArticulationCfg.InitialStateCfg) resolve too
        return _Inert


class _Inert(metaclass=_InertMeta):
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __getattr__(self, name):
        return _Inert


def _stub(name: str, attrs: dict | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda attr: _Inert  # every name resolves to an inert class
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    mod.__mimicnow_p150_stub__ = True
    return mod


def _install_stubs() -> list[str]:
    stubbed = []
    try:
        import isaaclab  # noqa: F401
    except ImportError:
        parent = sys.modules.setdefault("isaaclab", _stub("isaaclab"))
        for sub in ("sim", "actuators", "assets"):
            mod = sys.modules.setdefault(f"isaaclab.{sub}", _stub(f"isaaclab.{sub}"))
            setattr(parent, sub, mod)  # `import isaaclab.sim as x` binds the attribute, not the module __getattr__
        stubbed.append("isaaclab")
    try:
        import mujoco  # noqa: F401
    except ImportError:
        sys.modules.setdefault("mujoco", _stub("mujoco"))
        stubbed.append("mujoco")
    return stubbed


def load(check: bool = True):
    """The upstream package (``mimicnow``) and a dict of what was stubbed."""
    root = upstream_dir()
    if not available():
        raise FileNotFoundError(f"no upstream tree at {root}; run dev/fetch_upstream.sh")
    commit = check_commit(root) if check else "unchecked"
    stubbed = _install_stubs()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    pkg = importlib.import_module("mimicnow")
    if not str(Path(pkg.__file__).resolve()).startswith(str(root.resolve())):
        raise RuntimeError(f"imported mimicnow from {pkg.__file__}, not from {root}")
    mods = {n: importlib.import_module(f"mimicnow.{n}") for n in
            ("networks", "mdp", "rotations", "symmetry", "wm_screen", "action_prior", "robot")}
    return types.SimpleNamespace(commit=commit, stubbed=stubbed, **mods)
