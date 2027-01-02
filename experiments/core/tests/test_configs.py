"""Canonical experiment configs (experiments/configs/*.yaml) -- the ones
baked into images (EXPERIMENT-CONTAINER-PLAN.md phase 2). They must stay
runnable as the model code evolves, carry no host paths, and use only
plug-in files that git tracks (a flake source sees nothing else)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import train

# Host-bound configs -- absolute data/checkpoint paths pointing at this
# machine's runs/ dir -- are validated by running cli.py check on the
# host, not by the image-portability rules below. The mux-cmhc-toy64-v36-*
# pair reproduces the v35 run (V36_CORE_INTEGRATION_PLAN.md P8); the
# *-hostbound configs are the HOLON/CBP warm-start experiments
# (HOLON_CBP_INTEGRATION_PLAN.md P3/P4).
CONFIGS = sorted(p for p in (train.EXPERIMENTS / "configs").glob("*.yaml")
                 if not p.name.startswith("mux-cmhc-toy64-v36-")
                 and not p.name.endswith("-hostbound.yaml"))

# models/cmhc.py keeps `residual_scale` for old checkpoints ("legacy,
# unused in v18"), so check() reports it as gradient-free. Any OTHER
# warning -- a missing metric, another dead parameter -- fails.
KNOWN_DEAD = re.compile(r"\.residual_scale$")


def _strings(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


def _git_tracked(paths: list[Path]) -> set[Path] | None:
    git = shutil.which("git")
    root = train.EXPERIMENTS.parent
    if not git or not (root / ".git").exists():
        return None
    out = subprocess.run([git, "ls-files", "-z", "--", *map(str, paths)], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    return {(root / p).resolve() for p in out.split("\0") if p}


def test_there_is_a_canonical_config():
    assert any(p.name == "mux-cmhc.yaml" for p in CONFIGS)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_has_no_host_paths(path):
    raw = yaml.safe_load(path.read_text())
    bad = [s for s in _strings(raw) if s.startswith(("/", "~")) or "/home/" in s or "/nix/store/" in s]
    assert not bad, f"{path.name} must use container-portable relative factories, got {bad}"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_plugins_are_git_tracked(path):
    """Ignored or untracked plug-in files vanish from a flake build."""
    cfg = train.load_config(path, device="cpu")
    exp = train.Experiment(cfg, train.search_path(path), "cpu")
    tracked = _git_tracked(exp.sources)
    if tracked is None:
        pytest.skip("not a git checkout")
    missing = [str(s) for s in exp.sources if s.resolve() not in tracked]
    assert not missing, f"{path.name} needs untracked files: {missing}"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_checks_on_cpu(path):
    report = train.check(path, device="cpu")
    for line in report.splitlines():
        if not line.startswith("WARNING:"):
            continue
        names = line.split(": ", 2)[-1].split(", ")
        assert "get no gradient" in line and all(KNOWN_DEAD.search(n) for n in names), report
    assert "device: cpu" in report
