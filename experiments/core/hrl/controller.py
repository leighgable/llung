"""hrl/controller.py -- the A -> B -> C stage machine (plan 7).

Transitions are explicit and idempotent: the controller state travels in
every checkpoint under "hrl", so a resume (or a rerun after failure) skips
completed stages, never re-adds DAgger shards, and never advances a gate
twice. Stage exports land next to the engine checkpoints:

    <run>/checkpoints/stage_a_best.pt   (stage_b_best / stage_c_best)
    <run>/hrl_manifest.json             env/teacher versions, capability
                                        map, objective list, gate results

A stage that finishes its budget without its gates passing raises
GateNotMet -> the run FAILS with the gate report. With auto_advance: false
the stages run their budgets and advance regardless (manual research mode);
auto_advance: true REQUIRES every enabled stage to declare gates -- a
stage with empty gates is a config error, not a free pass.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from .objectives import PPOClip, default_registry
from .stages import Ctx, GateNotMet, stage_a, stage_b, stage_c

STAGES = {"a": stage_a, "b": stage_b, "c": stage_c}
EXPORT_NAME = {"a": "stage_a_best.pt", "b": "stage_b_best.pt", "c": "stage_c_best.pt"}


def _export(run_dir: Path, name: str, agent, stage: str, best: dict) -> Path:
    path = run_dir / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "model": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
        "best": best,
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def run_pipeline(cfg: dict, agent, env, demo, teacher, r, state: dict | None = None) -> dict:
    """Run the enabled stages in order; returns the final controller state."""
    device = str(r.device)
    registry = default_registry()
    # The configured clip epsilon replaces the registry default.
    registry._terms["ppo_clip"] = PPOClip(cfg["stage_c"].get("clip_epsilon", 0.2))

    state = state or {}
    state.setdefault("step", 0)
    enabled = list(cfg.get("stages") or ["a", "b", "c"])
    unknown = [s for s in enabled if s not in STAGES]
    if unknown:
        raise ValueError(f"hrl.stages unknown: {unknown} (expected a/b/c)")
    if cfg.get("auto_advance", True):
        for name in enabled:
            if not (cfg.get(f"stage_{name}") or {}).get("gates"):
                raise ValueError(
                    f"hrl: auto_advance is true but stage_{name}.gates is empty -- "
                    "gate-free stages may only run with auto_advance: false "
                    "(HierarchicalActiveVisiTraining.md 8: reject silently missing gates)")

    ctx = Ctx(cfg=cfg, agent=agent, env=env, demo=demo, teacher=teacher,
              registry=registry, r=r, device=device, run_dir=Path(r.run_dir))

    gate_results = state.get("gate_results", {})
    for name in enabled:
        if state.get(name, {}).get("status") == "done":
            print(f"hrl: stage {name} already done -- skipping", flush=True)
            continue
        print(f"hrl: entering stage {name}", flush=True)
        if name == "c" and state.get("b", {}).get("best"):
            # The improvement gate measures against Stage B's best return.
            state.setdefault("c", {})["b_best_return"] = \
                state["b"]["best"].get("metrics", {}).get("return", 0.0)
        STAGES[name](ctx, state)
        state[name]["status"] = "done"
        best = state[name].get("best") or {}
        if best.get("metrics"):
            gate_results[name] = {"passed": True, "metrics": best["metrics"]}
        _export(Path(r.run_dir), EXPORT_NAME[name], agent, name, best)
        r.checkpoint(extra={"hrl": state})  # the "done" status must survive
        print(f"hrl: stage {name} done; exported {EXPORT_NAME[name]}", flush=True)

    manifest = {
        "stages": enabled,
        "auto_advance": bool(cfg.get("auto_advance", True)),
        "env_version": str(getattr(env, "version", "?")),
        "teacher_version": str(getattr(teacher, "version", "?")) if teacher else None,
        "capabilities": ctx.caps,
        "objectives": list(cfg.get("objectives") or []),
        "gate_results": gate_results,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (Path(r.run_dir) / "hrl_manifest.json").write_text(json.dumps(manifest, indent=2))
    return state
