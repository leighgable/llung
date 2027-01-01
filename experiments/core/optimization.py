"""core/optimization.py -- one optimizer-like training stack.

The engine (`core/train.py`) talks to a single optimizer: it iterates
`param_groups` to schedule LR, calls `zero_grad()`, clips gradients over
`model.parameters()`, calls `step()`, and checkpoints one `state_dict()`.
`OptimizerStack` keeps that protocol intact while owning several named
optimizers (e.g. HOLON on glob-selected matrices + AdamW on everything
else) plus an optional continual-backprop manager that runs AFTER every
optimizer has stepped.

Stack semantics (fixed by HOLON_CBP_INTEGRATION_PLAN.md):
  - `step()` runs every optimizer once, then CBP once. Recycling can
    therefore never happen before gradient clipping or between
    microbatches.
  - `param_groups` is a flattened view over the sub-optimizers' own group
    dicts, so the existing epoch/per-block LR loops mutate the real
    groups (lr_mult stays baked in per group at construction).
  - `state_dict()`/`load_state_dict()` are versioned and carry a route
    fingerprint (name, algorithm, param count) so a checkpoint cannot be
    silently reinterpreted for different routing.

`reset_optimizer_state_slices()` is the generic optimizer-state repair
primitive CBP uses after recycling neurons: zero same-shaped tensor
buffers (AdamW `exp_avg`/`exp_avg_sq`, HOLON `buf`) at `indices` along
`dim`, preserving whole-parameter scalars (Adam `step`, HOLON
`log_alpha`).
"""

from __future__ import annotations

from typing import Any, Iterable, NamedTuple

import torch

STACK_FORMAT = "llung-optimizer-stack-v1"


@torch.no_grad()
def reset_optimizer_state_slices(
    optimizer: torch.optim.Optimizer,
    param: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
) -> None:
    """Zero every tensor state buffer of `optimizer` that matches
    `param.shape`, at `indices` along `dim`. Non-tensor entries and
    scalars (step counters, per-parameter hypergradient logs) survive:
    they describe the whole matrix, not a recycled neuron."""
    state = getattr(optimizer, "state", None)
    if not state:
        return
    entry = state.get(param)
    if not entry:
        return
    idx = torch.as_tensor(indices, device=param.device).long()
    for buf in entry.values():
        if isinstance(buf, torch.Tensor) and buf.shape == param.shape:
            buf.index_fill_(dim, idx, 0.0)


class Route(NamedTuple):
    """One named optimizer inside the stack."""
    name: str
    algorithm: str
    optimizer: torch.optim.Optimizer


class OptimizerStack:
    """A list of named optimizers + optional CBP, behind the optimizer
    protocol the engine already uses."""

    def __init__(self, routes: list[Route], cbp: Any | None = None):
        if not routes:
            raise ValueError("OptimizerStack needs at least one route")
        names = [r.name for r in routes]
        if len(set(names)) != len(names):
            raise ValueError(f"OptimizerStack route names must be unique, got {names}")
        self.routes = list(routes)
        self.cbp = cbp
        self._last_recycled = 0

    # ------------------------------------------------------- engine protocol
    @property
    def param_groups(self) -> list[dict]:
        """The sub-optimizers' own group dicts, concatenated. Mutating an
        entry (the engine's LR scheduling) mutates the real group."""
        groups: list[dict] = []
        for route in self.routes:
            groups.extend(route.optimizer.param_groups)
        return groups

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [route.optimizer for route in self.routes]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()
        self._last_recycled = self.cbp.step(self.optimizers) if self.cbp is not None else 0

    def owner_of(self, param: torch.Tensor) -> Route | None:
        pid = id(param)
        for route in self.routes:
            for group in route.optimizer.param_groups:
                if any(id(p) == pid for p in group["params"]):
                    return route
        return None

    def reset_parameter_state(self, param: torch.Tensor, indices: torch.Tensor, dim: int) -> bool:
        """Repair optimizer state for `param` in the ONE optimizer that
        owns it. Returns False when no route owns the parameter."""
        route = self.owner_of(param)
        if route is None:
            return False
        reset_optimizer_state_slices(route.optimizer, param, indices, dim)
        return True

    def metrics(self) -> dict[str, float]:
        """Post-step diagnostics. Column names are stable for a given
        config: `lr_<route>` per route, plus CBP counters when enabled."""
        out: dict[str, float] = {}
        for route in self.routes:
            out[f"lr_{route.name}"] = float(route.optimizer.param_groups[0]["lr"])
        if self.cbp is not None:
            out["cbp_recycled"] = float(self._last_recycled)
            out["cbp_recycled_total"] = float(self.cbp.total_recycled)
            out["cbp_units"] = float(len(self.cbp.units))
        return out

    # ------------------------------------------------------------ checkpoint
    def _fingerprint(self) -> list[dict]:
        return [
            {
                "name": r.name,
                "algorithm": r.algorithm,
                "n_params": sum(p.numel() for g in r.optimizer.param_groups for p in g["params"]),
            }
            for r in self.routes
        ]

    def state_dict(self) -> dict:
        return {
            "format": STACK_FORMAT,
            "routes": [{**fp, "state": r.optimizer.state_dict()}
                       for fp, r in zip(self._fingerprint(), self.routes)],
            "cbp": self.cbp.state_dict() if self.cbp is not None else None,
        }

    def load_state_dict(self, sd: dict) -> None:
        if not isinstance(sd, dict) or sd.get("format") != STACK_FORMAT:
            raise ValueError(f"not an OptimizerStack state (format={sd.get('format')!r})")
        saved = sd.get("routes") or []
        if len(saved) != len(self.routes):
            raise ValueError(
                f"optimizer stack changed: checkpoint has {len(saved)} routes, "
                f"this config builds {len(self.routes)}"
            )
        for rec, route in zip(saved, self.routes):
            fp = self._fingerprint()[self.routes.index(route)]
            for key in ("name", "algorithm", "n_params"):
                if rec.get(key) != fp[key]:
                    raise ValueError(
                        f"optimizer stack changed: route {route.name!r} {key} "
                        f"{rec.get(key)!r} != {fp[key]!r} -- start a new run instead"
                    )
            route.optimizer.load_state_dict(rec["state"])
        if self.cbp is not None:
            if sd.get("cbp") is None:
                raise ValueError("checkpoint holds no CBP state, but this config enables CBP")
            self.cbp.load_state_dict(sd["cbp"])
        elif sd.get("cbp") is not None:
            raise ValueError("checkpoint holds CBP state, but this config has CBP disabled")

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Remove CBP hooks and close optimizers that own resources
        (HOLON's forward hooks). Idempotent; safe on exceptions."""
        if self.cbp is not None:
            self.cbp.close()
        for route in self.routes:
            close = getattr(route.optimizer, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> "OptimizerStack":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def as_optimizers(obj: Any) -> list[torch.optim.Optimizer]:
    """Normalize 'the optimizers' for CBP state repair: a stack, a single
    optimizer, or a plain list."""
    if isinstance(obj, OptimizerStack):
        return obj.optimizers
    if isinstance(obj, torch.optim.Optimizer):
        return [obj]
    return list(obj)
