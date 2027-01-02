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

`build_mixed_stack()` is the P1 router: `train.param_groups` rules may
carry an `optimizer` (adam | adamw | sgd | holon; default =
`train.optimizer`) and, for holon, an `options` dict passed verbatim to
`HOLON` (minus the banned lr/weight_decay/params keys -- the scheduled
lr and the rule's weight_decay are the ONLY authorities). One named
optimizer is built per rule; route names deduplicate ("adamw", "adamw_2").
Legacy configs (no rule selects a different algorithm or options) keep
the plain single torch optimizer and its state schema.

`reset_optimizer_state_slices()` is the generic optimizer-state repair
primitive CBP uses after recycling neurons: zero same-shaped tensor
buffers (AdamW `exp_avg`/`exp_avg_sq`, HOLON `buf`) at `indices` along
`dim`, preserving whole-parameter scalars (Adam `step`, HOLON
`log_alpha`).
"""

from __future__ import annotations

import fnmatch
import inspect
from functools import lru_cache
from typing import Any, Callable, Iterable, NamedTuple

import torch

from holon_optimizer import HOLON

STACK_FORMAT = "llung-optimizer-stack-v1"

TORCH_ALGOS = ("adam", "adamw", "sgd")
_RULE_KEYS = {"match", "weight_decay", "lr_mult", "optimizer", "options"}
# options must never carry these: the scheduled lr and the rule's
# weight_decay are the only authorities for every algorithm.
_BANNED_OPTION_KEYS = {"params", "lr", "weight_decay"}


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


# ------------------------------------------------------------- P1 router
@lru_cache(maxsize=1)
def _holon_option_names() -> frozenset[str]:
    """HOLON's public constructor kwargs minus the banned authority keys.
    Derived from the signature so the allow-list can never drift from the
    optimizer itself."""
    params = inspect.signature(HOLON.__init__).parameters
    return frozenset(params) - _BANNED_OPTION_KEYS - {"self"}


def _holon_hidden_ok(p: torch.Tensor) -> bool:
    """Mirror of HOLON's iterable-mode role inference: 2D with both
    matrix dims >= 4 gets the polar-express update; anything else falls
    to HOLON's INTERNAL AdamW -- a second LR authority the engine must
    not create silently, so routing such a parameter to holon is an
    error."""
    return p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 4


def _validate_options(where: str, algo: str, options: dict) -> None:
    if not options:
        return
    banned = _BANNED_OPTION_KEYS & set(options)
    if banned:
        raise ValueError(
            f"{where}: options {sorted(banned)} are not allowed -- the lr "
            f"comes from train.lr/the schedule and weight decay from the "
            f"rule's 'weight_decay' (single authority for every algorithm)"
        )
    if algo != "holon":
        raise ValueError(
            f"{where}: per-algorithm 'options' are only supported for "
            f"holon (torch optimizers take their hyperparameters from "
            f"train.betas / the algorithm defaults)"
        )
    unknown = set(options) - _holon_option_names()
    if unknown:
        raise ValueError(
            f"{where}: unknown holon options {sorted(unknown)} "
            f"(allowed: {sorted(_holon_option_names())})"
        )
    if options.get("use_kfac"):
        raise ValueError(
            f"{where}: options.use_kfac is not supported by the engine yet "
            f"(zero-hook drop-in mode only; see HOLON_CBP_INTEGRATION_PLAN.md)"
        )


def _route_name(algo: str, used: dict[str, int]) -> str:
    n = used.get(algo, 0) + 1
    used[algo] = n
    return algo if n == 1 else f"{algo}_{n}"


def _compiled_rules(tr: dict) -> list[dict]:
    """Validate train.param_groups and resolve each rule's algorithm /
    options / per-group knobs. Shared by build_mixed_stack (which maps
    parameters) and planned_route_names (which only names the routes),
    so validation is identical on both paths."""
    fallback = str(tr["optimizer"]).lower()
    rules = tr.get("param_groups") or []
    if not rules:
        raise ValueError("mixed optimizer routing needs train.param_groups rules")
    compiled = []
    for i, rule in enumerate(rules):
        where = f"train.param_groups[{i}]"
        if not isinstance(rule, dict):
            raise ValueError(f"{where}: expected a dict, got {type(rule).__name__}")
        unknown = set(rule) - _RULE_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown rule keys {sorted(unknown)} "
                             f"(allowed: {sorted(_RULE_KEYS)})")
        pat = rule.get("match")
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"{where}: needs a 'match' glob: {rule!r}")
        algo = str(rule.get("optimizer", fallback)).lower()
        if algo != "holon" and algo not in TORCH_ALGOS:
            raise ValueError(f"{where}: unknown optimizer '{algo}' "
                             f"(adam | adamw | sgd | holon)")
        options = dict(rule.get("options") or {})
        _validate_options(where, algo, options)
        compiled.append({
            "pat": pat,
            "algo": algo,
            "options": options,
            "wd": float(rule.get("weight_decay", tr["weight_decay"])),
            "mult": float(rule.get("lr_mult", 1.0)),
        })
    return compiled


def _routing_is_mixed(tr: dict) -> bool:
    fallback = str(tr["optimizer"]).lower()
    return any("options" in r or str(r.get("optimizer", fallback)).lower() != fallback
               for r in (tr.get("param_groups") or []))


def planned_route_names(tr: dict) -> list[str] | None:
    """The lr_<route> columns a run will log, or None when training uses
    the legacy single-optimizer path (no extra columns). Must stay in
    lockstep with make_training_stack's construction: legacy + CBP ->
    one route named after train.optimizer; mixed -> one route per rule."""
    fallback = str(tr["optimizer"]).lower()
    cbp_on = bool((tr.get("cbp") or {}).get("enabled"))
    if not _routing_is_mixed(tr):
        return [fallback] if cbp_on else None
    used: dict[str, int] = {}
    return [_route_name(c["algo"], used) for c in _compiled_rules(tr)]


def build_mixed_stack(named_params: Iterable[tuple[str, torch.Tensor]],
                      tr: dict,
                      base_optimizer: Callable) -> OptimizerStack:
    """Build an OptimizerStack from per-rule algorithm routing.

    `tr` is the `train` config section. Rules are the existing
    `train.param_groups` entries extended with two optional keys:
      - `optimizer`: adam | adamw | sgd | holon (default: train.optimizer)
      - `options`: holon-only kwargs (momentum, hypergrad_lr, ...)

    Matching is first-match-wins on the parameter NAME and runs once, at
    construction. Every rule must match >= 1 parameter, every parameter
    must be covered (catch-all '*' required), and each parameter lands in
    exactly one route. `lr_mult`/`weight_decay` keep their legacy
    meaning and ride on the group the engine schedules.
    """
    entries = list(named_params)
    lr = float(tr["lr"])
    wd = float(tr["weight_decay"])
    fallback = str(tr["optimizer"]).lower()
    betas = tr.get("betas")
    if betas is not None:
        betas = (float(betas[0]), float(betas[1]))
    compiled = _compiled_rules(tr)
    buckets: list[list] = [[] for _ in compiled]
    for pname, p in entries:
        for i, c in enumerate(compiled):
            if fnmatch.fnmatchcase(pname, c["pat"]):
                buckets[i].append(p)
                break
        else:
            raise ValueError(
                f"train.param_groups: no 'match' rule covers parameter '{pname}' "
                f"(add a catch-all {{'match': '*'}} rule)"
            )
    routes: list[Route] = []
    used: dict[str, int] = {}
    for i, (c, bucket) in enumerate(zip(compiled, buckets)):
        where = f"train.param_groups[{i}] (match {c['pat']!r})"
        if not bucket:
            raise ValueError(f"{where}: pattern matched no parameters")
        group = {"params": bucket, "lr": lr, "weight_decay": c["wd"],
                 "lr_mult": c["mult"]}
        if c["algo"] == "holon":
            bad = [p for p in bucket if not _holon_hidden_ok(p)]
            if bad:
                raise ValueError(
                    f"{where}: holon routes need 2D matrices with min dim >= 4; "
                    f"offending shapes {[tuple(p.shape) for p in bad]}. Route "
                    f"biases/norms/embeddings to a torch optimizer."
                )
            opt = HOLON([group], lr=lr, **c["options"])
        else:
            opt = base_optimizer(c["algo"], [group], lr, c["wd"], betas)
        routes.append(Route(_route_name(c["algo"], used), c["algo"], opt))
    return OptimizerStack(routes)
