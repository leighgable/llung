"""core/continual_backprop.py -- architecture-agnostic continual
backpropagation (CBP) on model-declared feed-forward units.

Model plug-in protocol (the engine never infers topology from names):

    class MyModel(nn.Module):
        def continual_backprop_units(self):
            return [
                {"name": "blocks.0.ff", "in": (up,),  "out": down},
                {"name": "blocks.1.ff", "in": (up, gate), "out": down},
            ]

Each unit is one or two incoming `nn.Linear` projections ("up" / "up+gate")
and one outgoing `nn.Linear` ("down") sharing `d_ff = out.in_features`.
CBP attaches a forward hook to every outgoing projection and tracks, per
hidden unit, a contribution utility:

    utility_i = EMA( mean(|h_i|) * ||W_out[:, i]||_2 )

Once per optimizer step, mature (age >= maturity_threshold) low-utility
units are recycled: incoming rows are re-drawn N(0, 1/sqrt(fan_in)),
incoming biases zeroed, outgoing columns zeroed (so the recycled unit's
immediate forward contribution is exactly zero -- no activation shock),
and every owning optimizer's same-shaped state slices are reset.

Hook gating: utility/age advance only when the outgoing module runs with
`module.training and torch.is_grad_enabled()`. Validation, probes, eval,
and the engine's per-process `train_part_names()` dry call (train mode,
grad disabled) therefore NEVER mutate CBP state; recurrent trunk calls
and gradient-accumulation microbatches DO (they are real training
forwards). Replacement runs once per `step()` call, after the optimizers.

All randomness is plain torch RNG (already checkpointed by the engine).
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from optimization import reset_optimizer_state_slices

CBP_STATE_VERSION = 1

_CONFIG_KEYS = {"enabled", "include", "exclude", "replacement_rate",
                "maturity_threshold", "utility_decay"}


@dataclass(frozen=True)
class CBPUnit:
    """One normalized feed-forward unit selected for recycling."""
    name: str
    in_modules: tuple[nn.Linear, ...]
    out_module: nn.Linear

    @property
    def d_ff(self) -> int:
        return self.out_module.in_features


def normalize_units(raw) -> list[CBPUnit]:
    """Validate a model's advertised unit list into `CBPUnit`s. Raises
    ValueError on anything malformed -- a bad adapter fails at check
    time, not mid-run."""
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"continual_backprop_units() must return a list, got {type(raw).__name__}")
    units: list[CBPUnit] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        where = f"continual_backprop_units()[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: expected a dict, got {type(entry).__name__}")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: 'name' must be a nonempty string")
        if name in seen:
            raise ValueError(f"{where}: duplicate unit name {name!r}")
        seen.add(name)
        in_mods = entry.get("in")
        if isinstance(in_mods, nn.Linear):
            in_mods = (in_mods,)
        try:
            in_mods = tuple(in_mods or ())
        except TypeError:
            raise ValueError(f"{where} ({name}): 'in' must be an nn.Linear or a tuple of them") from None
        out_mod = entry.get("out")
        if not (1 <= len(in_mods) <= 2):
            raise ValueError(f"{where} ({name}): 'in' must hold 1-2 Linear modules, got {len(in_mods)}")
        for m in (*in_mods, out_mod):
            if not isinstance(m, nn.Linear):
                raise ValueError(f"{where} ({name}): 'in'/'out' entries must be nn.Linear, "
                                 f"got {type(m).__name__}")
        d_ff = out_mod.in_features
        for m in in_mods:
            if m.out_features != d_ff:
                raise ValueError(
                    f"{where} ({name}): incoming out_features {m.out_features} != "
                    f"outgoing in_features {d_ff}"
                )
        devices = {m.weight.device for m in (*in_mods, out_mod)}
        if len(devices) != 1:
            raise ValueError(f"{where} ({name}): unit spans multiple devices {devices}")
        for label, m in (("incoming", in_mods), ("outgoing", out_mod)):
            mods = in_mods if label == "incoming" else (m,)
            for mod in mods:
                if not mod.weight.requires_grad:
                    raise ValueError(
                        f"{where} ({name}): {label} projection weight is not trainable; "
                        f"remove it from the advertised units"
                    )
        units.append(CBPUnit(name=name, in_modules=in_mods, out_module=out_mod))
    return units


def select_units(units: list[CBPUnit], include=None, exclude=None) -> list[CBPUnit]:
    """Glob-select advertised units by name. Every pattern must match at
    least one unit (a typo fails loudly); the result may not be empty."""
    include = list(include or ["*"])
    exclude = list(exclude or [])
    for pat in (*include, *exclude):
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"cbp include/exclude patterns must be nonempty strings, got {pat!r}")
    for pat, pool, label in ((p, include, "include") for p in include):
        if not any(fnmatch.fnmatchcase(u.name, pat) for u in units):
            raise ValueError(f"cbp {label} pattern {pat!r} matched no advertised unit "
                             f"(units: {', '.join(u.name for u in units)})")
    for pat in exclude:
        if not any(fnmatch.fnmatchcase(u.name, pat) for u in units):
            raise ValueError(f"cbp exclude pattern {pat!r} matched no advertised unit")
    out = [u for u in units
           if any(fnmatch.fnmatchcase(u.name, pat) for pat in include)
           and not any(fnmatch.fnmatchcase(u.name, pat) for pat in exclude)]
    if not out:
        raise ValueError("cbp selection is empty (include/exclude globs exclude every unit)")
    return out


class ContinualBackprop:
    """Contribution-utility CBP over a fixed set of units.

    Args:
        units: normalized `CBPUnit`s (run `normalize_units` first).
        replacement_rate: fraction of each unit's d_ff recycled per
            optimizer step (0 = hook/validation smoke mode, never recycles).
        maturity_threshold: real training forward calls an outgoing
            projection must survive before its units are eligible.
        utility_decay: EMA decay for the contribution utility.
    """

    def __init__(self, units: list[CBPUnit], *, replacement_rate: float = 1e-4,
                 maturity_threshold: int = 500, utility_decay: float = 0.99):
        if not units:
            raise ValueError("ContinualBackprop needs at least one unit")
        if not (math.isfinite(replacement_rate) and replacement_rate >= 0.0):
            raise ValueError(f"replacement_rate must be finite and >= 0, got {replacement_rate!r}")
        if int(maturity_threshold) != maturity_threshold or maturity_threshold < 0:
            raise ValueError(f"maturity_threshold must be an integer >= 0, got {maturity_threshold!r}")
        if not (0.0 <= utility_decay < 1.0):
            raise ValueError(f"utility_decay must be in [0, 1), got {utility_decay!r}")
        self.units = list(units)
        self.replacement_rate = float(replacement_rate)
        self.maturity_threshold = int(maturity_threshold)
        self.utility_decay = float(utility_decay)
        self.total_recycled = 0
        self._assert_disjoint()
        self.records: list[dict] = []
        self.handles: list = []
        for unit in self.units:
            device = unit.out_module.weight.device
            rec = {
                "unit": unit,
                "d_ff": unit.d_ff,
                "utility": torch.zeros(unit.d_ff, device=device),
                "age": torch.zeros(unit.d_ff, dtype=torch.long, device=device),
                "accum_frac": 0.0,
                "total_recycled": 0,
            }
            self.records.append(rec)
            self.handles.append(unit.out_module.register_forward_pre_hook(self._make_hook(rec)))

    def _assert_disjoint(self) -> None:
        seen: dict[int, str] = {}
        for unit in self.units:
            tagged = [(f"{unit.name}.in[{i}]", m.weight) for i, m in enumerate(unit.in_modules)]
            tagged += [(f"{unit.name}.in[{i}].bias", m.bias) for i, m in enumerate(unit.in_modules)
                       if m.bias is not None]
            tagged += [(f"{unit.name}.out.weight", unit.out_module.weight)]
            tagged += [(f"{unit.name}.out.bias", unit.out_module.bias)]
            for role, p in tagged:
                if p is None:
                    continue
                pid = id(p)
                if pid in seen:
                    raise ValueError(
                        f"cbp units share a parameter: {seen[pid]} and {role} "
                        f"(aliased/tied projections are not recyclable)"
                    )
                seen[pid] = role

    def _make_hook(self, rec: dict):
        d_ff = rec["d_ff"]
        decay = self.utility_decay

        def hook(module: nn.Linear, inputs: tuple[torch.Tensor, ...]):
            # Gate FIRST in the caller's grad context (a @torch.no_grad
            # decorator here would make is_grad_enabled() always False):
            # real training forwards only -- never eval, probes, or the
            # engine's per-process train_part_names() dry call.
            if not (module.training and torch.is_grad_enabled()):
                return
            with torch.no_grad():
                h = inputs[0].detach()
                mean_abs = h.abs().reshape(-1, d_ff).mean(dim=0)
                out_col_norm = module.weight.detach().norm(dim=0)
                inst = mean_abs * out_col_norm
                rec["utility"].mul_(decay).add_(inst, alpha=1.0 - decay)
                rec["age"].add_(1)

        return hook

    # ------------------------------------------------------------- recyling
    @torch.no_grad()
    def step(self, optimizers=()) -> int:
        """Recycle mature low-utility units. Call once per optimizer step,
        AFTER the optimizers. Returns the number of units recycled."""
        opts = list(optimizers)
        total = 0
        for rec in self.records:
            d_ff = rec["d_ff"]
            rec["accum_frac"] += d_ff * self.replacement_rate
            n_wanted = int(rec["accum_frac"])
            if n_wanted < 1:
                continue
            eligible = torch.nonzero(rec["age"] >= self.maturity_threshold, as_tuple=True)[0]
            if eligible.numel() == 0:
                continue  # keep the fractional budget for later
            k = min(n_wanted, eligible.numel())
            rec["accum_frac"] -= k
            lowest = torch.topk(rec["utility"][eligible], k=k, largest=False).indices
            dead = eligible[lowest].long()
            self._recycle(rec, dead, opts)
            total += k
        self.total_recycled += total
        return total

    def _recycle(self, rec: dict, dead: torch.Tensor, optimizers: list) -> None:
        unit: CBPUnit = rec["unit"]
        k = int(dead.numel())
        median = rec["utility"].median()
        for m in unit.in_modules:
            std = 1.0 / math.sqrt(m.in_features)
            # index_copy_/index_fill_: `w[dead] = ...` SETITEM works, but
            # `w[dead].normal_()` would be a silent no-op (advanced indexing
            # returns a copy) -- the sketch had this latent bug.
            noise = torch.randn(k, m.in_features, device=m.weight.device,
                                dtype=m.weight.dtype)
            m.weight.index_copy_(0, dead, noise * std)
            reset_optimizer_state_slices_at(optimizers, m.weight, dead, dim=0)
            if m.bias is not None:
                m.bias.index_fill_(0, dead, 0.0)
                reset_optimizer_state_slices_at(optimizers, m.bias, dead, dim=0)
        unit.out_module.weight.index_fill_(1, dead, 0.0)
        reset_optimizer_state_slices_at(optimizers, unit.out_module.weight, dead, dim=1)
        rec["age"][dead] = 0
        rec["utility"][dead] = median
        rec["total_recycled"] += k

    # ------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return {
            "version": CBP_STATE_VERSION,
            "config": {
                "replacement_rate": self.replacement_rate,
                "maturity_threshold": self.maturity_threshold,
                "utility_decay": self.utility_decay,
            },
            "total_recycled": int(self.total_recycled),
            "units": [
                {
                    "name": r["unit"].name,
                    "utility": r["utility"].detach().cpu().clone(),
                    "age": r["age"].detach().cpu().clone(),
                    "accum_frac": float(r["accum_frac"]),
                    "total_recycled": int(r["total_recycled"]),
                }
                for r in self.records
            ],
        }

    def load_state_dict(self, sd: dict) -> None:
        if not isinstance(sd, dict) or int(sd.get("version", -1)) != CBP_STATE_VERSION:
            raise ValueError(f"cbp state version {sd.get('version')!r} != {CBP_STATE_VERSION}")
        cfg = sd.get("config") or {}
        mine = {"replacement_rate": self.replacement_rate,
                "maturity_threshold": self.maturity_threshold,
                "utility_decay": self.utility_decay}
        for key, value in mine.items():
            if float(cfg.get(key, value)) != float(value):
                raise ValueError(
                    f"cbp config changed between checkpoint and resume: {key} "
                    f"{cfg.get(key)!r} != {value!r} -- start a new run instead"
                )
        saved = sd.get("units") or []
        if [u["name"] for u in saved] != [r["unit"].name for r in self.records]:
            raise ValueError("cbp unit set changed between checkpoint and resume")
        for rec, su in zip(self.records, saved):
            utility = su["utility"].to(rec["utility"].device)
            age = su["age"].to(rec["age"].device)
            if utility.shape != rec["utility"].shape or age.shape != rec["age"].shape:
                raise ValueError(f"cbp unit {su['name']!r} changed shape between checkpoint and resume")
            rec["utility"].copy_(utility)
            rec["age"].copy_(age)
            rec["accum_frac"] = float(su["accum_frac"])
            rec["total_recycled"] = int(su["total_recycled"])
        self.total_recycled = int(sd.get("total_recycled", 0))

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Remove the forward hooks. Idempotent."""
        for h in self.handles:
            h.remove()
        self.handles.clear()

    remove_hooks = close


def reset_optimizer_state_slices_at(optimizers, param, indices, dim) -> None:
    """Reset `param`'s state slices in EVERY optimizer that holds it
    (the sketch's reset_optimizer_neuron_state, generalized)."""
    for opt in optimizers:
        if hasattr(opt, "reset_parameter_state"):  # an OptimizerStack
            opt.reset_parameter_state(param, indices, dim)
        else:
            reset_optimizer_state_slices(opt, param, indices, dim)


def build_cbp(model, cfg: dict | None) -> ContinualBackprop | None:
    """Build CBP from a `train.cbp` config section. Returns None when
    disabled (the default -- training is unchanged). Raises loudly on a
    malformed section, a missing model hook, or an empty selection."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"train.cbp: unknown keys {sorted(unknown)}")
    if not cfg.get("enabled", False):
        return None
    hook = getattr(model, "continual_backprop_units", None)
    if not callable(hook):
        raise ValueError(
            "train.cbp.enabled is true but the model defines no "
            "continual_backprop_units() hook"
        )
    units = normalize_units(hook())
    selected = select_units(units, include=cfg.get("include"), exclude=cfg.get("exclude"))
    return ContinualBackprop(
        selected,
        replacement_rate=float(cfg.get("replacement_rate", 1e-4)),
        maturity_threshold=int(cfg.get("maturity_threshold", 500)),
        utility_decay=float(cfg.get("utility_decay", 0.99)),
    )
