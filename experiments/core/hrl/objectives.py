"""hrl/objectives.py -- named, capability-gated loss terms (plan 2.4).

The registry is the extension point for future representation objectives
(ALLO/Laplacian): register a term consuming readout_seq / agent_states /
actions / reset masks and every stage picks it up -- the stage trainers
never hard-code a loss list. A term declares the capabilities it needs;
`terms_for` filters by the agent's map so a dense baseline runs the same
stages with gaze/closure terms silently absent.

Weight schedules: a float is constant; a [start, end] pair is linear in
the stage progress passed to `weighted_total`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from .batch import SequenceBatch


class ObjectiveTerm:
    """One named loss. `compute` returns a SCALAR tensor given the batch
    and the agent's sequence outputs (what forward_sequence /
    evaluate_actions return)."""

    name: str = "?"
    required_capabilities: frozenset = frozenset()

    def compute(self, *, batch: SequenceBatch, model_outputs: dict,
                agent, stage: str, options: Optional[dict] = None) -> torch.Tensor:
        """Return a SCALAR loss. `options` carries per-stage config the
        term declared in the registry call (e.g. ActorBC's class_weights)."""
        raise NotImplementedError


def weight_at(spec, progress: float) -> float:
    """float -> constant; [start, end] -> linear over stage progress."""
    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValueError(f"weight schedule must be [start, end], got {spec!r}")
        lo, hi = float(spec[0]), float(spec[1])
        return lo + (hi - lo) * min(1.0, max(0.0, progress))
    return float(spec)


@dataclass
class WeightedTerm:
    term: ObjectiveTerm
    weight_spec: object
    options: dict | None = None  # per-stage term config (see terms_for)

    def weight(self, progress: float) -> float:
        return weight_at(self.weight_spec, progress)


class ObjectiveRegistry:
    """name -> term, with capability filtering per stage."""

    def __init__(self, terms: Sequence[ObjectiveTerm] = ()):
        self._terms: dict[str, ObjectiveTerm] = {}
        for term in terms:
            self.register(term)

    def register(self, term: ObjectiveTerm) -> None:
        if not term.name or term.name in self._terms:
            raise ValueError(f"objective term name missing or duplicate: {term.name!r}")
        self._terms[term.name] = term

    def terms_for(self, wanted: Sequence[str], capabilities: dict[str, bool],
                  weights: dict[str, object], where: str,
                  options: Optional[dict] = None) -> list[WeightedTerm]:
        """Resolve a stage's term list against capabilities. Unknown names
        and unmet capabilities are config errors -- never silent skips.
        `weights` maps term name -> float | [start, end] schedule; a term
        without an entry uses weight 1.0. `options` maps term name ->
        dict of per-stage term config (passed to compute as `options`)."""
        options = options or {}
        out = []
        for name in wanted:
            if name not in self._terms:
                raise ValueError(f"{where}: unknown objective '{name}' "
                                 f"(registered: {sorted(self._terms)})")
            term = self._terms[name]
            missing = sorted(set(term.required_capabilities) - {k for k, v in capabilities.items() if v})
            if missing:
                raise ValueError(f"{where}: objective '{name}' requires capabilities {missing} "
                                 f"the agent does not declare")
            out.append(WeightedTerm(term, weights.get(name, 1.0),
                                    dict(options.get(name) or {})))
        return out


# The registry holds terms; per-stage weights travel with the stage config,
# so one registered term serves every stage with different weights.


# --------------------------------------------------------------- built-ins


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return values.mean()
    m = mask.to(device=values.device, dtype=values.dtype)
    if m.shape != values.shape:
        m = m.expand_as(values)
    return (values * m).sum() / m.sum().clamp(min=1.0)


class ActorBC(ObjectiveTerm):
    """Behavior cloning of the teacher's action at every visited state.

    `options["class_weights"]` (stage config `actor_bc_class_weights`)
    breaks a majority-class collapse (MANIFOLD_FIXES #2): "balanced"
    reweights each class inversely to its frequency in the VALID batch
    labels; a list of num_actions floats sets fixed weights. Only the LOSS
    is reweighted -- holdout metrics stay unweighted so the two stay
    comparable."""

    name = "actor_bc"

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        if batch.teacher_actions is None:
            raise ValueError("actor_bc needs batch.teacher_actions (DAgger/oracle labels)")
        logits = model_outputs["action_logits"]
        expert = batch.teacher_actions.long()
        losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), expert.reshape(-1), reduction="none"
        ).reshape(logits.shape[:-1])
        spec = (options or {}).get("class_weights")
        if spec is not None:
            losses = losses * self._example_weights(spec, expert, batch.valid_mask, logits)
        return _masked_mean(losses, batch.valid_mask)

    @staticmethod
    def _example_weights(spec, expert, valid_mask, logits):
        num_classes = logits.size(-1)
        device, dtype = logits.device, logits.dtype
        flat = expert.reshape(-1).to(device)
        if isinstance(spec, str):
            if spec != "balanced":
                raise ValueError(f"actor_bc class_weights: unknown mode {spec!r} "
                                 "(expected 'balanced' or a list of floats)")
            if valid_mask is None:
                m = torch.ones(flat.shape, dtype=torch.bool, device=device)
            else:
                m = valid_mask.reshape(-1).to(device=device, dtype=torch.bool)
            counts = torch.bincount(flat[m], minlength=num_classes).to(dtype)
            total = m.sum().to(dtype).clamp(min=1.0)
            cls_w = torch.where(counts > 0,
                                total / (num_classes * counts.clamp(min=1.0)),
                                torch.zeros_like(counts))
            return cls_w[flat].reshape(expert.shape)
        weights = torch.as_tensor(spec, dtype=dtype, device=device)
        if weights.numel() != num_classes:
            raise ValueError(f"actor_bc class_weights list has {weights.numel()} "
                             f"entries, expected num_actions={num_classes}")
        return weights[flat].reshape(expert.shape)


class GazeBC(ObjectiveTerm):
    """Supervise the PROPOSED fixation centers (policy_gaze_centers), never
    the teacher-mixed observed ones -- under full teacher forcing the
    observed centers are all teacher and the loss would vanish (plan 4.2)."""

    name = "gaze_bc"
    required_capabilities = frozenset({"gaze_policy"})

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        if batch.teacher_gaze is None:
            return model_outputs["action_logits"].new_zeros(())
        centers = model_outputs["policy_gaze_centers"]
        target = batch.teacher_gaze.to(device=centers.device, dtype=centers.dtype)
        if target.shape != centers.shape:
            raise ValueError(f"teacher_gaze {tuple(target.shape)} != policy_gaze_centers "
                             f"{tuple(centers.shape)}")
        per_step = F.smooth_l1_loss(centers, target, beta=0.05, reduction="none").mean(dim=-1)
        # (T,B,K) vs (T,B): the valid mask broadcasts over fixations.
        return _masked_mean(per_step, batch.valid_mask.unsqueeze(-1))


class ValueMSE(ObjectiveTerm):
    name = "value"

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        if batch.returns is None:
            raise ValueError("value objective needs batch.returns (run GAE first)")
        err = F.mse_loss(model_outputs["values"], batch.returns.to(model_outputs["values"].dtype),
                         reduction="none")
        return _masked_mean(err, batch.valid_mask)


class PPOClip(ObjectiveTerm):
    """Clipped surrogate on the ACTION policy only. Gaze/internal-operator
    log-probs never enter the ratio without a deliberate joint objective
    (plan 6.3)."""

    name = "ppo_clip"

    def __init__(self, clip_epsilon: float):
        self.clip_epsilon = float(clip_epsilon)

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        if batch.old_log_prob is None or batch.advantages is None:
            raise ValueError("ppo_clip needs old_log_prob + advantages")
        logp = model_outputs["action_log_prob"]
        ratio = torch.exp(logp - batch.old_log_prob.to(logp.dtype))
        adv = batch.advantages.to(logp.dtype)
        surr = torch.minimum(ratio * adv,
                             ratio.clamp(1 - self.clip_epsilon, 1 + self.clip_epsilon) * adv)
        return _masked_mean(surr, batch.valid_mask)  # maximized: weight is negative


class EntropyBonus(ObjectiveTerm):
    name = "entropy"

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        return _masked_mean(model_outputs["action_entropy"].float(), batch.valid_mask)


class ClosureReg(ObjectiveTerm):
    """Small closure regularizers kept separate from task objectives."""

    name = "closure"
    required_capabilities = frozenset({"closure_regularizers"})

    def __init__(self, kl: float = 1e-3, criticality: float = 1e-2, usage: float = 1e-3):
        self.kl, self.criticality, self.usage = float(kl), float(criticality), float(usage)

    def compute(self, *, batch, model_outputs, agent, stage, options=None):
        return (self.kl * model_outputs["closure_kl"]
                + self.criticality * model_outputs["closure_crit"]
                + self.usage * model_outputs["usage_loss"])


def default_registry() -> ObjectiveRegistry:
    """The built-in term set (plan 2.4's initial list, minus the future
    ALLO/Laplacian terms which register here without stage changes)."""
    return ObjectiveRegistry(
        [ActorBC(), GazeBC(), ValueMSE(), PPOClip(0.2), EntropyBonus(), ClosureReg()]
    )


def weighted_total(terms: list[WeightedTerm], *, progress: float, batch, model_outputs,
                   agent, stage: str, overrides: Optional[dict[str, float]] = None) -> tuple[torch.Tensor, dict]:
    """Sum weight(term, progress) * term.compute(...). `overrides` maps term
    name -> weight, replacing the spec (used for PPO's negative surrogate
    and decaying aux BC). Returns (loss, {name: float} parts for metrics)."""
    total = None
    parts: dict[str, float] = {}
    for wt in terms:
        value = wt.term.compute(batch=batch, model_outputs=model_outputs, agent=agent,
                                stage=stage, options=wt.options)
        w = float(overrides.get(wt.term.name, wt.weight(progress))) if overrides else wt.weight(progress)
        weighted = w * value
        total = weighted if total is None else total + weighted
        parts[wt.term.name] = float(value.detach())
    if total is None:
        raise ValueError("no objective terms resolved")
    return total, parts
