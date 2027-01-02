"""hrl/stages.py -- the three stage trainers (plan 4-6).

Stage A: oracle sensory + imitation warmup on demonstration sequences with
scheduled teacher-gaze mixing; the gaze loss supervises the PROPOSED
centers so it cannot vanish under full teacher forcing.

Stage B: DAgger. The learner rolls out (with decaying oracle intervention);
the teacher labels every visited state; shards aggregate in a bounded
store; the stage advances only on learner-only gates.

Stage C: PPO. Critic warmup on frozen-actor learner rollouts, then clipped
surrogate updates over sequence minibatches with GAE, terminal-vs-
truncation bootstrapping, auxiliary BC decay, and an optional sensing
freeze for the first `freeze_sensing_steps` updates.

Stages receive the WHOLE controller state dict; each keeps its counters in
state["a"|"b"|"c"] and bumps the global row counter state["step"] (rows
must be unique across stages for resume de-dup). A stage raises GateNotMet
when its budget is spent without its gates passing -- the controller turns
that into a FAILED run, never a silent advance.
"""

from __future__ import annotations

import copy
import fnmatch
import json
from dataclasses import dataclass
from typing import Optional

import torch

from .adapters import capabilities_of
from .batch import generalized_advantages, sequence_minibatches
from .data import ShardStore
from .evaluate import evaluate as evaluate_agent
from .objectives import weight_at, weighted_total
from .rollout import collect_rollout


class GateNotMet(RuntimeError):
    """A stage's budget was spent without its gates passing."""


# ------------------------------------------------------------------ context

@dataclass
class Ctx:
    """Everything a stage needs, built once by the controller."""

    cfg: dict                      # the hrl config section
    agent: torch.nn.Module
    env: object
    demo: Optional[object]         # DemoSource for Stage A (None -> live oracle)
    teacher: Optional[object]
    registry: object               # ObjectiveRegistry
    r: object                      # train.Runner (metrics + checkpoints)
    device: str
    run_dir: object

    @property
    def caps(self) -> dict:
        return capabilities_of(self.agent)


def _log(ctx: Ctx, state: dict, stage: str, iteration: int, row: dict) -> None:
    """Strict row: unknown keys are config errors (a typo must not vanish
    into DictWriter's extrasaction='ignore')."""
    allowed = set(ctx.r.fields) - {"step", "wall"}
    unknown = set(row) - allowed
    if unknown:
        raise ValueError(f"hrl row for stage {stage} has unknown columns {sorted(unknown)}")
    state["step"] = int(state.get("step", 0)) + 1
    ctx.r.step = state["step"]
    ctx.r.log({"stage": stage, "iteration": iteration, **row})


def _save(ctx: Ctx, state: dict, stage: str, opt: Optional[torch.optim.Optimizer]) -> None:
    # The stage's optimizer state lives in the stage slice so a resume
    # restores exactly the stage that was running.
    blob = copy.deepcopy(state)
    blob[stage]["opt"] = opt.state_dict() if opt is not None else None
    ctx.r.checkpoint(extra={"hrl": blob})


def _with_opt(state: dict, stage: str, opt: torch.optim.Optimizer) -> dict:
    blob = copy.deepcopy(state)
    blob[stage]["opt"] = opt.state_dict()
    return blob


def _restore_opt(st: dict, opt: torch.optim.Optimizer) -> None:
    if st.get("opt"):
        opt.load_state_dict(st["opt"])


def _freeze(agent: torch.nn.Module, patterns: list[str]) -> list[str]:
    """Set requires_grad=False on matching params; returns frozen names."""
    frozen = []
    for name, p in agent.named_parameters():
        if any(fnmatch.fnmatchcase(name, pat) for pat in patterns):
            if p.requires_grad:
                p.requires_grad_(False)
                frozen.append(name)
    return frozen


def _thaw(agent: torch.nn.Module, names: list[str]) -> None:
    for name, p in agent.named_parameters():
        if name in names:
            p.requires_grad_(True)


def _stage_optimizer(agent: torch.nn.Module, lr: float, wd: float,
                     only_patterns: Optional[list[str]] = None) -> torch.optim.Optimizer:
    params = [p for p in agent.parameters() if p.requires_grad] \
        if only_patterns is None else [
        p for n, p in agent.named_parameters() if p.requires_grad
        and any(fnmatch.fnmatchcase(n, pat) for pat in only_patterns)]
    if not params:
        raise ValueError("stage optimizer got zero parameters "
                         f"(only_patterns={only_patterns})")
    return torch.optim.Adam(params, lr=lr, weight_decay=wd)


KNOWN_GATES = {"min_validation_success", "min_val_return", "max_val_gaze_err",
               "min_holdout_acc", "min_holdout_balanced_acc", "min_holdout_macro_f1",
               "max_correction_rate", "min_improvement"}


def _check_gates(gates: dict, metrics: dict, where: str) -> None:
    """None | threshold. Known keys only -- a typo in a gate name is a
    config error, not a silently ignored condition."""
    unknown = set(gates) - KNOWN_GATES
    if unknown:
        raise ValueError(f"{where}: unknown gate(s) {sorted(unknown)} (known: {sorted(known)})")
    failed = []
    if gates.get("min_validation_success") is not None \
            and metrics.get("success", 0.0) < float(gates["min_validation_success"]):
        failed.append(f"success {metrics.get('success', 0.0):.3f} < {gates['min_validation_success']}")
    if gates.get("min_val_return") is not None \
            and metrics.get("return", -1e9) < float(gates["min_val_return"]):
        failed.append(f"return {metrics.get('return', -1e9):.3f} < {gates['min_val_return']}")
    if gates.get("max_val_gaze_err") is not None \
            and metrics.get("gaze_err", 1e9) > float(gates["max_val_gaze_err"]):
        failed.append(f"gaze_err {metrics.get('gaze_err', 1e9):.3f} > {gates['max_val_gaze_err']}")
    if gates.get("min_holdout_acc") is not None \
            and metrics.get("holdout_acc", 0.0) < float(gates["min_holdout_acc"]):
        failed.append(f"holdout_acc {metrics.get('holdout_acc', 0.0):.3f} < {gates['min_holdout_acc']}")
    if gates.get("min_holdout_balanced_acc") is not None \
            and metrics.get("holdout_balanced_acc", 0.0) < float(gates["min_holdout_balanced_acc"]):
        failed.append(f"holdout_balanced_acc {metrics.get('holdout_balanced_acc', 0.0):.3f} "
                      f"< {gates['min_holdout_balanced_acc']}")
    if gates.get("min_holdout_macro_f1") is not None \
            and metrics.get("holdout_macro_f1", 0.0) < float(gates["min_holdout_macro_f1"]):
        failed.append(f"holdout_macro_f1 {metrics.get('holdout_macro_f1', 0.0):.3f} "
                      f"< {gates['min_holdout_macro_f1']}")
    if gates.get("max_correction_rate") is not None \
            and metrics.get("correction", 0.0) > float(gates["max_correction_rate"]):
        failed.append(f"correction {metrics.get('correction', 0.0):.3f} > {gates['max_correction_rate']}")
    if gates.get("min_improvement") is not None \
            and metrics.get("improvement", -1e9) < float(gates["min_improvement"]):
        failed.append(f"improvement {metrics.get('improvement', -1e9):.3f} < {gates['min_improvement']}")
    if failed:
        raise GateNotMet(f"{where}: gate(s) not met: {'; '.join(failed)} "
                         f"(metrics: {metrics})")


def _eval_cols(m: dict) -> dict:
    """Evaluation metrics -> fixed-schema columns."""
    return {"val_return": round(m.get("return", 0.0), 6),
            "val_success": round(m.get("success", 0.0), 6),
            "val_ep_len": round(m.get("ep_len", 0.0), 6),
            "val_gaze_err": round(m.get("gaze_err", 0.0), 6),
            "correction_rate": round(m.get("correction", 0.0), 6)}


def _classification_metrics(logits: torch.Tensor, target: torch.Tensor,
                            valid_mask: Optional[torch.Tensor]) -> dict:
    """Holdout classification diagnostics. Raw accuracy alone is degenerate
    under class skew: a constant majority-class policy saturates it
    (hrl-stochsde ABLATION_RESULTS.md), so balanced accuracy / macro-F1 /
    per-action recall / predicted frequencies / logit variance are reported
    alongside. Classes with no support are excluded from the balanced and
    macro means (a class the data never shows cannot be "recalled")."""
    num_classes = logits.size(-1)
    pred = logits.argmax(-1)
    y = target.to(logits.device).long()
    if valid_mask is None:
        m = torch.ones(y.shape, dtype=torch.bool, device=logits.device)
    else:
        m = valid_mask.to(logits.device, dtype=torch.bool)
    p = pred.reshape(-1)[m.reshape(-1)]
    t = y.reshape(-1)[m.reshape(-1)]
    n = int(p.numel())
    acc = float((p == t).float().mean()) if n else 0.0
    recalls, f1s, supports = [], [], []
    for c in range(num_classes):
        tp = int(((p == c) & (t == c)).sum())
        sup, prd = int((t == c).sum()), int((p == c).sum())
        recalls.append(tp / sup if sup else 0.0)
        f1s.append(2 * tp / (2 * tp + (prd - tp) + (sup - tp)) if (sup or prd) else 0.0)
        supports.append(sup)
    present = [c for c in range(num_classes) if supports[c] > 0]
    flat = logits.reshape(-1, num_classes)
    return {
        "holdout_acc": acc,
        "holdout_balanced_acc": sum(recalls[c] for c in present) / max(1, len(present)),
        "holdout_macro_f1": sum(f1s[c] for c in present) / max(1, len(present)),
        "holdout_majority_acc": max(supports) / n if n else 0.0,
        "holdout_logit_var": float(flat.var(dim=0).mean()) if flat.size(0) > 1 else 0.0,
        "holdout_per_action_recall": recalls,
        "holdout_pred_freq": [int((p == c).sum()) / n if n else 0.0
                              for c in range(num_classes)],
    }


_HOLDOUT_SCALAR_COLS = ("holdout_balanced_acc", "holdout_macro_f1",
                        "holdout_majority_acc", "holdout_logit_var")
_HOLDOUT_LIST_COLS = ("holdout_per_action_recall", "holdout_pred_freq")


def _ho_row(ho: dict) -> dict:
    """New holdout columns for the metrics row (scalars rounded, per-action
    lists as JSON so the strict row schema stays flat)."""
    scalars = _HOLDOUT_SCALAR_COLS + ("sde_write_frac",)
    row = {k: round(ho[k], 6) for k in scalars if k in ho}
    row.update({k: json.dumps([round(v, 6) for v in ho[k]])
                for k in _HOLDOUT_LIST_COLS if k in ho})
    return row


def _bc_options(cfg: dict) -> dict:
    """actor_bc per-class loss weights (MANIFOLD_FIXES #2): None |
    "balanced" | [num_actions floats] from the stage config."""
    spec = cfg.get("actor_bc_class_weights")
    return {"actor_bc": {"class_weights": spec}} if spec is not None else {}


def _sde_kwargs(caps: dict, cfg: dict, progress: float, where: str) -> dict:
    """SDE routing knobs (MANIFOLD_FIXES #3). `sde_stochastic` (bool schedule)
    and `sde_write_gate` ([0,1] schedule) reach the agent as forward kwargs
    ONLY when it declares the sde_routing capability -- otherwise setting
    them is a config error, never a silently ignored kwarg. Holdout/eval
    paths always pass stochastic_sde=False, write_gate=0 explicitly."""
    spec_s = cfg.get("sde_stochastic")
    spec_w = cfg.get("sde_write_gate")
    if not caps.get("sde_routing"):
        if spec_s is not None or spec_w is not None:
            raise ValueError(f"{where}: sde_stochastic/sde_write_gate are set but "
                             "the agent does not declare the 'sde_routing' capability")
        return {}
    out = {}
    if spec_s is not None:
        out["stochastic_sde"] = weight_at(spec_s, progress) >= 0.5
    if spec_w is not None:
        out["write_gate"] = weight_at(spec_w, progress)
    return out


def _diag_row(agent, model_outputs) -> dict:
    """Agent-provided metrics-row columns (e.g. sde_write_frac). Absent hook
    or empty dict -> nothing, so dense/toy agents need no implementation."""
    diag = getattr(agent, "diagnostic_columns", None)
    return dict(diag(model_outputs)) if callable(diag) else {}


def _select_score(cfg: dict, combined: dict, default_key: str, where: str) -> float:
    """Stage-A checkpoint selection score. `selection_metric` overrides the
    default (live: success; offline: holdout_acc) with any logged holdout
    metric -- e.g. holdout_balanced_acc so a constant policy cannot win
    selection. A configured key that was never computed is a config error,
    not a silent 0.0."""
    key = cfg.get("selection_metric")
    if key is None:
        return float(combined.get(default_key, 0.0))
    if key not in combined:
        raise ValueError(f"{where}: selection_metric '{key}' is not among the "
                         f"eval metrics {sorted(combined)}")
    return float(combined[key])


def _holdout_metrics(ctx: Ctx) -> dict:
    """Held-out teacher-action accuracy + gaze error on the demo split."""
    if ctx.demo is None:
        return {}
    with torch.no_grad():
        batch = ctx.demo.holdout().to(ctx.device)
        out = ctx.agent.forward_sequence(
            batch.observations, batch.goals, actions=batch.actions,
            initial_state=batch.initial_state, reset_mask=batch.reset_mask,
            stochastic_gaze=False, stochastic_sde=False, write_gate=0.0,
        )
        m = {}
        m.update(_diag_row(ctx.agent, out))
        if batch.teacher_actions is not None:
            m.update(_classification_metrics(out["action_logits"],
                                             batch.teacher_actions, batch.valid_mask))
        if batch.teacher_gaze is not None and ctx.caps.get("gaze_policy") \
                and "policy_gaze_centers" in out:
            err = torch.linalg.norm(out["policy_gaze_centers"]
                                    - batch.teacher_gaze.to(ctx.device), dim=-1).mean(dim=-1)
            m["holdout_gaze_err"] = float((err * batch.valid_mask.to(ctx.device)).sum()
                                          / batch.valid_mask.sum().clamp(min=1))
    return m


# ------------------------------------------------------------------ stage A

def stage_a(ctx: Ctx, state: dict) -> None:
    """Oracle warmup. Needs a DemoSource (offline oracle episodes) or a
    teacher to drive live oracle collection."""
    st = state.setdefault("a", {})
    cfg = dict(ctx.cfg["stage_a"])
    epochs, bs = int(cfg["epochs"]), int(cfg["batch_sequences"])
    auto = bool(ctx.cfg.get("auto_advance", True))
    gates = dict(cfg.get("gates") or {})
    if auto and not gates:
        raise ValueError("stage_a: auto_advance needs at least one gate "
                         "(set auto_advance: false for fixed-budget research runs)")

    if ctx.demo is None:
        if ctx.teacher is None:
            raise ValueError("stage_a needs hrl.demo (oracle demonstrations) or a teacher")
        demo = _LiveOracleDemo(ctx)
    else:
        demo = ctx.demo

    opt = _stage_optimizer(ctx.agent, float(cfg["lr"]), float(cfg.get("weight_decay", 0.0)))
    _restore_opt(st, opt)
    objectives = list(ctx.cfg.get("objectives") or ["actor_bc"])
    weights = {"gaze_bc": cfg.get("gaze_weight", 1.0),
               "closure": cfg.get("closure_weight", 1.0)}
    mix_spec = cfg.get("teacher_gaze_mix", [1.0, 0.0])
    start_epoch = int(st.get("epoch", 0))
    best = dict(st.get("best") or {})

    for epoch in range(start_epoch + 1, epochs + 1):
        progress = (epoch - 1) / max(1, epochs - 1)
        mix = weight_at(mix_spec, progress)
        ctx.agent.train()
        total, grad_norm, n_batches = 0.0, 0.0, 0
        parts_sum: dict[str, float] = {}
        for seq in demo.sample_sequences(bs, step=epoch):
            seq = seq.to(ctx.device)
            out = ctx.agent.forward_sequence(
                seq.observations, seq.goals, actions=seq.actions,
                initial_state=seq.initial_state, reset_mask=seq.reset_mask,
                teacher_gaze=seq.teacher_gaze, teacher_mix=mix,
                stochastic_gaze=False,
                **_sde_kwargs(ctx.caps, cfg, progress, "stage_a"),
            )
            terms = ctx.registry.terms_for(objectives, ctx.caps, weights, "stage_a",
                                           options=_bc_options(cfg))
            loss, parts = weighted_total(terms, progress=progress, batch=seq,
                                         model_outputs=out, agent=ctx.agent, stage="a")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in ctx.agent.parameters() if p.requires_grad],
                float(cfg.get("grad_clip", 10.0))))
            opt.step()
            total += float(loss.detach())
            parts_sum = {k: parts_sum.get(k, 0.0) + v for k, v in parts.items()}
            n_batches += 1

        row = {"train_loss": round(total / max(1, n_batches), 6),
               "grad_norm": round(grad_norm, 6),
               "lr": float(f"{opt.param_groups[0]['lr']:.6g}"),
               **{k: round(v / max(1, n_batches), 6) for k, v in parts_sum.items()}}
        if n_batches:
            # training-mode WRITE fraction (the curriculum signal); on eval
            # epochs the deterministic holdout value below overwrites it.
            row.update(_diag_row(ctx.agent, out))
        st["epoch"] = epoch
        eval_every = int(cfg.get("eval_every", 1))
        if epoch % eval_every == 0 or epoch == epochs:
            ho = _holdout_metrics(ctx)
            row["holdout_acc"] = round(ho.get("holdout_acc", 0.0), 6)
            row.update(_ho_row(ho))
            if cfg.get("eval_live", True):
                m = evaluate_agent(ctx.agent, ctx.env,
                                   episodes=int(cfg.get("eval_episodes", 20)),
                                   max_steps=ctx.env.max_episode_steps, device=ctx.device,
                                   teacher=ctx.teacher)
                row.update(_eval_cols(m))
                score = _select_score(cfg, {**m, **ho}, "success", "stage_a")
                if score >= best.get("score", -1.0):
                    best = {"score": score, "metrics": {**m, **ho}, "epoch": epoch}
            else:
                # Offline Stage A: holdout metrics are the selection set;
                # live learner-only eval happens in Stage B/C.
                score = _select_score(cfg, ho, "holdout_acc", "stage_a")
                if score >= best.get("score", -1.0):
                    best = {"score": score, "metrics": dict(ho), "epoch": epoch}
        st["best"] = best
        _log(ctx, state, "a", epoch, row)
        _save(ctx, state, "a", opt)
        if auto and gates and st.get("best", {}).get("metrics"):
            try:
                _check_gates(gates, st["best"]["metrics"], "stage_a")
                st["gate_passed_at"] = epoch
                break
            except GateNotMet:
                if epoch == epochs:
                    raise
        ctx.r.chunk_stop(opt, extra={"hrl": _with_opt(state, "a", opt)})
    if auto and gates:
        _check_gates(gates, st.get("best", {}).get("metrics", {}), "stage_a")


class _LiveOracleDemo:
    """Stage A without an offline dataset: the teacher drives the env, so
    each collection IS an oracle episode set at the oracle's own state
    distribution (plan 4.1)."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def sample_sequences(self, n: int, step: int):
        return [collect_rollout(self.ctx.agent, self.ctx.env, self.ctx.teacher,
                                steps=self.ctx.env.max_episode_steps,
                                device=self.ctx.device, intervention_prob=1.0)]

    def holdout(self):
        return collect_rollout(self.ctx.agent, self.ctx.env, self.ctx.teacher,
                               steps=self.ctx.env.max_episode_steps,
                               device=self.ctx.device, intervention_prob=1.0)


# ------------------------------------------------------------------ stage B

def stage_b(ctx: Ctx, state: dict) -> None:
    """DAgger distribution correction (plan 5)."""
    st = state.setdefault("b", {})
    cfg = dict(ctx.cfg["stage_b"])
    max_iter = int(cfg["max_iterations"])
    auto = bool(ctx.cfg.get("auto_advance", True))
    gates = dict(cfg.get("gates") or {})
    if auto and not gates:
        raise ValueError("stage_b: auto_advance needs at least one gate")

    store = ShardStore(ctx.run_dir / "dagger", keep=int(cfg.get("shard_keep", 20)))
    opt = _stage_optimizer(ctx.agent, float(cfg["lr"]), float(cfg.get("weight_decay", 0.0)))
    _restore_opt(st, opt)
    objectives = [o for o in (ctx.cfg.get("objectives") or ["actor_bc"])
                  if o in ("actor_bc", "gaze_bc", "closure")]
    weights = {"gaze_bc": cfg.get("gaze_weight", 1.0),
               "closure": cfg.get("closure_weight", 1.0)}
    start = int(st.get("iteration", 0))
    best = dict(st.get("best") or {})
    state_template = (ctx.agent.initial_state(1, device="cpu")
                      if callable(getattr(ctx.agent, "initial_state", None)) else None)

    def state_from_dict(tensors, B):
        return type(state_template).from_dict(tensors) if state_template is not None else None

    for it in range(start, max_iter):
        progress = it / max(1, max_iter - 1)
        p_oracle = weight_at(cfg.get("oracle_action_probability", [0.5, 0.0]), progress)
        # 1. collect the learner's OWN states; the teacher labels every one.
        # Idempotent: a resumed rerun sees the iteration in the manifest and
        # reuses the shard instead of duplicating it.
        if not store.has_iteration(it):
            chunk = collect_rollout(
                ctx.agent, ctx.env, ctx.teacher,
                steps=int(cfg.get("rollout_steps", 256)), device=ctx.device,
                intervention_prob=p_oracle, want_bootstrap=False,
                act_kwargs=_sde_kwargs(ctx.caps, cfg, progress, "stage_b"))
            store.add(chunk, iteration=it, parent_checkpoint=f"stage_b_iter_{it}",
                      env_version=str(getattr(ctx.env, "version", "?")),
                      teacher_version=str(getattr(ctx.teacher, "version", "?")))
        # 2. train on the aggregated store (never fresh oracle trajectories).
        shards = store.load(state_from_dict, device=ctx.device)
        ctx.agent.train()
        total, grad_norm, n_batches = 0.0, 0.0, 0
        parts_sum: dict[str, float] = {}
        for _ in range(int(cfg.get("epochs_per_iteration", 2))):
            for seq in shards:
                for mb in sequence_minibatches(seq, int(cfg.get("batch_sequences", 4))):
                    out = ctx.agent.forward_sequence(
                        mb.observations, mb.goals, actions=mb.actions,
                        initial_state=mb.initial_state, reset_mask=mb.reset_mask,
                        teacher_gaze=mb.teacher_gaze, teacher_mix=0.0,
                        stochastic_gaze=False,
                        **_sde_kwargs(ctx.caps, cfg, progress, "stage_b"))
                    terms = ctx.registry.terms_for(objectives, ctx.caps, weights, "stage_b",
                                                   options=_bc_options(cfg))
                    loss, parts = weighted_total(terms, progress=progress, batch=mb,
                                                 model_outputs=out, agent=ctx.agent, stage="b")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        [p for p in ctx.agent.parameters() if p.requires_grad],
                        float(cfg.get("grad_clip", 10.0))))
                    opt.step()
                    total += float(loss.detach())
                    parts_sum = {k: parts_sum.get(k, 0.0) + v for k, v in parts.items()}
                    n_batches += 1
        # 3. learner-only eval + gates.
        row = {"train_loss": round(total / max(1, n_batches), 6),
               "grad_norm": round(grad_norm, 6),
               "lr": float(f"{opt.param_groups[0]['lr']:.6g}"),
               **{k: round(v / max(1, n_batches), 6) for k, v in parts_sum.items()}}
        m = evaluate_agent(ctx.agent, ctx.env, episodes=int(cfg.get("eval_episodes", 20)),
                           max_steps=ctx.env.max_episode_steps, device=ctx.device,
                           teacher=ctx.teacher)
        row.update(_eval_cols(m))
        st["iteration"] = it + 1
        score = m.get("success", 0.0)
        if score >= best.get("score", -1.0):
            best = {"score": score, "metrics": dict(m), "iteration": it + 1}
        st["best"] = best
        st["shards"] = [dict(s.__dict__) for s in store.manifest]
        _log(ctx, state, "b", it + 1, row)
        _save(ctx, state, "b", opt)
        if auto and gates:
            try:
                _check_gates(gates, m, "stage_b")
                st["gate_passed_at"] = it + 1
                break
            except GateNotMet:
                if it == max_iter - 1:
                    raise
        ctx.r.chunk_stop(opt, extra={"hrl": _with_opt(state, "b", opt)})
    if auto and gates:
        _check_gates(gates, st.get("best", {}).get("metrics", {}), "stage_b")


# ------------------------------------------------------------------ stage C

def stage_c(ctx: Ctx, state: dict) -> None:
    """PPO fine-tuning with critic warmup (plan 6)."""
    st = state.setdefault("c", {})
    cfg = dict(ctx.cfg["stage_c"])
    updates = int(cfg["updates"])
    auto = bool(ctx.cfg.get("auto_advance", True))
    gates = dict(cfg.get("gates") or {})
    gamma = float(cfg.get("gamma", 0.99))
    lam = float(cfg.get("gae_lambda", 0.95))
    freeze_steps = int(cfg.get("freeze_sensing_steps", 0))
    freeze_patterns = list(cfg.get("freeze_patterns") or [])
    start = int(st.get("update", 0))
    progress = start / max(1, updates - 1)  # warmup uses this; the update loop re-sets it

    # ---- critic warmup: learner rollouts, only the critic trains. A
    # frozen actor cannot be dragged by a miscalibrated critic's advantages.
    warmup_updates = int(cfg.get("critic_warmup_updates", 5))
    if start == 0 and warmup_updates > 0 and not st.get("critic_warmed"):
        saved = {n: p.requires_grad for n, p in ctx.agent.named_parameters()}
        for n, p in ctx.agent.named_parameters():
            p.requires_grad_("critic" in n)
        warm_opt = _stage_optimizer(ctx.agent, float(cfg["lr"]), 0.0,
                                    only_patterns=["*critic*"])
        for w in range(warmup_updates):
            chunk = collect_rollout(
                ctx.agent, ctx.env, ctx.teacher,
                steps=int(cfg.get("rollout_length", 128)), device=ctx.device,
                intervention_prob=0.0, want_bootstrap=True,
                potential_coef=float(cfg.get("potential_coef", 0.0)), gamma=gamma,
                act_kwargs=_sde_kwargs(ctx.caps, cfg, progress, "stage_c"))
            chunk = chunk.to(ctx.device)
            next_value = chunk.next_value.to(ctx.device) \
                if chunk.next_value is not None else torch.zeros(chunk.B, device=ctx.device)
            adv, ret = generalized_advantages(
                chunk, chunk.old_values, next_value, gamma=gamma, lam=lam)
            out = ctx.agent.forward_sequence(
                chunk.observations, chunk.goals, actions=chunk.actions,
                initial_state=chunk.initial_state, reset_mask=chunk.reset_mask,
                stochastic_gaze=False,
                **_sde_kwargs(ctx.caps, cfg, progress, "stage_c"))
            mask = chunk.valid_mask.to(ctx.device)
            vse = ((out["values"] - ret) ** 2 * mask).sum() / mask.sum().clamp(min=1)
            warm_opt.zero_grad(set_to_none=True)
            vse.backward()
            warm_opt.step()
            print(f"stage_c: critic warmup {w + 1}/{warmup_updates} "
                  f"value_loss={float(vse.detach()):.4f}", flush=True)
        for n, p in ctx.agent.named_parameters():
            p.requires_grad_(saved[n])
        st["critic_warmed"] = True

    # ---- PPO proper.
    frozen = _freeze(ctx.agent, freeze_patterns) if freeze_steps > start else []
    if frozen:
        print(f"stage_c: froze {len(frozen)} sensing parameter tensors "
              f"for the first {freeze_steps} updates", flush=True)
    opt = _stage_optimizer(ctx.agent, float(cfg["lr"]), float(cfg.get("weight_decay", 0.0)))
    _restore_opt(st, opt)
    objectives = ["ppo_clip", "value", "entropy"]
    objectives += [o for o in (ctx.cfg.get("objectives") or [])
                   if o in ("actor_bc", "gaze_bc", "closure")]
    weights = {"value": cfg.get("value_coef", 0.5),
               "entropy": cfg.get("entropy_coef", 0.01),
               "actor_bc": cfg.get("auxiliary_bc_weight", [0.1, 0.0]),
               "gaze_bc": cfg.get("gaze_bc_weight", [0.1, 0.0]),
               "closure": cfg.get("closure_weight", 1.0)}
    best = dict(st.get("best") or {})
    clip_eps = float(cfg.get("clip_epsilon", 0.2))
    target_kl = cfg.get("target_kl")
    b_best_return = float(st.get("b_best_return", 0.0))
    terms = ctx.registry.terms_for(objectives, ctx.caps, weights, "stage_c",
                                   options=_bc_options(cfg))

    for update in range(start + 1, updates + 1):
        progress = (update - 1) / max(1, updates - 1)
        if frozen and update > freeze_steps:
            n_frozen = len(frozen)
            _thaw(ctx.agent, frozen)
            frozen = []
            opt = _stage_optimizer(ctx.agent, float(cfg["lr"]),
                                   float(cfg.get("weight_decay", 0.0)))
            print(f"stage_c: unfroze {n_frozen} sensing parameters at update {update}",
                  flush=True)
        chunk = collect_rollout(
            ctx.agent, ctx.env, ctx.teacher,
            steps=int(cfg.get("rollout_length", 128)), device=ctx.device,
            intervention_prob=0.0, label_teacher=True, want_bootstrap=True,
            potential_coef=float(cfg.get("potential_coef", 0.0)), gamma=gamma,
            act_kwargs=_sde_kwargs(ctx.caps, cfg, progress, "stage_c"))
        chunk = chunk.to(ctx.device)
        next_value = chunk.next_value.to(ctx.device) \
            if chunk.next_value is not None else torch.zeros(chunk.B, device=ctx.device)
        adv, ret = generalized_advantages(chunk, chunk.old_values, next_value,
                                          gamma=gamma, lam=lam)
        mask = chunk.valid_mask.to(ctx.device)
        wmean = (adv * mask).sum() / mask.sum().clamp(min=1)
        wvar = (((adv - wmean) * mask) ** 2).sum() / mask.sum().clamp(min=1)
        chunk.advantages = (adv - wmean) / wvar.sqrt().clamp(min=1e-8)
        chunk.returns = ret

        ctx.agent.train()
        total = ppo_v = value_v = entropy_v = grad_norm = 0.0
        approx_kl = clip_frac = 0.0
        n_mbs = 0
        stop = False
        for _ in range(int(cfg.get("ppo_epochs", 4))):
            for mb in sequence_minibatches(
                    chunk, int(cfg.get("minibatches", 4)),
                    generator=torch.Generator().manual_seed(update)):
                out = ctx.agent.evaluate_actions(
                    mb.observations, mb.goals, mb.actions,
                    initial_state=mb.initial_state.detach(),
                    reset_mask=mb.reset_mask, stochastic_gaze=False,
                    **_sde_kwargs(ctx.caps, cfg, progress, "stage_c"))
                loss, parts = weighted_total(terms, progress=progress, batch=mb,
                                             model_outputs=out, agent=ctx.agent, stage="c",
                                             overrides={"ppo_clip": -1.0})
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in ctx.agent.parameters() if p.requires_grad],
                    float(cfg.get("max_grad_norm", 0.5))))
                opt.step()
                with torch.no_grad():
                    logp = out["action_log_prob"]
                    mb_mask = mb.valid_mask.to(logp.device)
                    approx_kl = float(((mb.old_log_prob.to(logp.device) - logp)
                                       * mb_mask).sum() / mb_mask.sum().clamp(min=1))
                    ratio = torch.exp(logp - mb.old_log_prob.to(logp.device))
                    clip_frac = float(((ratio - 1.0).abs() > clip_eps).float()
                                      .mul_(mb_mask).sum() / mb_mask.sum().clamp(min=1))
                total += float(loss.detach())
                ppo_v += -parts.get("ppo_clip", 0.0)
                value_v += parts.get("value", 0.0)
                entropy_v += parts.get("entropy", 0.0)
                n_mbs += 1
                if target_kl is not None and approx_kl > float(target_kl):
                    stop = True
                    break
            if stop:
                break

        with torch.no_grad():
            mflat = mask.flatten()
            y = ret.flatten()
            wy = (y * mflat).sum() / mflat.sum().clamp(min=1)
            var_y = (((y - wy) * mflat) ** 2).sum() / mflat.sum().clamp(min=1e-8)
            mse = ((((ret - chunk.old_values) ** 2).flatten()) * mflat).sum() \
                / mflat.sum().clamp(min=1)
            ev = 1.0 - float(mse) / max(float(var_y), 1e-8)

        row = {"train_loss": round(total / max(1, n_mbs), 6),
               "ppo_loss": round(ppo_v / max(1, n_mbs), 6),
               "value_loss": round(value_v / max(1, n_mbs), 6),
               "entropy": round(entropy_v / max(1, n_mbs), 6),
               "kl": round(approx_kl, 6), "clip_frac": round(clip_frac, 6),
               "explained_var": round(ev, 6), "grad_norm": round(grad_norm, 6),
               "lr": float(f"{opt.param_groups[0]['lr']:.6g}")}
        st["update"] = update
        if update % int(cfg.get("eval_every", 5)) == 0 or update == updates:
            m = evaluate_agent(ctx.agent, ctx.env, episodes=int(cfg.get("eval_episodes", 20)),
                               max_steps=ctx.env.max_episode_steps, device=ctx.device,
                               teacher=ctx.teacher)
            row.update(_eval_cols(m))
            m = {**m, "improvement": m.get("return", 0.0) - b_best_return}
            score = m.get("return", 0.0)
            if score >= best.get("score", -1e18):
                best = {"score": score, "metrics": dict(m), "update": update}
        st["best"] = best
        _log(ctx, state, "c", update, row)
        _save(ctx, state, "c", opt)
        if auto and gates and st["best"].get("metrics"):
            try:
                _check_gates(gates, st["best"]["metrics"], "stage_c")
                st["gate_passed_at"] = update
                break
            except GateNotMet:
                if update == updates:
                    raise
        ctx.r.chunk_stop(opt, extra={"hrl": _with_opt(state, "c", opt)})
    if auto and gates:
        _check_gates(gates, st.get("best", {}).get("metrics", {}), "stage_c")
