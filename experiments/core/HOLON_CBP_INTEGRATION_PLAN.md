# Architecture-agnostic HOLON + continual backprop integration

Status: draft implementation plan. No training behavior changes are implied by
this document.

## Goal and non-goals

Add two opt-in capabilities to the existing `core/train.py` engine:

1. Route disjoint, glob-selected portions of any `nn.Module` to HOLON while
   the remaining parameters stay on AdamW/Adam/SGD.
2. Run contribution-utility continual backpropagation (CBP) on model-declared
   feed-forward units, with optimizer-state repair, metrics, exact resume, and
   no architecture tests in core.

The first integration uses HOLON's **zero-hook iterable-parameter mode**. Full
module-mode KFAC is deferred: passing the whole model to `HOLON(model)` would
attach hooks and internal AdamW routing outside the engine's explicit ownership
rules. The public full-mode optimizer remains available for direct use.

Non-goals for the first patch:

- No cmHC-, MUX-, transformer-, or layer-name conditionals in core.
- No inference of `up/gate/down` relationships from module names.
- No CBP for attention matrices, embeddings, convolutions, or arbitrary neuron
  dimensions; the initial CBP protocol covers ordinary and gated linear MLPs.
- No in-place conversion of the completed `mux-cmhc-250m` run. Experiments warm
  start from its weights in new run directories with fresh optimizer/CBP state.

## Current constraints found in the tree

- `train.make_optimizer()` returns one torch optimizer. `run_pretrain()`,
  `run_phases()`, and `run_rl()` each call `zero_grad()`, global gradient
  clipping, and one `step()`.
- `train.param_groups` already provides first-match-wins name globs, per-group
  `weight_decay` and `lr_mult`, a required catch-all, and construction-time
  validation. Extend this mechanism rather than adding a second router.
- `Runner.checkpoint()` stores one `optimizer` payload. `chunk_stop()` uses the
  same path, so an optimizer-like composition can preserve the checkpoint API.
- Model `save_aux()`/`load_aux()` is for model-side state. CBP utility, ages,
  fractional replacement counters, and totals are trainer-side state and need a
  separate versioned payload.
- `train_part_names()` performs a train-mode, no-grad dry call in every process.
  The CBP sketch currently checks only `module.training`; used unchanged, that
  dry call would incorrectly advance utility and age. Hooks must also require
  `torch.is_grad_enabled()`.
- The usage sketch has undefined imports/functions and uses `Holon` although the
  implementation exports `HOLON`. Treat both sketches as algorithm references,
  not importable trainer modules.
- The latest run is `~/.local/share/llung/runs/mux-cmhc-250m` (20,874,852
  parameters; “250m” is its token budget). Its four trunk MLPs are
  `core.blocks.{0..3}.ff`: `ff.0` is the up projection and `ff.2` is the GELU
  down projection. This topology belongs in a `MuxLoop` adapter, never in core.

## Design

### 1. One optimizer-like training stack

Add `experiments/core/optimization.py` with an `OptimizerStack` that implements
the small optimizer protocol the engine already uses:

- `param_groups`: a stable, flattened view over all owned optimizers, so the
  existing epoch and per-block LR scheduling loops remain unchanged.
- `zero_grad(set_to_none=True)`: delegate to every optimizer.
- `step()`: call every optimizer once, then call CBP once. This ordering makes
  recycling impossible before gradient clipping or between microbatches.
- `state_dict()` / `load_state_dict()`: save a versioned named optimizer list,
  routing fingerprint, and optional CBP state.
- `metrics()`: return post-step CBP counters and per-algorithm LR diagnostics.
- `reset_parameter_indices()`: repair only the optimizer that owns a parameter.
- `close()`: remove CBP hooks and call `HOLON.close()` where applicable.

Keep the legacy fast path exact: without HOLON, mixed routing, or CBP,
`make_optimizer()` returns the same torch optimizer type and state schema as
today. Construct `OptimizerStack` only when a new feature needs it. Existing
configs and old resume files therefore retain their behavior.

All optimizers are stepped before CBP. Gradient clipping remains one global
call over `model.parameters()`, not one clip per optimizer.

### 2. Extend parameter routing, preserving old configs

Allow an optional `optimizer` and `options` on each `train.param_groups` rule:

```yaml
train:
  optimizer: adamw                 # fallback algorithm, as today
  param_groups:
    - match: "core.blocks.*.ff.*.weight"
      optimizer: holon
      weight_decay: 0.01
      lr_mult: 1.0
      options:
        momentum: 0.95
        hypergrad_lr: 0.06
        use_kfac: false
    - match: "*"
      optimizer: adamw             # may be omitted; inherits train.optimizer
      weight_decay: 0.01
      lr_mult: 1.0
```

Rules remain first-match-wins and are evaluated once at construction. Build one
named optimizer per rule that selects an algorithm; empty rules, uncovered
parameters, duplicate ownership, unknown algorithms/options, and unknown keys
fail loudly. A tied parameter appears once, following `named_parameters()`'s
existing de-duplication.

`train.lr`, phase LR, warmup, cosine schedule, and each rule's `lr_mult` retain
their current meanings for every algorithm. Do not allow `options.lr` or
`options.weight_decay`; those values must come from the scheduled group fields
so there is only one LR/decay authority.

For `optimizer: holon` without `param_groups`, preserve the simple whole-model
zero-hook form. For mixed mode, instantiate `HOLON` with the selected parameter
groups, never with the whole module. Initially reject `use_kfac: true` in the
engine integration instead of silently disabling it.

The ownership map `id(parameter) -> optimizer` is also used by CBP state repair.
This matters for the target model: HOLON owns MLP weights while AdamW owns MLP
biases and everything else, including embeddings, tied head, norms, cmHC gates,
feedback, and NextLat.

### 3. Model-declared CBP units

Add `experiments/core/continual_backprop.py`, generalized from
`models/cbp_holon.py`. Core consumes a small topology protocol; it does not
know how any model is named.

A model opting into CBP implements:

```python
def continual_backprop_units(self):
    return [
        {
            "name": "block_0.ff",
            "in": (self.block_0.ff[0],),       # or (up, gate)
            "out": self.block_0.ff[2],
        },
        # ...
    ]
```

Core normalizes each entry into a `CBPUnit`. Validation at `check()` and run
start requires:

- unique, nonempty unit names;
- one or two incoming `nn.Linear` modules and one outgoing `nn.Linear`;
- every incoming `out_features == out.in_features`;
- compatible devices and no shared/aliased parameters within or across managed
  units;
- trainable incoming/outgoing weights for every selected unit;
- every configured include/exclude glob to match at least one advertised unit.

CBP enabled on a model without the hook is a config error. An empty selection
is also an error. Unselected advertised units receive no hooks.

This protocol supports standard `(up, down)` and gated `(up, gate, down)` MLPs
while leaving architecture-specific discovery in the model plug-in. It also
makes partial-model experiments a config-only `include`/`exclude` operation.

### 4. Generic CBP mechanics

`ContinualBackprop` owns one record per selected unit:

- `utility[d_ff]`: EMA of `mean(abs(post_activation)) * ||W_out[:, i]||_2`;
- `age[d_ff]`: number of real training forward invocations;
- `accum_frac`: fractional `d_ff * replacement_rate` budget;
- `total_recycled` and per-unit totals for logging.

Install a pre-forward hook on each outgoing projection. The hook updates only
when `module.training and torch.is_grad_enabled()`. Thus validation, probes,
teacher forwards in eval mode, and `train_part_names()` dry calls do not mutate
CBP. Recurrent trunk calls and gradient-accumulation microbatches do count as
real invocations; replacement still occurs only once per optimizer step.

After every optimizer step:

1. Add `d_ff * replacement_rate` to each unit's `accum_frac`.
2. Select the lowest-utility units whose age meets `maturity_threshold`.
3. Reinitialize selected incoming weight rows with
   `Normal(0, 1/sqrt(fan_in))`; zero corresponding incoming biases.
4. Zero selected outgoing weight columns, making each recycled unit's immediate
   forward contribution exactly zero. Leave the outgoing bias unchanged.
5. Reset optimizer state slices for every changed parameter:
   incoming weight/bias along dimension 0, outgoing weight along dimension 1.
6. Preserve per-layer/per-parameter scalar state such as Adam step and HOLON
   `log_alpha`; those describe the whole matrix, not a recycled neuron. Zero
   same-shaped tensor slices, including AdamW `exp_avg`/`exp_avg_sq` and HOLON
   `buf`.
7. Reset selected ages, seed selected utilities at the unit median, subtract
   only the actual replacement count from `accum_frac`, and increment totals.

All mutation is under `torch.no_grad()` and uses the normal torch RNG, which is
already checkpointed. Do not reset whole optimizer states or recreate optimizer
objects.

### 5. Config surface

Defaults are disabled and reproduce current behavior:

```yaml
train:
  cbp:
    enabled: false
    include: ["*"]              # globs on model-advertised CBP unit names
    exclude: []
    replacement_rate: 1.0e-4   # fraction per unit per optimizer step
    maturity_threshold: 500    # real outgoing-projection training calls
    utility_decay: 0.99
```

Validate finite `0 <= replacement_rate`, nonnegative integer maturity, and
`0 <= utility_decay < 1`. A zero replacement rate is a useful hook/validation
smoke mode and must never recycle.

### 6. Trainer, metrics, and lifecycle changes

Refactor only the common optimizer seams in `run_pretrain()`, `run_phases()`,
and, if enabled there, `run_rl()`:

- construct the optimizer/stack through one `make_training_stack(model, train)`;
- keep the current LR schedule, accumulation, backward, and global clipping;
- call the stack's single `step()` after clipping;
- merge `stack.metrics()` into each row before `Runner.log()`;
- close the stack in `finally`, including exceptions and chunk stops.

For legacy raw torch optimizers, use the existing path and no new columns. When
CBP is enabled, add fixed columns from run start so resume headers are stable:

- `cbp_recycled`: replacements on this optimizer step;
- `cbp_recycled_total`: cumulative replacements;
- optionally `cbp_units`: selected unit count, constant but useful in exports.

For mixed optimizers, add `lr_holon` and `lr_adamw` (or a stable
`lr_<route-name>` per route) while retaining the legacy `lr` column. Existing
`train.guards` and `monitor.watch` can then guard either algorithm's LR or CBP
activity without new guard code.

Make `check()` construct and close the training stack so bad routes, invalid
HOLON options, missing CBP adapters, unmatched unit globs, and invalid topology
fail before launch. Its existing forward/backward checks remain no-grad-dry-call
safe and must leave ages/utilities untouched.

Add enabled core implementation files to run provenance/source snapshots, or
record equivalent immutable source hashes, so a run identifies the exact HOLON
and CBP code used.

## Checkpoint and resume contract

`OptimizerStack.state_dict()` should have a versioned shape such as:

```text
{
  format: "llung-optimizer-stack-v1",
  route_signature: [(algorithm, match, parameter names/shapes, options), ...],
  optimizers: [{name, algorithm, state}, ...],
  cbp: {version, config fingerprint, records, total_recycled} | null,
}
```

Each CBP record stores unit name, utility, age, fractional accumulator, and
replacement total on CPU-safe tensors. Loading verifies model topology and
configuration fingerprints before restoring tensors. Parameter ordering alone
is not a sufficient compatibility check.

Resume rules:

- Existing single-optimizer checkpoints load exactly as before.
- A stack checkpoint restores all optimizer states and CBP state before the next
  training step.
- Algorithm, route, selected-unit, shape, or CBP-config changes during in-place
  resume raise `ResumeError`; do not silently reinterpret state.
- `init.checkpoint` remains a **new-run warm start**: model weights load, old
  optimizer and trainer-plugin state do not.
- Add optional `init.restore_aux: true` for faithful continuation experiments.
  It restores only the engine checkpoint's model `aux` through the existing
  versioned `load_aux()` path, after model device placement. It does not restore
  old optimizer state, RNG, guards, metrics position, or CBP state.

The last point matters for `MuxLoop`: weight-only warm starts omit LoopRig
whitener/router EMAs and counters. All comparison arms should either restore
the same aux state or explicitly choose the same weight-only reset.

A chunk/resume cycle with HOLON + CBP must match an uninterrupted CPU run
bit-for-bit, excluding established display-only/probe fields. This verifies
weights, HOLON momentum/hypergradient state, AdamW moments, CBP utility/age and
fractional budgets, RNG, curriculum position, and recycled totals together.

## `MuxLoop` adapter and initial experiment

Add only this architecture knowledge to `experiments/models/mux_loop.py`:

```python
def continual_backprop_units(self):
    return [
        {"name": f"core.blocks.{i}.ff", "in": (block.ff[0],), "out": block.ff[2]}
        for i, block in enumerate(self.core.blocks)
    ]
```

For the first real test, route only the eight trunk MLP weight matrices to
HOLON. Keep attention, relative bias, embeddings/lm head, all 1-D parameters,
cmHC, feedback, and heads on AdamW. Select the same four MLPs for CBP. Later
HOLON attention routing can be changed through globs without touching core.

Start a **new** run from:

```yaml
init:
  checkpoint: /home/leigh/.local/share/llung/runs/mux-cmhc-250m/checkpoints/latest.pt
  strict: true
  restore_aux: true

task:
  # Copy mux-cmhc-250m's task settings, except use the intended phase from step 1.
  ntp_steps: 0

train:
  optimizer: adamw
  lr: 1.5e-4
  phases:
    - {name: nextlat, lr: 1.5e-4, blocks: [[4, 1000]],
       warmup_steps: 50, lr_schedule: cosine, fast_warm_steps: 20}
  param_groups:
    - {match: "core.blocks.*.ff.*.weight", optimizer: holon,
       lr_mult: 1.0, weight_decay: 0.01,
       options: {use_kfac: false, momentum: 0.95, hypergrad_lr: 0.06}}
    - {match: "*", optimizer: adamw, lr_mult: 1.0, weight_decay: 0.01}
  cbp:
    enabled: true
    include: ["core.blocks.*.ff"]
    replacement_rate: 1.0e-4
    maturity_threshold: 500
    utility_decay: 0.99
```

The shown LR is deliberately a conservative first smoke setting, not an
endorsement of the sketch's `1e-3` HOLON LR. Tune `lr_mult` only after the mixed
stack is stable. With `d_ff=512`, `replacement_rate=1e-4` accumulates 0.0512
replacement per layer per optimizer step; actual recycling begins only after
the maturity gate. Since age counts forward calls, NTP-only and recurrent K=4
phases reach that gate at different wall-step counts.

Do not reuse the completed run directory or attempt `resume` on its `DONE` run.

## Implementation sequence

### P0 — Turn sketches into tested core primitives — DONE

- `experiments/core/optimization.py`: `OptimizerStack` (flattened LR-view
  `param_groups`, delegated `zero_grad`, all-optimizers-then-CBP `step()`,
  versioned `state_dict` with route fingerprint, `owner_of`/`reset_parameter_state`,
  `metrics()`, idempotent `close()`), plus the generic
  `reset_optimizer_state_slices` state-repair primitive (AdamW moments,
  HOLON `buf`; per-parameter scalars like `step`/`log_alpha` preserved).
- `experiments/core/continual_backprop.py`: model-declared unit protocol
  (`continual_backprop_units()` -> `{name, in, out}`), `normalize_units` /
  `select_units` validation, `ContinualBackprop` (utility EMA
  `mean(|h|)*||W_out[:,i]||`, invocation-based age, fractional
  replacement budget, maturity gate), versioned state I/O, `build_cbp`
  config entry. Hooks fire only under `training and grad-enabled`.
- `experiments/core/holon_usage_example.py`: rewritten as a self-contained
  runnable demo (was dangling-import pseudocode); shows a live recycling
  event on a toy looped trunk.
- `experiments/models/cbp_holon.py`: now a thin compatibility wrapper over
  the core modules (same public names).
- Tests: `core/tests/test_continual_backprop.py` (20) +
  `core/tests/test_optimization.py` (15), CPU-only, all deterministic.

Bugs found by the tests and fixed (each a general lesson):
1. **The sketch's recycling never mutated anything**: `w[dead_idx]` /
   `w[:, dead_idx]` are advanced-index COPIES, so the sketch's
   `.normal_()` / `.zero_()` were silent no-ops. Fixed with
   `index_copy_` / `index_fill_`.
2. **Hook + `@torch.no_grad` defeats grad-gating**: a no_grad-decorated
   hook sees `is_grad_enabled()==False` always, so the
   `train_part_names()` dry-call protection can never fire. Gate first in
   the caller's context, then compute under `no_grad`.
3. **`Optimizer.state_dict()` shares tensor storage** with the live
   optimizer: loading it into a second in-process optimizer aliases state
   (post-restore updates bleed across instances). The engine is safe
   (checkpoints are `torch.save`d immediately, which serializes); tests
   must route state through disk to mirror engine semantics.
4. `torch.median` picks the LOWER middle element for even sizes (utility
   re-seeding is 7 for range(16), not 7.5).

### P1 — Mixed optimizer construction — DONE

- `optimization.build_mixed_stack(named_params, tr, base_optimizer)`:
  per-rule `optimizer` (adam | adamw | sgd | holon; default
  `train.optimizer`) and holon-only `options`, validated against the
  live `HOLON.__init__` signature (inspect-derived allow-list, so it
  cannot drift). One named `Route` per rule (`holon`, `adamw`,
  `adamw_2`, ...); first-match-wins; empty rule / uncovered param /
  unknown algorithm / unknown rule or option keys / banned authority
  keys (`options.lr|weight_decay|params`) / `use_kfac: true` all raise
  loudly. `lr_mult`/`weight_decay` ride on the group the engine already
  schedules.
- `train.make_optimizer` dispatches: any rule selecting a non-fallback
  algorithm or carrying options -> `OptimizerStack`; otherwise the
  legacy single torch optimizer, byte-identical schema (old checkpoints
  load unchanged). Engine call sites untouched: the stack speaks
  `param_groups` (flattened, LR-schedulable), `zero_grad`, one `step`,
  versioned `state_dict` with a route fingerprint.
- Single LR authority guard: a holon route whose bucket holds a 1-D or
  min-dim-<4 matrix raises (HOLON's internal AdamW fallback would be a
  second, unscheduled LR) -- route weights only, e.g.
  `core.blocks.*.ff.*.weight`.
- Tests: `core/tests/test_mixed_optimizers.py` (22): legacy fast path,
  disjoint ownership, tied parameters, first-match wins, route-name
  dedup, all validation errors, scheduled LR per route incl. per-block
  phase reset, checkpoint round-trip, end-to-end pretrain + phases runs.

Deviation from the plan text: construction errors surface at run start
(like today's `param_groups` errors); wiring the stack into `check()`
is deferred to P2 with the rest of the trainer integration.

### P2 — Engine and persistence integration — DONE

- `make_training_stack(model, tr)`: the single construction site behind
  `run_pretrain` / `run_phases` / `run_rl` -- P1 routing plus CBP via
  `build_cbp`. Legacy configs (no cbp) still get the raw torch optimizer;
  CBP wraps one route named after `train.optimizer`.
- Fixed metrics columns from run start: `lr_<route>` per stack route
  (alongside the legacy `lr`) and `cbp_recycled` / `cbp_recycled_total` /
  `cbp_units` when CBP is on; `optimization.planned_route_names(tr)`
  derives the names through the same `_compiled_rules` validation, so
  headers and construction cannot drift apart. Values merge from
  `stack.metrics()` in every mode's row.
- Lifecycle: modes register the stack on `Runner.training_opt`;
  `Runner.close()` (always reached from `execute()`'s finally, incl.
  chunk stops, guard trips and FAILED runs) removes CBP hooks / closes
  HOLON.
- `check()` builds and closes the real stack: bad routes, invalid holon
  options, a missing model CBP hook, or unmatched include/exclude globs
  fail before launch; the report names the routes.
- Resume: optimizer-state load errors (route/algorithm/param-count
  fingerprint, CBP config/unit/shape changes) convert to `ResumeError`
  (user error, no FAILED sentinel). Chunked+resumed mixed/CBP runs
  reproduce uninterrupted runs bit-for-bit (new parity test).
- `init.restore_aux: true`: a NEW warm-started run may adopt the
  checkpoint's model-side aux (save_aux/load_aux); default stays
  weights-only.
- Provenance: meta.json `core_impl` records sha256 of
  holon_optimizer.py / optimization.py / continual_backprop.py.
- Tests: `core/tests/test_stack_integration.py` (12): columns, recycling
  totals, mixed+CBP values, chunk/resume parity, route & CBP-config
  rejection, restore_aux (continues vs weights-only), check()
  validation, provenance hashes, guard-trip exception path.

### P3 — `MuxLoop` opt-in and smoke configs — DONE

- `MuxLoop.continual_backprop_units()`: advertises the four trunk MLPs
  (`core.blocks.{i}.ff`: `ff.0` up, `ff.2` down, d_ff=512) -- validated
  by `normalize_units` in a unit test; partial-model recycling is now a
  config-only include/exclude operation.
- Toy adapters in `core/tests/toy_models.py`: `CBPProbe` (standard MLP,
  added in P2) and `GatedCBPProbe` (up/gate/down) -- the engine test
  proves the gated protocol recycles through a real run.
- `core/tests/test_mux_loop.py::test_holon_cbp_smoke_run`: the real
  tiny MuxLoop (3-phase curriculum, cmHC rig, NextLat head) through the
  full stack -- HOLON on `core.blocks.*.ff.*.weight`, AdamW elsewhere,
  CBP on the same MLPs -- to DONE with `lr_holon`/`lr_adamw`/`cbp_*`
  columns live and recycling totals > 0.
- `experiments/configs/mux-cmhc-250m-holon-cbp-warmstart-hostbound.yaml`:
  the P4 arm-D experiment as a config -- warm start from the completed
  run (`restore_aux: true`), `ntp_steps: 0` (starts in the loop phase),
  holon-on-MLP-matrices routing, CBP rate 1e-4 / maturity 500.
  `cli.py check` passes on the host GPU: 173 tensors / 42.9M values load
  (only the 4 expected `engram_slot` keys stay at init -- the checkpoint
  predates them, so `strict: false` with the reason documented),
  `optimizer: OptimizerStack(holon, adamw)` validated on the 21M-param
  model, finite val_loss 8.42.
- `core/tests/test_configs.py`: the host-bound exclusion generalizes to
  `*-hostbound.yaml` (the old v36 prefix rule is kept).

### P4 — Controlled target-run experiment — LAUNCHED

Smoke phase + checkpoint verification complete; report at
`core/HOLON_CBP_P4_SMOKE.md`. Summary:

- Arm configs A/B/C created (D was P3's); `cli.py check` passes on all
  four on the host GPU. Full arms launched sequentially (detached) by
  `scripts/p4-launch-arms.sh` -> `~/.local/share/llung/runs/p4-arm{A..D}`,
  log `~/.local/share/llung/runs/p4-launch.log`.
- Checkpoint-state verification (the explicit deliverable): the arm D
  smoke checkpoint carries `optimizer.format="llung-optimizer-stack-v1"`
  with the holon route's `buf`/`log_alpha` state (8 matrices, 1.05M
  params), the adamw route's moments (122 tensors), and the versioned
  CBP payload (per-unit `utility[512]`/`age[512]`/budget, config
  fingerprint, `total_recycled`) alongside model/aux/rng; it loads into
  a fresh stack, and a 5-step `--resume` continued exactly (counter
  carried over, loss improving). Durable regression test added.
- Smoke (25 steps, reduced maturity 20): all arms finite and stable;
  HOLON overhead <8% step time, peak memory identical; first recycling
  at step 20 exactly as the fractional budget predicts.
- Pre-existing quirk noted: execute()'s final post-DONE checkpoint is
  weights-only and rewrites `step_{N}.pt` on checkpoint-boundary ends —
  harmless for resume, engine fix deferred.

Analysis (after the arms finish) per the report's checklist: val_loss +
NextLat/routing trajectories vs the matched AdamW control, grad-norm
stability around recycling events, cost deltas, CBP count sanity.

## Test matrix and acceptance criteria

Unit tests:

1. Legacy optimizer type, groups, LR schedule, and state dict remain unchanged.
2. Mixed routes cover every parameter exactly once; globs and options fail loudly.
3. HOLON and AdamW both update finite toy parameters; HOLON state round-trip
   gives the same subsequent update.
4. CBP updates utility/age on real training forwards only; eval and no-grad dry
   calls are side-effect free.
5. Repeated recurrent calls advance age, while replacement occurs once per stack
   step, including with gradient accumulation.
6. Forced low-utility replacement changes only selected rows/columns, zeros
   outgoing columns and incoming biases, preserves all other values, and resets
   age/utility correctly.
7. AdamW and HOLON same-shaped state slices are zeroed only at selected indices;
   scalar `step`/`log_alpha` state survives.
8. Fractional budgets, zero rate, immature units, include/exclude, malformed
   units, and parameter aliases behave explicitly.
9. All installed hooks are removed on normal completion and exceptions.

Integration tests:

1. Tiny mixed HOLON+AdamW+CBP runs reach `DONE` with finite losses and stable
   metric headers.
2. Chunked/resumed execution matches uninterrupted execution on CPU.
3. Legacy checkpoints resume; changed mixed routes fail; new-run warm starts do
   not load old optimizer/CBP state.
4. `init.restore_aux` restores MuxLoop aux on the target device and default
   weight-only behavior remains unchanged.
5. `cli.py check` catches invalid optimizer and CBP configurations before launch.
6. Full existing core suite remains green; run relevant model tests as well.

Feature-complete acceptance:

- No architecture names or cmHC/MUX imports in core.
- Disabled features produce no behavior, checkpoint-schema, or metrics changes.
- HOLON can be enabled on arbitrary glob-selected matrices without CBP.
- CBP can run with AdamW alone or a mixed optimizer stack.
- CBP state and all optimizer state survive chunk/resume exactly.
- The latest-run MLP-only experiment launches from a new config with no custom
  training driver.

## Risks and deliberate deferrals

- **Plasticity shock:** zero outgoing columns bounds the immediate effect but
  does not guarantee beneficial learning. Require the AdamW+CBP control arm and
  monitor loss around every recycling event.
- **Different age semantics:** looped models invoke an MLP many times per step.
  Age is intentionally invocation-based; replacement rate is step-based. Log
  enough information to interpret both.
- **HOLON cost:** polar iterations and hypergradient operations can increase
  step time and memory. Compare wall time/peak memory, not just loss per step.
- **State repair:** resetting whole HOLON/AdamW state would damage surviving
  neurons. Only same-shaped slices are cleared; matrix-level hypergradient state
  remains intact.
- **KFAC + CBP:** scoped KFAC covariance/preconditioner repair is not included.
  Enable it only after defining how recycling updates relevant covariance rows,
  columns, caches, and global KFAC step state.
- **Resume changes:** adding metrics or changing routes mid-run is incompatible
  with the current stable-header contract. Start a new warm-started run instead.
