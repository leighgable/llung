# experiments/ — agent orientation

You are probably here to train or evolve the looping-latent architecture
(MuxLM + cmHC router + latent loop). This file is the map. **Read it
first, then read whole files with the `read` tool** — do not page
through sources with `sed -n 'A,Bp'` chains; that is the #1 way agents
burn their per-turn tool budget and start re-reading the same ranges in
loops.

## The one-paragraph model

`core/train.py` is the whole trainer: architecture-agnostic, driven by
ONE `config.yaml` through `core/cli.py`. A run is a directory under the
runs dir with `config.yaml`, `metrics.csv` (one row per step, flushed),
`checkpoints/`, `DONE`/`FAILED`/`CHUNKED` sentinels. Models are
plug-ins (`model.factory: file.py:Name`), tasks are plug-ins
(`task.factory`). The v36 looping-latent stack is pre-wired:

- `core/train.py`   engine: phases, param_groups, guards, resume/chunks
- `core/cli.py`     the ONLY entry point you need (commands below)
- `tasks/matched_code.py`  data (windows, JEPA pairs, baselines, probes)
- `models/mux_loop.py`     MuxLM + loop rig + heads, ONE nn.Module
- `models/looprig.py`      whitener / router-center / Mann damping
- `models/jepa_pair.py`, `models/nextlat_simplicial.py`  the two heads
- `configs/mux-cmhc-toy64-v36-{p1,p2}.yaml`  the working reference config
- `../experiments/core/V36_CORE_INTEGRATION_PLAN.md`  the full design doc
- `core/tests/`     property tests; run them before claiming anything works

## cli.py (all you need day-to-day)

```
python core/cli.py check  <config-or-run>      # dry-run; ALWAYS first
python core/cli.py run    <config> --run-dir <dir> [--resume]
python core/cli.py launch <run>                # detached; auto-resumes CHUNKED
python core/cli.py resume <run>                # continue CHUNKED/FAILED/DEAD
python core/cli.py status <run>                # state + alerts + last rows
python core/cli.py ls                          # every run
python core/cli.py stop  <run>
```

- `run` exits **2 with a `CHUNKED` marker (no verdict)** when
  `train.chunk_steps` is spent → just re-run with `--resume`. That is
  the normal shape for long runs (watchdog-safe), not an error.
- `resume` restores weights + optimizer + RNG + model aux state;
  metrics append; duplicate rows are skipped automatically.
- Never edit a RUNNING run's config. New idea → new run id.

## Config essentials (see the v36 configs for a complete example)

- `train.phases`: named curriculum (`{name, lr, steps}` or
  `{name, lr, blocks: [[K, steps], ...], fast_warm_steps}`); lr schedule
  resets inside EVERY block. Keep `task.phases` IDENTICAL (data dispatch
  mirrors it).
- `train.param_groups`: glob groups, first match wins, catch-all `*`
  REQUIRED. `train.betas: [0.9, 0.95]` matches the v35-era optimizers.
- `train.guards`: `{metric, above|below, streak, window, abort}`; metric
  names are the **metrics.csv column names** (`train_H_latent`, not
  `H_latent`). Trips land in FAILED under the abort name.
- `train.chunk_steps` + `cli.py launch` = runs that survive watchdogs.
- Phase `ntp` = window NTP (JEPA untouched; NextLat opt-in below); phase
  `jepa` = the v35 composite; phase `distill` = composite minus JEPA. Head
  knobs live in `model.heads.*`; rig knobs in `model.loop.*` (defaults = v35).
- Stochastic-depth NTP: set `model.ntp_loop: true` and use the existing
  `model.loop_sampler` / `loop_mean` / `loop_min` / `loop_max` / `loop_bptt`.
  `model.ntp_prefix` sets the raw-window prompt length (default: half);
  `model.n_latents` fixes validation depth. The engine's phase `K` stays 0;
  actual depth is in `train_loops` and `val_loops`. Example: `ntp_loop: true`,
  `ntp_prefix: 384`, `loop_sampler: poisson`, `loop_mean: 4`, `loop_bptt: 4`.
- NextLat NTP warmup: `heads.nextlat: {ntp: true, w: 0.1, observer_frac: 0.05,
  ramp_frac: 0.10, eprop_warmup_lr: 0.0}`. Observer steps train the head on
  detached latents with warm D LR (0 disables updates); later steps undetach
  and linearly ramp `w` to target. Requires `train.phases` for warmup progress;
  inspect `train_nextlat_observer`, `train_nextlat_w`, and `train_nextlat_D_norm`.
- Engram placeholder: `heads.nextlat.d_mem` (default 256) reserves
  `EngramZeroSlot.mem_proj/gate_scale`; the head shares the slot with core.
  Core applies it immediately after prompt token embedding, exactly once at
  k=0 in continuous NTP/MUX and generation. Zero memory + zero gate = exact
  identity; recurrent latent and answer tokens never re-apply it.

## Discipline that keeps you out of loops

1. `read` whole files (1–3 calls), THEN reason. If the budget trips,
   `zoom` the numbered history line to get a prior result's full text —
   do not re-run the same grep/sed.
2. `check` before every launch; it fails loudly on config errors
   (guard metrics, param groups, phase shapes) before any training.
3. One probe interval is 25 steps; trend-compare runs, don't chase
   single rows.
4. The suite: `pytest core/tests models/tests` from the repo's nix
   devShell python (GPU tests not required — everything runs on CPU).
