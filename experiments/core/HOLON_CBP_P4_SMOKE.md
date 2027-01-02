# P4 smoke report — HOLON + CBP on mux-cmhc-250m (arms A-D)

Status: full arms LAUNCHED and running (sequential, one GPU); smoke phase
complete. See HOLON_CBP_INTEGRATION_PLAN.md P4 for the design.

## Arms

| Arm | MLP optimizer | CBP | Config |
|---|---|---|---|
| A (control) | AdamW | off | `experiments/configs/mux-cmhc-250m-armA-hostbound.yaml` |
| B | HOLON | off | `experiments/configs/mux-cmhc-250m-armB-hostbound.yaml` |
| C | AdamW | on | `experiments/configs/mux-cmhc-250m-armC-hostbound.yaml` |
| D | HOLON | on | `experiments/configs/mux-cmhc-250m-holon-cbp-warmstart-hostbound.yaml` |

All arms: warm start from `mux-cmhc-250m/checkpoints/latest.pt`
(173 tensors / 42.9M values; only the 4 `engram_slot` keys stay at
init — the checkpoint predates them), `init.restore_aux: true`
(LoopRig EMAs continue), `task.ntp_steps: 0` (starts directly in the
nextlat K=4 phase), same seed / batch 16x512 / grad_clip 1.0 / eval
cadence. `cli.py check` passes on all four.

## Checkpoint-state verification (the deliverable)

Arm D smoke run (`~/.local/share/llung/runs/p4-smoke-d`, 25 steps,
CHUNKED) — `checkpoints/latest.pt` payload:

```
optimizer.format = "llung-optimizer-stack-v1"
route 'holon'  n_params=1,048,576   (the 8 ff matrices)
  state per param: step(int), buf(Tensor), log_alpha(Tensor)   <- HOLON momentum + hypergradient
route 'adamw'  n_params=19,891,813  (everything else, 122 tensors)
  state per param: step, exp_avg(Tensor), exp_avg_sq(Tensor)
cbp: version 1, config fingerprint {rate 1e-4, maturity 20, decay 0.99},
  total_recycled 4, per unit: utility[512], age[512], accum_frac, recycled
also in the checkpoint: model (177 tensors), aux (rig state), rng
```

- The payload loads into a freshly built stack (fingerprint match,
  states restored) — the engine resume path, verified live.
- A 5-step `cli.py run --resume` continued exactly at step 25->30 with
  `cbp_recycled_total` carrying over (4) and val_loss improving
  8.65 -> 8.30 across the boundary.
- Durable regression test:
  `core/tests/test_stack_integration.py::test_checkpoint_payload_carries_holon_adamw_and_cbp_state`.

Pre-existing quirk observed (not P4 scope): `execute()`'s final
post-DONE `r.checkpoint()` is weights-only AND rewrites `step_{N}.pt`,
so a run ending exactly on a checkpoint boundary leaves a weights-only
step file. Harmless (DONE never resumes; CHUNKED stops — the resume
path — snapshot before it), but worth an engine fix later.

## Smoke metrics (25 steps each, GPU, reduced maturity 20 for C/D)

| Arm | s/step (incl. eval) | peak MB | train_loss 1->25 | val_loss 1->25 | grad_norm max | cbp recycled |
|---|---|---|---|---|---|---|
| A | 6.21 | 8950 | 10.40 -> 9.77 | 8.66 -> 8.30 | 36.2 | - |
| B | 6.22 | 8947 | 10.40 -> 9.74 | 8.67 -> 8.67 | 30.9 | - |
| C | 6.24 | 8952 | 10.40 -> 9.76 | 8.66 -> 8.28 | 36.2 | 4 (step 20) |
| D | 6.65 | 8948 | 10.40 -> 9.74 | 8.67 -> 8.30 | 30.9 | 4 (step 20) |

Notes:
- HOLON route overhead < 0.5 s/step (<8%) at 21M params; CBP overhead
  not measurable at this rate. Peak memory identical across arms.
- First recycling fired at step 20 in both CBP arms — exactly the
  fractional-budget prediction (0.0512/layer/step from rate 1e-4 at
  d_ff=512, i.e. ~1.02 per layer at step 20 with maturity already met).
- 25 steps inside warmup (lr 7.5e-5 of 1.5e-4) is far too short to rank
  optimizers; arm B's flat val_loss is not meaningful yet. The 1000-step
  arms decide.
- Smoke C/D used maturity_threshold 20 (smoke only, per plan); the full
  arms use 500.

## Full runs

Launched sequentially (honest timing) by `scripts/p4-launch-arms.sh`,
detached; progress in `~/.local/share/llung/runs/p4-launch.log`:

```
p4-armA -> p4-armB -> p4-armC -> p4-armD   (~1h45m each at ~6.3 s/step)
```

Run dirs: `~/.local/share/llung/runs/p4-arm{A,B,C,D}`.

## Analysis checklist (after the arms finish)

- val_loss / NextLat diagnostics (`val_nextlat_*`, routing `train_H_latent`,
  `train_content_frac`) trajectories per arm; promotion requires beating
  the MATCHED AdamW control (A for C, B for D), not merely recycling.
- grad_norm stability around recycling events (C/D): no spikes at the
  observed recycle steps.
- Cost: s/step and peak MB deltas vs arm A.
- CBP counts: recycling events per arm C/D (`cbp_recycled_total`), and
  that recycled-unit utility recovers (age reset, median-seeded).
