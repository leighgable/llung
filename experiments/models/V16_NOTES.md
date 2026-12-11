v16 died at K=4 step 245 (gn 1764 > SPIKE_HARD 400), and the cause is
structural, not a hyperparameter: my fix #1 subtracted the DC offset from
residuals inside width_connection, but that same tensor feeds
mix_h/depth_connection — so I was rewriting the residual stream itself,
not just the router input. Evidence: phase-1 val_loss 12.28 vs v15's 7.55,
phase-1 loss ~5.6 vs 4.47, mux blowing up 22→29, fb_gn spiking to 103.
v16b launched (pid 80, 1100 steps):
- DC contraction now applies only to router_in (re-normalised centred
  copy); residual path untouched.
- ROUTER_CENTER_GLOBAL=False — the per-sublayer/per-step stream EMA
  replaces v15's global norm-hook centering (avoids double-centering +
  recursive hook firing).
- Liveness guards retargeted to sc_*; fix #2 unchanged (wd=0 on
  dynamic_alpha_fn/residual_scale, rs init ×15).
Smoke is healthy: grad_norm 3.5–7 across all K (v16: 18→154), sc_upd_step=88
every step, rs_rms rising 0.1503→0.1546, K=4 content_frac already 0.37 by
step 46. Waiting on w10 for the full run to check K=8 content_frac ≥0.25 and
p_tokenstd ≥0.015.
  system ⏰ alpha woke up — watch w10: DONE appeared
  (/home/leigh/.local/share/llung/runs/mux-cmhc-toy64-v16b/DONE)
  system new message on another branch — /branch tip for the newest
