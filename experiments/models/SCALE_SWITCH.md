
1. Replace Auxiliary Content/Lag Hinges with Pure Task Loss (or 10× Lighter Weights)

• Why: On 64 memorized samples, your multi-lag hinge (L ∈ {1, 2, 4}) and content_frac hinge (target = 0.35) were vital guardrails because a tiny dataset lets a looping network cheat via a memorized clock.
• At Scale: Real pretraining and reasoning data has vastly higher entropy—forcing a hard hinge on content_frac >= 0.35 or cos_lag across diverse natural language/code distributions can fight natural syntactic repetition (e.g., indentation, boilerplate loops, or multi-step variable holding where representations should stay similar across steps k and k+1).
• Refinement: Drop the auxiliary hinges (or reduce their weights by 10–20× to a light safety floor like content_frac >= 0.15) and let your permutation-normalized router + EMA stream-DC centering maintain representation diversity naturally.

2. Switch EMA Buffers (sc_*, FeedbackWhitener) to Standard Distributed / Eval Semantics

• Why: In your toy setup, EMA statistics (sc_* per-step stream means and ZCA covariance) updated continuously every step with mom = 0.05.
• At Scale:
	1. Multi-GPU / DDP Sync: If you train across multiple GPUs, make sure the EMA buffers sync across ranks (dist.all_reduce(..., op=AVG)) or use slower momentum (0.01) so ranks don't drift out of sync.
	2. Inference / Eval Freeze: Lock model.eval() so EMA buffers freeze completely during validation and autoregressive generation—ensuring deterministic token-by-token KV-cached inference with zero batch dependency.
	3. Fixed Loop Budget or Continuous Depth Sampling: Instead of discrete K=4 -> 8 -> 16 curriculum jumps (which caused boundary transients in v14/v15), sample K ~ Uniform({4, 8, 12, 16}) per batch (or step-ramp K smoothly) during real training so all EMA slots k = 0..15 stay continuously calibrated from step 1.

3. Drop the Manual fb Group Gradient Cap (cap = 8) & Watch gamma_dyn

• Why: Your fb group gradient cap (8) was a holdover from before ZCA trace-normalization and selective mean-damping were tuned. On real data with standard clip_grad_norm_(params, 1.0), artificial per-group caps can distort AdamW's second-moment (v_t) estimates.
• Check: Verify on the final v18 K=16 logs that fb_gn stays naturally bounded (< 15) without hitting the cap, then remove the manual per-group cap for real training. Also log gamma_dyn (the learned scalar balancing dynamic vs. static routing) to verify it stabilizes in a healthy range (~0.5–2.5) rather than drifting unboundedly.

4. Wire the Layer-2 Engram N-Gram Interface Before Pretraining (If You Plan to Use It)

• Remember your earlier plan to add a swappable N-gram static memory module (for coding, chemistry, or law).
• Because you are about to start real pretraining, wire the zero-safe Layer-2 Context-Gated Engram interface into the backbone now (even if fed zeros or a small general N-gram table during base pretraining), so you can hot-swap domain-specific N-gram tables later without altering backbone activations or re-tuning your cmHC router.

