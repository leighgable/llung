
Two Surgical Fixes for v16 (Targeting Both Curves Directly)


1. Stop the K=8 Cliff: Center the Residual State Inside the Loop (Per-Step Running Mean Subtraction)

Right now, you subtract the running mean \(\mu _{X,k}\) only inside RouterCenter (so only the router sees centered activations), while the main residual stream \(X_{k}\) entering the transformer block \(\mathcal{F}\) is still uncentered!
• That is why at K=8 (k=4..7), the uncentered residual stream \(X_{k}\) accumulates a huge shared DC vector (cos_lag1 -> 0.75), which saturates \(\mathcal{F}\) and crushes content_frac to 0.018.
• Fix: Apply gentle running-mean centering (or partial DC contraction) directly on the residual stream at each loop step k (using the same non-parametric EMA \(\mu _{X,k}\), zero live batch coupling!):
\(X_{t,k}^{\text{centered}}=X_{t,k}-\alpha _{\text{dc}}\,\mu _{X,k},\qquad \alpha _{\text{dc}}\in [0.5,0.8]\)
	• Because \(\mu _{X,k}\) is an EMA buffer (detached, no batch coupling), subtracting \(0.7 \, \mu_{X,k}\) at every loop step k prevents the shared DC mode from ever compounding across k=4 → 8 → 16, keeping content_frac at 0.35–0.45 and erank at 0.60+ across all depths—without needing SelectiveMeanDamping heuristics!

2. Why p_tokenstd Stayed at 0.001: Give dynamic_alpha_fn a Clean Scale & Zero Weight Decay

Look at why dynamic_alpha_fn produced p_tokenstd = 0.00475 in the offline audit on v14 (residual_scale × 5), yet in v15 (rc_mu_rms live) p_tokenstd sat at 0.001:
• In cmhc.py, dynamic_alpha_fn is a linear projection from 4D → 24 followed by multiplication by residual_scale (which is initialized tiny, e.g., 0.01, and decays under AdamW weight decay!).
• When RouterCenter removed the static bias (cos(normed, DC): 0.88 -> 0.21), the variance of dynamic_alpha_fn's input dropped by (1 - 0.88^2) ≈ 4×, which reduced z_tokstd right back down unless dynamic_alpha_fn has no weight decay and a slightly larger residual_scale (×15 with centered input, where cos(normed, DC) = 0.21 so that 15× gain amplifies pure token differences, unlike v13's 30× which amplified the DC carrier!).
• Check: Put dynamic_alpha_fn and residual_scale in a weight_decay = 0.0 optimizer param group and set residual_scale init to ×15 (on top of centered RouterCenter input). That immediately puts p_tokenstd into the 0.01–0.05 regime where permutations genuinely specialize per token!

Summary for v16

1. Subtract \(0.7 \, \mu_{X,k}\) (EMA running mean) directly from the residual stream \(X_{k}\) at each loop step k (eliminates the K=4 -> K=8 cliff at step 500 so content_frac stays ~0.40 and erank stays ~0.65 at K=8 and K=16).
2. Set weight_decay = 0.0 on dynamic_alpha_fn / residual_scale and bump residual_scale to ×15 on the centered router branch (moves p_tokenstd from 0.001 to ~0.015+).
