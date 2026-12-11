
1. Audit Why logit_rms * tau == 7.826 (The "Dead Router Gradient" Mystery)

Before changing any hyperparameters, let your agent run that per-param grad audit on cmhc.py (dynamic_alpha_fn, static_alpha, b_res, s_2). Specifically check for these three common bugs in Hyper-Connection implementations:
• Detached or Buffer-Pinned static_alpha: Look at why 7.826 has ± 0.0007 variance across 600 steps and 0.0 max diff between v11 and v12! A number that never changes by even 1e-4 across two completely different training runs is either a non-trainable buffer, initialized with requires_grad=False, or normalized onto a sphere of radius 7.826 (e.g., F.normalize or a constant initialization b_res where s_2 * rho * M has norm ~0.001 so the constant bias 7.826 completely swamps the dynamic token-dependent term!).
	• Check the ratio: Check norm(s_2 * rho * M_res) vs. norm(b_res)! In many Hyper-Connection codebases, b_res (or static_alpha) is initialized so perm 0 starts with a huge bias (say +7.8 on perm 0 and 0 on perm 1..23, whose RMS across 24 entries is \(\sqrt{38^2 / 24} \approx 7.76\)!).
	• Aha! Look at the math: \(\frac{38.3}{\sqrt{24}} = 7.82\)! That means static_alpha (b_res) was initialized with perm 0 at ~+38.3 (or +38 vs 0 so softmax([38, 0, ...]) starts near identity) and its learning rate or gradient is tiny compared to 38.3! That's why logit_rms * tau is pinned at 7.826 and why H_latent simply tracks softmax([38.3 / tau, 0, ...])!
• Fix if b_res has a giant ~38 init bias: Re-initialize b_res near 0.0 (or +1.0 on perm 0) instead of +38, and set tau = 1.0 fixed! Then s_2 * rho * M_res (the actual token-dependent routing!) immediately controls H_latent without needing a tau schedule or an artificial hinge.

2. Damp Only the Batch-Mean (Shared Mode), Not the Content Mode!

Your agent hit on a brilliant idea in point (3): "damping only the DC/mean component."
Look at why v12 lost content_frac at K=8/16:
• In v12, Mann damping \((1 - \beta_k) X_k + \beta_k X_{\text{new}}\) damped both the batch-shared trajectory \(\bar{X}_k = \mathbb{E}_B[X_k]\) (the clock/drift) and the sample-specific content \(\tilde{X}_k = X_k - \bar{X}_k\).
• Because \(\~{X}_{k}\) gets rotated/transformed by the sublayer \(\mathcal{F}\) at every step, damping \(\~{X}_{k}\) by 0.118 starved the content pathway, while the slow-moving mean \(\={X}_{k}\) persisted across steps (cos_lag1 jumped 0.57 -> 0.73).
• Selective Mean-Damping / Content-Preserving Update:
Decompose the sublayer delta \(\Delta_k = X_{\text{cand}, k+1} - X_k\) using your EMA running mean \(\mu _{\Delta ,k}\) (no live batch dependency, so zero v4-style batch-coupling spikes!):
\(\Delta _{k}=\underbrace{\mu _{\Delta ,k}}_{\text{shared\ trajectory}}+\underbrace{(\Delta _{k}-\mu _{\Delta ,k})}_{\text{sample-specific\ content}}\)
\(X_{k+1}=X_{k}+\beta _{\text{mean},k}\,\mu _{\Delta ,k}+\beta _{\text{content}}\,(\Delta _{k}-\mu _{\Delta ,k})\)
	• Set \(\beta_{\text{content}} \approx 0.7 - 1.0\) (constant across depth k, so K=8 and K=16 never starve content!) and \(\beta_{\text{mean}, k} = \frac{1}{1 + 0.5k}\) (strongly damping the shared drift across depth so cos_lag1 stays low and content_frac stays high at 0.35–0.45 all the way to K=16).

3. Why Every Step Is Still Clipped 10–50× (And How to Make Pre-Clip gn < 5 Naturally)

Look at the grad_norm panel in your image (v12, red curve):
• Notice the three identical sawtooth ramps inside 200→400, 400→600, and 600→800—starting around 2–5 at the start of each block (200, 400, 600) and climbing to 100–250 right at the end of each block (399, 599, 799), even though answer_acc is already 1.0!
• Why does grad_norm climb when answer_acc is already 1.0?
Because on a 64-sample overfit task with cross-entropy loss, once accuracy reaches 100%, the loss can only decrease further by pushing output logits toward ± ∞ (sharpening confidence from 99% to 99.9999%). At the same time, AdamW with a constant (non-decayed) learning rate keeps taking full-sized steps even when the loss is near zero, while the unembedding/norm Jacobians sharpen!
• Two simple fixes to stop the sawtooth ramp:
	1. Label smoothing (0.05 or 0.1) on the MUX / NTP cross-entropy loss: Prevents logit-magnitude runaway once answer_acc hits 1.0, stopping the end-of-block grad_norm ramp dead in its tracks.
	2. Cosine LR decay (or reduce-on-plateau) within each curriculum stage + per-parameter RMSNorm / QK-Norm in the looped transformer block so attention logits and residual norms cannot sharpen unboundedly as steps advance.

Summary for v13

1. Run the per-param grad audit on cmhc.py first: Check if b_res (static_alpha) was initialized at ~38 on perm 0 (making 38 / sqrt(24) = 7.826!). If so, initialize b_res near 0 (or ~0.5 on perm 0), drop the tau anneal & logit hinge, and let s_2 * rho * M_res drive dynamic routing directly.
2. Use Selective Mean-Damping (β_content = 0.8, β_mean,k = 1/(1 + 0.5k)): Preserves the full 0.35–0.45 content_frac and high erank at K=8 and K=16 while keeping the K=16 stability gain of v12.
3. Add label_smoothing=0.05: Eliminates the end-of-stage confidence-sharpening gradient ramp (100–250 pre-clip spikes) without needing manual per-group gradient caps.
Once your agent runs the per-param grad audit on cmhc.py, share what static_alpha / b_res and s_2 are initialized to so we can verify whether that 7.826 constant is indeed a large initial perm 0 bias.
