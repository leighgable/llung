
To keep the full 0.035 forward signal energy (so content isn't starved) without a 30× backward gradient multiplier, combine your agent's scale-normalized \(W\) with two surgical adjustments:

1. Normalize \(W\) by Its Expected Output Variance (Trace Normalization)

Instead of normalizing \(W\) by its spectral norm \(\Vert{}W\Vert{}_2\) (which is set by the smallest eigenvalue \(\epsilon ^{-1/2}\) and shrinks everything else), normalize \(W\) so that for a signal with covariance \(C\), the whitened output \(y = W x\) has unit variance per dimension (\(\mathbb{E}[\Vert{}y\Vert{}^2] = D\)):
\(\text{tr}(WCW^{\top })=D\implies \alpha _{\text{trace}}=\sqrt{\frac{D}{\text{tr}(WCW^{\top })+10^{-8}}}\)
\(W_{\text{unit}}=\alpha _{\text{trace}}W,\qquad \~{W}=\sigma _{\text{target}}\,W_{\text{unit}}\)
• Why this beats x_std / y_std: x_std is dominated by the clock variance you are trying to delete. Normalizing via \(\text{tr}(W C W^\top) = D\) directly scales the surviving whitened subspace to match \(\sigma_{\text{target}} = 0.035\) inside the non-differentiable EMA buffer \(\~{W}\).
• Because \(\~{W}\) already outputs vectors at \(\text{RMS} \approx 0.035\), the remaining per-sample trim factor \(g = \text{clamp}(\sigma_{\text{target}} / \text{rms}(y),\, 0.5,\, 2.0)\) stays tightly around 1.0 (±2× max)—giving full forward amplitude (cf stays healthy at ~0.35) with a ~1× Jacobian.

2. Straight-Through Estimator (STE) on the Trim Scalar (Optional Safety Net)

Even with denominator detached, grad_norm was 71.5 because the value of the multiplier was 30×. Once \(\~{W}\) is trace-normalized, that multiplier drops from 30× to ~1×. To guarantee the residual trim never spikes gradients on an outlier token:
• Keep the forward trim clamped to [0.5, 2.0], and detach the trim scalar in the backward pass (y_out = y * g.detach()), or soft-clip the trim via \(g = 1 + \tanh(\log(\sigma_{\text{target}} / \text{rms}(y)))\). That bounds the backward Jacobian strictly within [0.37, 2.72] under all circumstances.

3. Warm Up feedback.proj Learning Rate (Why feedback.proj.weight Hit 45.1)

Look at the gradient breakdown: feedback.proj.weight alone accounted for 45.1 out of 66 total gradient norm, and grad_norm crept 20 -> 30 -> 80 as training progressed.
• Why? Because feedback.proj sits before ZCA, whereas residual.stream_embed sits after. Whenever feedback.proj shrinks its weight norm slightly, ZCA automatically amplifies its output right back up to \(\sigma _{\text{target}}\)—which is classic scale-invariance weight drift (a layer before normalization shrinks its weights \(\Vert{}W_{\text{proj}}\Vert{} \to 0\), causing its gradient \(\propto 1 / \Vert{}W_{\text{proj}}\Vert{}\) to grow unboundedly!).
• Fix: Apply weight decay (0.01–0.05) or RMSNorm / weight-norm directly to feedback.proj, and give feedback.proj a 0.3× LR multiplier during the MUX phase. That prevents feedback.proj from shrinking its weights and artificially inflating its inverse-scale gradient.

Summary Verdict on v8 Plan
1. Trace-normalize the EMA ZCA matrix: \(\tilde{W} = \sigma_{\text{target}} \sqrt{\frac{D}{\text{tr}(W C W^\top)}} \, W\) (using the EMA covariance \(C\) already tracked in v5/v7), with Ledoit-Wolf shrinkage 0.2.
2. Smooth bounded trim (g.detach()): Apply \(g = \text{clamp}(\sigma_{\text{target}} / \text{rms}(y),\, 0.5,\, 2.0)\) with .detach() on \(g\) so the forward pass always delivers full 0.035 RMS energy (no cf starvation) while backward gain never exceeds 2×.
3. Prevent feedback.proj inverse-scale drift: Add RMSNorm after feedback.proj (before ZCA) or 0.3× LR + weight decay on feedback.proj.
4. Keep all v7 router settings intact: H_latent jumping to 0.60–0.70, content_pr hitting 25, no clock alternation, and answer_acc reaching 0.4–0.75 prove that the τ-anneal + logit-L2 + stream_split + \(\lambda _{k}\) combination solved the cmHC routing bottleneck.
5. Relax the abort guard to a 20-step rolling median > 50 (with an instantaneous hard ceiling around 150) so single-batch noise doesn't kill a converging run.
Once v8 finishes its run, share the updated grad_norm, content_frac, and H_latent curves if you want to check how cleanly it scales from K=4 to K=8 and K=16.
