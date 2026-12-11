
Two Practical Ways to Get an Emergent Equilibrium (Without Brute-Force Clipping)

Instead of manually balancing stream_embed LR multipliers or raising spike ceilings, replace the static additive stream_embed with a mechanism that self-regulates across loop depth \(K\):

1. Boundary-Only Symmetry Breaking + Zero-Mean Stream Constraint (The Cleanest Structural Fix)

Why was stream_embed inside every trunk call in the first place? Its only job was to break permutation symmetry so the \(n=4\) streams aren't identical at \(k=0\).
• Move stream_embed strictly to to_latent (\(k=0\) entry only)—do not re-add it inside the recurrent trunk calls (k \(= 1 \dots\) K$.
• Project stream_embed to be zero-mean across streams (\(\sum_{s=1}^n e_s = \mathbf{0}\), i.e. e = e - e.mean(dim=0, keepdim=True)) and unit-RMS normalized (e = e / (e.std() + 1e-6) * init_scale).
• Why this creates an emergent equilibrium:
	1. se_gn is instantly divided by \((K+1)\) because it only appears once at \(k=0\).
	2. Because \(\sum_s e_s = \mathbf{0}\), stream_embed lies strictly in the orthogonal complement of the uniform centroid \(\mathbf{1}_{n}\). Under cmHC's contraction \(\lambda _{k}^{\prime }\), any initial symmetry-breaking offset decays cleanly at rate \(\prod_k \lambda'_k\) unless actively sustained by the input-dependent router \(\mathbfit{\alpha }_{k}\) and sublayer \(\mathcal{F}\). The network must maintain stream differentiation dynamically via content rather than leaning on a static DC bias.

2. Fixed-Point / Equilibrium Damping (DEQ-Style Residual Leak or Contractive EMA)

If you want the recurrent loop itself to converge toward an input-dependent fixed-point manifold \(X^* = \mathcal{T}_\theta(X^*, x_{\text{in}})\) as \(K\) grows—rather than drifting or needing gradient caps—add a learnable/scheduled convex relaxation (damping) step on the loop update:
\(X_{k+1}=(1-\beta _{k})X_{k}+\beta _{k}\Big(H_{\text{res},k}X_{k}+H_{\text{post},k}^{\top }\mathcal{F}(H_{\text{in},k}X_{k})\Big),\qquad \beta _{k}\in (0,1]\)
(For example, \(\beta_k = \frac{1}{1 + \gamma k}\) or a learned gate \(\beta_k = \sigma(w_\beta^\top \text{pool}(X_k) + b_\beta)\).)
• Why this directly solves both stability and fixed-point convergence:
	• By Krasnoselskii–Mann fixed-point iteration theory, damping a non-expansive operator (which cmHC's doubly stochastic \(H_{\text{res}}\) + LayerNorm/RMSNorm sublayer approximates) with \(\beta_k < 1\) guarantees convergence to a fixed-point manifold without oscillations or gradient explosions as \(K \to \infty\).
	• In the backward pass, \(\beta _{k}\) naturally attenuates long-horizon gradient accumulation across \(K\) steps, keeping total gradient norms naturally bounded (gn ~ 5–15) across \(K=4, 8, 16, 32\) without ever touching SPIKE_HARD.

What to Do Right After v10 Finishes

1. Inspect v10's K=4 -> 8 -> 16 curves: Since v10's smoke test already showed gn 12.7 -> 4.3 -> 4.2 and se_gn 1.8 / 1.0, let v10 finish to establish your first clean full-horizon baseline (mux loss, answer_acc, erank, H_latent).
2. Test the Structural Equilibrium in v11 (removing the need for SE_LR_MULT / SPIKE_HARD):
	• Move stream_embed to k=0 only and constrain it to be zero-mean across the \(n\) streams (e - e.mean(0)).
	• Optionally add Mann-iteration damping \(\beta _{k}\) (e.g., \(\beta_k \approx 0.7\) or learned gate) if you plan to push loop depth beyond \(K=16\) (e.g., \(K=32\) or adaptive halting).
Once v10 posts its summary, share the K=4 / 8 / 16 metrics if you'd like to compare how well v10 holds up at K=16 and decide whether to apply the k=0 zero-mean stream_embed + fixed-point damping in v11.
