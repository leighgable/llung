
1. Why the Router Locks on perm 0 (And Why ENT_W Fails)

• Initialization & Gate Dynamics: In standard cmHC, \(b^{\text{res}}\) is initialized near zero or biased toward the identity (perm 0) so the network starts near a standard identity residual connection. Meanwhile, the dynamic projection \(s_2 \rho_t M^{\text{res}}_t\) starts small (s₂ ≈ 0.01). During the 200-step NTP pretraining phase, the model learns to route everything straight down stream 0 (or diagonal identity lanes) because cross-stream mixing initially adds noise to next-token prediction.
• Why ENT_W is Inert: Once \(\mathbfit{\alpha }_{t}\) saturates near a one-hot vector on perm 0 (α₀ ≈ 0.998), the softmax Jacobian \(\text{diag}(\bm{\alpha}) - \bm{\alpha}\bm{\alpha}^\top\) shrinks to ≈ 10⁻³. Multiplying a vanishing Jacobian by ENT_W either does nothing or—if you push ENT_W huge—triggers massive gradient spikes the moment a logit crosses the boundary.

2. Targeted Fixes for v6


A. decouple \(\lambda _{k}\) (Contraction) vs. \(\mathbfit{\alpha }_{k}\) (Routing)

Right now, if \(\mathbfit{\alpha }_{k}\) locks onto perm 0 (\(I_{n}\)), then:
\(H_{\text{res},k}=\lambda _{k}^{\prime }I_{n}+(1-\lambda _{k}^{\prime })\mathbf{J}_{n}\)
• Check your \(\lambda _{k}\) schedule across loop depth k: If \(\lambda _{k}\) is close to 1.0, \(H_{\text{res}, k} \approx I_n\) and streams never mix. Conversely, if you lower \(\lambda _{k}\) (e.g., \(\lambda_k \in [0.4, 0.7]\) in early loop steps k ≤ K/2, annealing toward 0.95 at k = K), you force uniform cross-stream communication geometrically through \((1 - \lambda'_k)\mathbf{J}_n\) even while the router logits are still warming up.
• Give the router a reason to mix: Ensure your readout head (from_latent / unembedding) either reads from a single designated output stream (e.g., stream 0) while input/memory states live on streams \(1 \dots n-1\), OR uses a fixed asymmetric projection. If all streams are initialized identically and summed symmetrically at the output, permutation symmetry makes perm 0 a local optimum with zero incentive to route across streams.

B. Replace the Entropy Floor with Temperature Annealing + Logit L2 / Gumbel-Noise

Instead of fighting a saturated softmax with a steep entropy penalty (ENT_W), modify the softmax temperature \(\tau _{k}\) directly:
\(\mathbfit{\alpha }_{t,k}=\text{softmax}\left(\frac{s_{2}\rho _{t}M_{t,k}^{\text{res}}+b_{k}^{\text{res}}}{\tau }\right)\)
1. Start warm (τ = 2.0 → 3.0 during NTP and early MUX): This keeps \(\mathbfit{\alpha }\) in the high-gradient regime of the softmax where H_latent naturally sits around 2.5 - 3.0 without needing any auxiliary loss weight (ENT_W = 0). Anneal τ → 1.0 over the MUX phase.
2. Penalize logit variance (or max-logit margin) instead of entropy: If you still want a regularizer, penalize \(\text{Var}(z^{\text{res}})\) or \(\max(z^{\text{res}}) - \text{mean}(z^{\text{res}})\) in pre-softmax logit space. Pre-softmax penalties have constant, non-vanishing gradients even when \(\mathbfit{\alpha }\) is near one-hot.

C. Break Stream Symmetry at Loop Entry (to_latent)

In v5, to_latent projects tokens into latent space and applies ZCA whitening. How does a single token embedding populate the n=4 streams at k=0?
• If you broadcast the same whitened vector across all 4 streams (\(X_0 = [z, z, z, z]\)), then any permutation matrix \(\mathbf{P}_{m}\) acting on X₀ produces the exact same output (\(\mathbf{P}_m [z,z,z,z]^\top = [z,z,z,z]^\top\)). The router literally cannot distinguish permutations until the sublayer \(\mathcal{F}\) breaks symmetry, which takes several steps—by which time perm 0 has already won.
• Fix: Use distinct orthogonal/learned stream projections \(W_{\text{in}}^{(1\dots n)}\) at k=0 (e.g., splitting a 4D whitened representation into 4 × D streams, rather than broadcasting a 1D whitened representation 4 times). That gives each stream distinct semantic content from step k=0, making cross-stream routing immediately useful.

D. Watch content_frac Decay in v5

Notice in your v5 smoke log: content_frac 0.48 -> 0.12 (falling as training progressed).
• Why does content_frac decay during training? Because the residual stream accumulates a strong step-dependent bias (a deterministic trajectory \(c_{k}\) depending only on loop index k) that dominates the input-dependent variance, effectively rebuilding a softer version of the shared clock.
• Quick check: Verify whether your RMSNorm inside cmHC (Pre) is centered or uncentered, and consider subtracting the running EMA mean per loop step k inside the loop (not just at to_latent), or ensuring LayerNorm/RMSNorm is applied before residual addition in Pre-LN style so the drift \(c_{k}\) cannot grow linearly with k.

Summary Checklist for v6

1. Split, don't broadcast, into the n=4 streams after ZCA whitening so streams carry distinct features at k=0.
2. Use softmax temperature τ = 2.5 → 1.0 + pre-softmax logit L2 penalty instead of ENT_W to unlock the router cleanly.
3. Schedule \(\lambda _{k}\) to dip in early loop steps (e.g., \(\lambda_k = 0.5\) for k < K/2, 0.9 for k ≥ K/2) so contraction actively mixes streams while the router specializes.
If you'd like to share the v5 results once the run finishes, let me know:
• How to_latent currently initializes the n=4 streams (broadcast vs. split projection)
• What your current \(\lambda _{k}\) schedule and \(b^{\text{res}}\) initialization look like
• The v5 comparison metrics (content_frac, erank, and H_latent across K=4, 8, 16)
