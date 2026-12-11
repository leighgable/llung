
The Emergent Fix: Scale-Normalized Dynamic Logits (RMSNorm Over Permutations)

Instead of trying to tune LR or residual_scale to force dynamic_alpha_fn to match static_alpha's 2.0 gap, normalize the dynamic logits themselves so their token-to-token / permutation-to-permutation standard deviation is naturally O(1) at every step from initialization onward:
```
\(z_{t,k}^{\text{dyn}}=\Phi _{\text{res}}\big(\~{X}_{t,k}^{\text{router}}\big)\in \mathbb{R}^{24}\)
\(\^{z}_{t,k}^{\text{dyn}}=\frac{z_{t,k}^{\text{dyn}}-\text{mean}_{\text{perm}}(z_{t,k}^{\text{dyn}})}{\text{std}_{\text{perm}}(z_{t,k}^{\text{dyn}})+10^{-5}}\)
\(z_{t,k}^{\text{res}}=\gamma _{\text{dyn}}\,\^{z}_{t,k}^{\text{dyn}}+b^{\text{res}}\)
where:
• b_res (static_alpha) has your gap = 2.0 identity bias ([0, -2, ..., -2]).
• \(\gamma _{\text{dyn}}\) is a single learnable scalar (or small fixed constant γ_dyn = 1.0) controlling the mixing ratio between static identity routing (gap = 2.0) and dynamic token-conditional routing (unit-std \(\^{z}^{\text{dyn}}\)).
```
Why This Creates an Immediate, Stable Equilibrium

1. Zero scale mismatch from Step 0: Because \(\^{z}_{t,k}^{\text{dyn}}\) is normalized across the 24 permutations (mean = 0, std = 1) for every token, it automatically sits at the exact same scale (~1.0) as b_res (gap = 2.0)—without needing residual_scale × 15, 30× LR multipliers, or wd=0 hacks.
2. Forces token-discriminative directions: Subtracting mean_perm and dividing by std_perm makes dynamic_alpha_fn scale-invariant. Its gradients now purely rotate the projection \(\Phi _{\text{res}}\) toward directions that separate tokens, pushing p_tokenstd naturally into the 0.02–0.05 range while keeping grad_norm smooth.
3. Clean ablation knob: Setting \(\gamma_{\text{dyn}} = 0\) recovers pure static routing; setting \(\gamma_{\text{dyn}} = 1.0\) gives an equal 50/50 balance between static identity preference and dynamic token routing.

Recommendation for v18 (Final Architecture Lock)

Tell your agent to run one quick v18 verification with:
• Permutation-normalized dynamic logits (z_dyn = (z_dyn - z_dyn.mean(-1, keepdim=True)) / (z_dyn.std(-1, keepdim=True) + 1e-5)) scaled by γ_dyn = 1.0 (with standard 1× LR on dynamic_alpha_fn).
• Keep everything else from v17 untouched (sc_* router-only DC centering, β_content = 0.8, β_mean,k = 1/(1+0.5k), gap = 2.0, 300 steps/block).
Once v18 confirms p_tokenstd ≥ 0.015 alongside v17's flat content_frac (0.35–0.45) and 0.99 accuracy, stop tuning the toy loop—your cmHC + looping MUX architecture is validated
