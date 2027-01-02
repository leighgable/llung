# Schema Conditioning for the Looped cmHC Trunk — Reconciled Plan (v3)

Supersedes `simplicial_speculative_decoding_plan-v2.md` (left unchanged on
disk). Retitled because, as noted in review, Section 4 — how the predicted
schema signal integrates into the cmHC loop — is the core problem; speculative
decoding is one downstream consumer of that integration, not the main subject.

This document reconciles the v2 plan with the actual model (`models/transformer.py`
`LatentLM`, `models/mux_loop.py` `MuxLoop`, `models/residual.py` `CMHC`,
`models/cmhc.py` `CMHCLite`, `models/nextlat_simplicial.py`,
`models/looprig.py`, `models/engram.py`) and the engine (`core/train.py`).
Every section states what the code actually does today, what in v2 breaks
against it, and what to build instead.

---

## 1. Ground truth: what the architecture actually computes

### 1.1 `K` (`n_latents`) is a chain of latent sequence tokens, not per-token depth

In `LatentLM.forward_continuous` (`transformer.py:530-595`):

1. Token embeddings `q_emb = tok_emb(q_ids)` are optionally passed through
   `self.engram_slot(q_emb, engram_mem)` (line 554). **`EngramZeroSlot` sits on
   token embeddings BEFORE the first trunk pass**, not after `h_0` from the
   trunk. In `MuxLoop` `engram_mem` is always `None` → zero tensor → `gate_scale`
   and `mem_proj.weight` get **zero gradient** (confirmed in `cli.py check`
   on the 250m config: 48 grad-free tensors, including `engram_slot`).
2. `h = self.trunk(q_emb, P, cache)` runs the 4-layer trunk **once** over the
   prompt and appends its positions to `cache`. `trunk` already ends with
   `final_ln` (`LatentLM.trunk`, `transformer.py:454`).
3. For `k = 0 .. K-1`:
   - `x = self.to_latent(h[:, -1])` — `Projected` (`feedback.proj`) wrapped by
     `LoopRig`'s `FeedbackWhitener` (ZCA + per-sample RMS rescale to `sigma=0.035`
     + Mann shared-mode damping via `whiten.dmu`/`whiten.prev`);
   - `x = F.normalize(x) * x.norm(dim=-1).mean()` then `x = x + self.step_emb[k]`
     (`step_emb` shape `[loop_max=16, d_model=256]` — `k` must stay `< loop_max`);
   - for `k < K-1`, `h = self.trunk(x.unsqueeze(1), P, cache)` appends **one
     latent position** (`P + k`) to `cache`.
4. The answer pass is **one parallel trunk call**:
   `h = self.trunk(torch.cat([x.unsqueeze(1), tail], dim=1), P, cache)` where
   `tail` is `[<eot>, answer_ids[:-1]]` (or no `<eot>` when `append_eot=False`
   in `forward_ntp`). `h_ans = h[:, -answer_len:]` is the post-`final_ln`
   hidden states, and `answer_logits = self.lm_head(h_ans)` are real
   next-token logits (`val_loss` 8.42–8.68 in the 250m run).

Consequences for v2:

- There is **no** `forward_step`, `init_kv_cache`, `kv_cache[layer][k]`,
  `rollout_horizon`, `SimplicialSchemaConditioner`, or `ContextGatedEngram` in
  the codebase (`rg` over `experiments/` finds none). `ContextGatedEngram` and
  strictly causal `Conv1D` hashing (v2 Phase 1) are entirely hypothetical.
- `K` latent steps run **sequentially along sequence positions** (`x_k` is
  derived from `h` produced by latent token `k`). You cannot run "K_verify=16
  passes of the 4-layer trunk over S=M+1 tokens in parallel along S" — there
  is no such recurrent-depth-over-sequence mode in this architecture.
- Parallel verification of M discrete draft tokens **is** possible, in the
  architecture's own format: place them after `<eot>` following a K_verify
  latent chain and run one causal `trunk` call on the M draft tokens (the same
  geometry as the `answer` pass above). Their logit at index `i` predicts
  draft token `i+1`. That is standard teacher-forced parallel decoding, and
  for greedy/sampling AR equivalence it must match step-by-step `generate`
  decoding (Section 6 gives the exact invariants to make this hold).
- Baseline AR decoding in `LatentLM.generate` (`transformer.py:705-745`) is:
  prompt → K latent steps → `<eot>` → per-token `trunk(tok_emb(tok), P, cache)`.
  `model.core.nextlat_head` is `None` in `MuxLoop` (because `heads.nextlat`
  belongs to `MuxLoop`, while `LatentLM.nextlat` config `enabled` defaults to
  `False`), so `LatentLM.generate` runs **no** NextLat injection/halt.

### 1.2 What the trained NextLat head actually predicts

`MuxLoop` instantiates `NextLatSimplicialHead` via `nextlat_from_microns`
(`nextlat_simplicial.py`), **not** `NextLatMuxHead` (`next_latent_mux.py`):

- `NextLatSimplicialHead` methods are **only** `simplicial_encode` and
  `forward` (+ `engram_slot`). It has **no** `predict_next`, **no** `step`,
  **no** `rollout_horizon`. (`predict_next`/`step` exist on `NextLatMuxHead`,
  which is unused here.)
- `NextLatSimplicialHead` dims (250m config): `d_model=256`, `n_nodes=256`
  (mesh nodes), `k_latent=64` (cortical state `z` dim), `mux_width=4`,
  `d_mem=256`. Mesh shapes verified from `mock_microns`: `B1` = `[256, 1705]`,
  `B2` = `[1705, 2808]` — v2's 256 nodes / 1,705 edges / 2,808 triangles is
  correct.
- **`simplicial_encode(h_r, mux_act)` returns `k_latent` (64) dims, not
  `d_model` (256)**: `u_r` is 256-d mesh node features (`encoder_in` on
  `cat([h_r, mux_act])`, input 512 → 256), Hodge-projected to `u_simp` (256),
  then projected by `basis_psi` (256 → 64). It requires 2D `h_r` `[B, D]` and
  `mux_act` `[B, D]` (sparse `mm` on `u_r.t()`).
- **It is trained on loop-step latents, not sequence positions**, in
  `mux_loop.py::_loop_loss`:
  - `h_loops = lat` — the stacked **feedback latent tokens `x`** `[B, K, D]`
    (post-whitener, post-`step_emb`), not post-trunk hidden states `h_ans`.
  - `mux_embeds = mux_act_embeds` (`_build_mux_action_embeds`) — positional-weighted
    **mean of token embeddings of future trace spans** (`x["mux"]["trace"]`
    chunked into K spans, weights from `positional_weight_table`, span length
    up to `max_span=16`).
  - Transition target at step `r`: `act_step = act_f32[:, r+1].detach()` —
    **teacher-forced FUTURE trace span** (a privileged action signal that does
    not exist at inference) and `h_target = lat[:, r+1]` (the next whitened
    latent token `x_{r+1}`). `z` starts at **zeros**, not at `simplicial_encode`.
  - Closed-loop rollout mismatch: every training step encodes ground-truth
    `h_f32[:, r]` (teacher forcing on state, only `z_r` carried over
    detached). A free M-step rollout feeds predictions back → out of
    distribution unless trained closed-loop.
- **Measured weakness in the completed 250m run** (verified on its
  `metrics.csv` and `latest.pt`): after 2,000 `nextlat` steps (following
  28,000 `ntp` steps, where the head receives no gradients — v2's statement
  that NextLat is off in base pretraining holds for this config):
  - `train_nextlat_loss` ≈ 0.00107, `train_nextlat_pred_err` ≈ 0.00069. These
    numbers look small only because targets `lat` have per-element RMS ≈
    `whiten.sigma` = 0.035 (mean squared element ≈ 1.2e-3) — the smooth-L1
    error is on the same order as the signal's own mean square.
  - `train_nextlat_kl` ≈ 0.00076 nats. Why: the head computes
    `targ_logits = lm_head(h_target)` on `h_target` = whitened latent (per-elem
    std 0.035) with **no `mux_normalize` and no `mux_temperature`**. With
    trained `tok_emb` (per-element rms ≈ 0.22 now), raw logits have std ≈
    **0.11 nats** → softmax entropy ≈ 11.0895 nats vs `ln(65536)` = 11.0904 —
    **the KL teacher distribution is 99.99% uniform over 65k tokens**. D norm
    stayed at 0.99996.
  - For comparison, `LatentLM.mux_logits` (the MUX local loss) uses
    `F.normalize(latents) @ E^T / mux_temperature` with `mux_temperature=0.2`
    — that normalization/temperature is what makes latent-space decoding
    non-uniform, and its target is a **span mixture over up to 16 subwords**,
    not a single next-token distribution.

**Direct fallout for v2 Mode A**: `softmax(F.linear(h_hats, tok_emb.weight))`
from a head trained with raw `lm_head(latents)` yields near-uniform 65k-way
distributions → acceptance rate would be ~1/65536, not a draft distribution.
Decoding latents directly with the unembedding requires trained hidden-state
targets (`h_ans`, post-`final_ln`) OR `mux_logits`-style normalization/temperature
— and even then a span mixture is not an autoregressive next-token distribution.

### 1.3 cmHC router internals and the three loop counters (`cmhc.py`, `looprig.py`)

With `residual: cmhc`, `residual_opts: {n: 4, num_fracs: 1, num_model_layers: 4, ...}`,
`identity_num_hres=0` → all 8 sublayers (4 attn + 4 mlp) use `CMHCLite` with a
24-permutation basis (`4! = 24`):

- In `_CMHCSub.forward` (`residual.py:393-402`), stream state `[B, T, n, D]` is
  reshaped to `[(B*n), T, D]` and `width_connection` rearranges it back to
  `[B, T, n, D]`.
- In `CMHCLite.width_connection` (`cmhc.py:643-705`):
  - `norm = RMSNorm(dim * n_streams)` → dim **1024** (`4*256`), not 256.
  - `_stream_dc_offset` (set by `RouterCenter` pre-hook): when present,
    `router_in = self.norm(residuals - dc)` (`[B, T, 1024]`). This IS v2
    Section 4.1's `RMSNorm(X - mu_X)` — **already implemented** as the
    v16b DC contraction on the router input only. `router_center_global`
    defaults to `False`, so the `_router_input_override` hook is inactive.
  - `wc_weight = router_in @ dynamic_alpha_fn` (`dynamic_alpha_fn` shape
    `[1024, 28]` = 4 branch-read + 24 perm columns).
  - Perm logits are **z-scored across the 24 permutations** before scaling:
    ```python
    z_dyn = dynamic_residual - dynamic_residual.mean(-1, keepdim=True)
    z_dyn = z_dyn / (z_dyn.std(-1, keepdim=True) + 1e-5)
    res_coeff = self.gamma_dyn * z_dyn + static_residual   # line ~693
    res_coeff = softmax(res_coeff / router_tau, dim=-1)    # permutation mixture
    alpha_residual = einsum(res_coeff, perms)              # H_res, [.., 4, 4]
    ```
  - `static_alpha` perm logits were re-initialized by `LoopRig` `reinit_router`
    to gap 2.0 (`-2` everywhere except perm 0 = 0); `gamma_dyn` is a learned
    scalar per sublayer (init 1.0). `perms` use `cmhc_gamma` (`gamma` contraction)
    set per `trunk` call by `EntropyProbe` (`gamma_early=0.5` / `gamma_late=0.9`,
    see below).

Three different "k" counters exist at inference and are easy to confuse:

| Counter | Lives on | Advances on | Reset by | Used for |
|---|---|---|---|---|
| `whiten.k` | `FeedbackWhitener` | each `to_latent` call (`k` used, then `k += 1`) | wrapper on `forward_continuous`, `forward_discrete`, `generate` (not `trunk`/`forward`) | `mu_k`, `W_k`, `dmu_k` |
| `rc.call` | `RouterCenter` | each `model.trunk` call | wrapper on `forward`, `forward_continuous`, `forward_discrete`, `generate` | `k = min(call-1, max_steps-1=31)` → `mu_s[si, k]` DC offset |
| `probe.call` | `EntropyProbe` | each `model.trunk` call (also `self.call`) | `rig.reset_probe()` only (called at start of `_loop_loss`, not NTP, not `generate`) | `k = call - 1` → `gamma` schedule threshold `max(probe._loop_k // 2, 1)` (`probe._loop_k` = `rig.k` from `set_loop_context`) |

Other rig facts that v2 Section 3.3 and Section 5 must account for:

- `FeedbackWhitener`, `RouterCenter` EMA updates and E-prop `D` updates are
  **already frozen** whenever `model.eval()` and/or `torch.inference_mode()`
  is active (`is_grad_enabled()` is False under `inference_mode`, and live
  updates also check `self.training` and `self.update`). No extra locking
  code is needed — but `EntropyProbe` still appends to `probe.rows` on every
  `trunk` call unless `rig.probe.on = False` or `rig.reset_probe()` runs
  periodically (memory leak over long generations).
- **Stale `gamma` and `stream_embed` risk if you bypass `model.trunk` wrappers**:
  `R.set_cmhc_loop_state` writes persistent attributes `hc.cmhc_gamma_override`
  and `hc.router_tau` onto every sublayer. If you call `LatentLM.trunk`
  unbound/directly (like `make_teacher` does) or forget `rig.set_context(k=K_verify)`,
  `gamma` stays at whatever `probe._loop_k` last dictated (e.g. 0.5 vs 0.9 for
  K_verify=16 when `_loop_k` is still 4 from the `[[4, 2000]]` training block).
- `stream_embed` (`boundary_only=True`): `install_stream_embed_scale` wraps
  `forward`/`forward_continuous`/`forward_discrete`/`generate` to reset its
  counter; direct `core.trunk(...)` calls (like `MuxLoop._ntp_loss` plain path)
  never reset it, so `stream_embed` only applies on the very first pass after
  process start. Use `model.core.forward` / a wrapper that resets rig state,
  never bare `core.trunk`, for target decoding.

---

## 2. Review of v2 by section (what to keep, what to fix)

| v2 section | Verdict | Reconciliation |
|---|---|---|
| 1–2 (`SimplicialSchemaConditioner` emitting `u_schema` + `h_hat` at sequence steps `t+m`, Mode A direct LMHead) | Aspirational, not in code; direct decode of current `h_hat` yields near-uniform logits | Define the conditioning interface and a position-target rollout predictor explicitly (Section 3 below). Retrain readout on `h_ans` (post-`final_ln`) for next-token decoding. |
| 3.1 Multi-step horizon `H = M` | Right instinct, wrong target/action basis | Current head is 1-step teacher-forced on loop latents with future trace spans as actions. Horizon training must use the inference-available action representation (expected/draft token embeddings) and closed-loop state feedback. |
| 3.2 Zero-shock conditioning | Correct principle | Zero gates/projection rows give exact identity at step 0, provided verifier target does not depend on test-time priors (Section 4). |
| 3.3 Frozen buffers | Already handled by `eval()`/`inference_mode()` | Add explicit `probe._loop_k = K_verify`, `rig.probe.on = False`, and per-pass rig counter resets (Section 6). |
| 4 Conditioning ablation (main section) | Good structure; exact hook tensors/dims and ablation wiring need correction | See Section 4 (core of this plan). |
| 5 Reference decoder | Does not run on current model; breaks losslessness | Uses nonexistent APIs; draft `q` omits `temperature`; verification `verify_priors` is shifted one position relative to logits AND padded with zeros; `kv_cache.clone()` / `truncate_to` don't exist (`DynamicCache` has `crop(tokens_to_remove)`, `PrefixSlidingRingCache` cannot be cropped); prefix priors anchored at old `h_last` change between cycles. Corrected spec in Section 6. |
| 6–7 Roadmap, KV sharing, stochastic K | Partly inapplicable | KV cache holds positions (latent tokens + discrete tokens interleaved), not `[layer][k]` iteration slots. The `K_draft`-loop KV reuse and `K_draft` shallow-prefix reuse do not transfer across different sequence layouts. Note also: stochastic `loop_sampler` in `mux-cmhc-250m` config is **`fixed` with `n_latents=4`** (not stochastic K ∈ {4,6,8,12,16} as v2 Section 7 claims) — `K=4` was trained in phase 2 and `K≈4` in NTP (`n_latents=4`), whereas **`K_verify=12..16` is far outside the current model's trained loop depths**. |

That last point deserves emphasis: in the 250m run, `loop_sampler: fixed`,
`n_latents: 4`, `loop_max: 16` (`step_emb` rows up to 15 exist and `max_steps: 32`
in rig, but `to_latent` only trained `k=0..3` `whiten` slots meaningfully and the
loop was run at K=4). Verifying at `K_verify=16` is itself an extrapolation —
measure standalone `K=12` and `K=16` target accuracy before using them as a
reference distribution.

---

## 3. Reconciled model seam: `schema_conditioner` on `MuxLoop`

Keep the target trunk and `MuxLoop` API unchanged by default. Add an opt-in
`schema` config block under `model` (`MuxLoop` kwargs), off when absent so
existing configs and checkpoints behave bit-for-bit.

### 3.1 What the prior signal is and where it comes from

Separate two prior sources (both must be pure functions of the **committed
context** if ever used by the verifier):

- `rollout_prior` (for drafting): free `m = 1..M` rollout of the simplicial
  SDE in `z`-space (`k_latent=64`), starting from `z_0` encoded from the last
  verified state and advancing with an inference-available action embedding.
  - In training, replace ground-truth trace-span `mux_act_embeds` with the
    inference-time action representation: e.g. `act_embed = probs @ E` (soft
    expected embedding from `lm_head` at temperature `T`) or `tok_emb(draft_tok)`,
    at the same dimensionality `d_model`. Keep this consistent in train and
    rollout (no future ground-truth trace spans at rollout time).
  - Closed-loop multi-step training: unroll `m = 1..M` feeding predicted state
    back into `simplicial_encode` (rather than ground-truth `h[:, r]`), with
    teacher-forcing fraction annealed (`1.0 -> 0.0` over the first ~300 steps).
  - Output `u_m`: choose explicitly `d_prior` (`k_latent = 64` if `u_m = z_m`,
    or `d_model = 256` if `u_m = readout(z_m)`). Use `u_m = readout(z_m)`
    (`d_prior = d_model = 256`) for FiLM compatibility and keep `z_m` separate.

- `position_prior` (for verifier, only if verifier conditioning is enabled
  later): computed causally per position from that position's own prefix
  state — never from a fixed-distance horizon anchored at cycle start.

### 3.2 Predicting sequence-position targets for Mode A / drafting readout

For Mode A (`h_hat` → `lm_head(h_hat)`) to predict the next token rather than a
whitened latent token, train a readout against **post-`final_ln` trunk hidden
states at answer positions**:

- Target: `h_target = h_ans[:, m].detach()` (`[B, D]`, where `h_ans` comes from
  `forward_continuous(...)`'s answer pass or an NTP teacher-forced pass).
- Predictor loss:
  - latent regression: `F.mse_loss(h_hat_m, h_target)` or `smooth_l1` (now on
    LN-scaled states, O(1) scale rather than 0.035-RMS vectors);
  - distillation KL against the actual next-token teacher distribution:
    `p = softmax(lm_head(h_target).float() / T_teach)` and
    `q = log_softmax(lm_head(h_hat_m).float() / T_teach)`, `F.kl_div(q, p)`
    at `T_teach = 1.0` (or the decoding temperature — match draft/verify `T`
    at inference too).
- In `MuxLoop` `heads.nextlat` config, add `target_space: "latent" | "hidden"`
  (default `"latent"` preserves the current run's behavior; `"hidden"` uses
  the new position-target readout). This is a new loss term alongside or in
  place of the loop-step KL, not a silent change to `NextLatSimplicialHead`'s
  existing semantics.

---

## 4. Core section (reconciled v2 Section 4): conditioning ablation

### 4.1 Decisive simplification for clean attribution: verifier = unconditioned target

For the first ablation, apply schema conditioning **to the draft path only**
(or to a designated conditioning mode toggled by context) and keep the
`K_verify` target distribution **free of `u_schema`**.

Why:

1. Full-depth `K_verify` quality (`SFT Cross-Entropy`, Pass@1) is then
   **guaranteed unchanged** by conditioning — it measures the SFT-ed trunk,
   not an interaction between priors and deep loops. In v2 Section 4.3 item 2,
   "ensures top-down conditioning never degrades full-depth reasoning" becomes
   automatic rather than hoped for.
2. Leviathan/Chen losslessness holds against the SFT model's own AR
   distribution, with zero anchor-shift or position-zero-prior artifacts.
3. Any acceptance lift at `K_draft` is cleanly attributable to draft
   conditioning (the hypothesis of Section 4), uncontaminated by verifier drift.

A second-stage ablation can test conditioning on the shared trunk (verifier
included), using position-local priors computed per committed prefix (never
horizon-anchored `u_schema` rolled out from cycle start).

### 4.2 Exact injection sites and tensor shapes

Use one conditioning module **per cmHC sublayer** (`ModuleDict` over the 8
`_CMHCSub` instances, keyed by a stable name such as `blocks.0.attn`, derived
from module traversal order — not hard-coded parameter-name guesses). All
prior projections take `d_prior` (default 256 for `u = readout(z)`).

**Option 1 — Router Prior (`router_prior`), two placement choices:**

- *Recommended: permutation-logit bias (post-z-score).* Add directly to
  `res_coeff` in `CMHCLite.width_connection` right after
  `res_coeff = self.gamma_dyn * z_dyn + static_residual` (and before
  `router_tau` division + softmax):
  ```python
  bias = getattr(self, "_router_prior_bias", None)  # [B, T, 24], detached-free graph tensor
  if bias is not None:
      res_coeff = res_coeff + bias
  ```
  - `route_proj`: `nn.Linear(d_prior, 24, bias=False)` with default random
    init plus `alpha_prior` scalar gate initialized to `0.0` (step 0 exact
    identity; `alpha_prior` gets non-zero gradient immediately, and
    `route_proj` starts receiving gradient once `alpha_prior` leaves 0).
    Alternatively, zero-init `route_proj` with NO scalar gate (`alpha = 1`
    fixed). Never zero-init BOTH the projection weights and the scalar gate
    together: at `alpha=0` and `W=0` both gradients `dL/dalpha` and `dL/dW`
    are identically zero — a dead initialization.
  - Per-permutation logit bias bypasses the post-matmul z-scoring and the
    `dynamic_alpha_fn` bottleneck, so `alpha_prior` and the SNR metric have
    direct meaning (std of added logits vs `z_dyn` std = 1).
  - Bias is computed per trunk input position from `u` (broadcast over
    sequence positions of a chunk, or sliced per position if `u` is per-position).

- *Alternative: pre-matmul `router_in` bias (v2's formula).* To match v2's
  `router_normed + alpha_prior * W(u)`, note `router_in` lives on the
  **DC-centered** branch (`residuals - _stream_dc_offset` then `hc.norm` at
  `cmhc.py:666-669`). There, `route_proj` maps `d_prior -> n * d_model` = 1024,
  NOT `d_model` → `router_dim` must be `n * d_model` (1024). Inject via an
  explicit hook on `router_in` (not on `normed`, which also feeds
  `dynamic_beta_fn` and would perturb write gates unintentionally!). Because
  `dynamic_residual` is z-scored afterward, common-mode components of the
  bias are cancelled and scale is normalized — measure SNR **after**
  `dynamic_alpha_fn` and z-scoring, not in 1024-d router input space.

**Option 2 — Entry FiLM (`entry_film`), exact placement:**

- v2 places FiLM "after `EngramZeroSlot` and before `to_latent` / FeedbackWhitener".
  Those two points are NOT adjacent in code: `EngramZeroSlot` is on `q_emb`
  before the prompt trunk; `to_latent` takes `h[:, -1]` after the trunk.
- Define the exact seam in `LatentLM.forward_continuous` (and `forward_ntp` via
  `forward_continuous`): at latent feedback step `k`, immediately after
  `x = self.to_latent(h[:, -1])` and before `F.normalize`/`step_emb`
  (or immediately after `step_emb` — pick one and name it; below we place
  it right after `to_latent`):
  ```python
  if schema_cond is not None and schema_prior_for_step is not None:
      x = schema_cond.apply_entry_film(x, u_step)  # x, u_step both [B, D] (2D!)
  ```
  Shapes are **2D `[B, D]`** here (`h[:, -1]` is `[B, D]`), matching
  `EngramZeroSlot`'s `[B, S, D]`-agnostic linear ops; v2's wrapper works on
  either as long as `u_schema` has the matching leading dims (`[B, 1]` vs
  `[B]` — broadcast `[B, D]` over `h` `[B, T, D]` requires `u[:, None, :]`).
- Placement AFTER `to_latent` avoids having `Projected` and ZCA rotation `W_k`
  scramble `beta`; note however that the subsequent
  `F.normalize(x) * mean_norm + step_emb[k]` still normalizes vector direction
  and adds a fixed step bias, so `gamma`/`beta` magnitudes partly wash out.
  Measure SNR **after** `step_emb` (`||x_conditioned - x_unconditioned|| /
  ||x_unconditioned||`), not inside FiLM, and keep `beta` regularized if
  `content_frac` drops.

**Scope of conditioning across `k`:**

- v2 `router_prior` applies "across `k = 0..K-1`". Define whether `u_schema`
  for loop step `k` is `u_m` constant across `k` (chunk prior broadcast across
  the loop) or `u_{m,k}` from `k` steps of SDE rollouts. Simplest first test:
  **chunk prior constant across `k`** (one `u_m` per draft position, injected
  at all latent feedback steps `k` of that draft position) — matches the
  single `forward_continuous` loop structure without inventing per-loop-step
  SDE targets.

### 4.3 Wrapper code (corrected init, dims, single ownership)

```python
class SchemaConditioningModule(nn.Module):
    """One instance PER cmHC sublayer (or shared entry-FiLM at loop level).
    Exactly one zero in each gate path (never zero weight AND zero gate):
      - router_bias: W random small (default init), alpha_prior = 0.0 gate
        -> step 0 exact identity, nonzero grad to alpha_prior AND (next step) W;
      - entry_film: film_gamma/film_beta weights zero-init (no scalar gate
        needed) -> step 0 exact identity, nonzero grad to W at step 0.
    """
    def __init__(self, d_prior: int, d_model: int, n_perms: int = 24,
                 mode: str = "router_prior", use_router_bias: bool = True):
        super().__init__()
        assert mode in {"none", "router_prior", "entry_film", "hybrid"}
        self.mode = mode
        if mode in {"router_prior", "hybrid"}:
            self.route_proj = nn.Linear(d_prior, n_perms, bias=False)  # -> 24 perm logits
            self.alpha_prior = nn.Parameter(torch.zeros(1))
        if mode in {"entry_film", "hybrid"}:
            self.film_gamma = nn.Linear(d_prior, d_model, bias=False)
            self.film_beta = nn.Linear(d_prior, d_model, bias=False)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_beta.weight)
        self.last_router_prior_snr = None  # populated for metrics (detached)

    def apply_router_prior_logits(self, res_coeff: torch.Tensor,
                                  u_schema: torch.Tensor | None) -> torch.Tensor:
        if u_schema is None or self.mode not in {"router_prior", "hybrid"}:
            return res_coeff
        delta = self.alpha_prior * self.route_proj(u_schema)
        # log u_schema / u over last dim broadcast to [B, T, n_perms]
        while delta.dim() < res_coeff.dim():
            delta = delta.unsqueeze(-2)
        with torch.no_grad():
            num = delta.float().norm(dim=-1).mean()
            den = res_coeff.detach().float().norm(dim=-1).mean().clamp_min(1e-8)
            self.last_router_prior_snr = float(num / den)
        return res_coeff + delta.to(res_coeff.dtype)

    def apply_entry_film(self, x: torch.Tensor, u_schema: torch.Tensor | None) -> torch.Tensor:
        if u_schema is None or self.mode not in {"entry_film", "hybrid"}:
            return x
        while u_schema.dim() < x.dim():  # [B, D] -> [B, 1, D] when x is [B, T, D]
            u_schema = u_schema.unsqueeze(-2)
        return x * (1.0 + self.film_gamma(u_schema)) + self.film_beta(u_schema)
```

`res_coeff` above is passed as the **pre-softmax logit vector**
(`gamma_dyn * z_dyn + static_residual`, shape `[B, T, 24]`), renamed in
`cmhc.py` to avoid confusion with post-softmax probabilities. Adding a bias
parameter hook (`hc._router_prior_bias`) through `R.set_cmhc_loop_state` or a
small `schema` argument on `_CMHCSub` keeps `EntropyProbe`'s monkeypatch of
`_record_hres_capture_state` untouched. Always clear transient
`hc._router_prior_bias` after use (or recompute every `trunk` call) — stale
bias left on a module would silently leak into eval / teacher passes.

### 4.4 Running the 4 arms in `core/train.py` (not sequential phases)

Do **not** put the four arms in one run as four `train.phases` entries — that
would train arm 0's checkpoint into arm 1, not compare independent arms from
the same checkpoint. Instead:

- Four configs (one per arm), each warm-started from the **same** checkpoint:
  `init.checkpoint: <sft-or-pretrain-ckpt>`, `init.strict: false` (new
  conditioning params absent from the checkpoint stay at zero-safe init;
  verify in the `init:` load report that ONLY `schema_cond.*` keys are missing),
  `init.restore_aux: true` (same LoopRig whitener/router EMAs at start).
- SFT data & phase: `core/train.py` has modes `pretrain | distill | ga | rl`
  (no `sft` or `vpo` mode — `cli.py`'s `vpo` enum is unused by `train.py`'s
  `MODES`). Use `mode: pretrain` with one named phase, e.g.
  `{name: schema_sft, lr: ..., steps: 1000, warmup_steps: ...}` and a task
  factory serving reasoning windows / trace batches. `MuxLoop` phase routing
  is name-driven:
  - `phase == "ntp"` with `ntp_loop: true` runs `forward_ntp` (raw next-token
    CE through the latent loop, `append_eot=False`) — the cleanest SFT hook
    for chunk-level next-token CE and `K_draft` shallow-loop drafting.
    `MuxLoop` currently checks `self._phase == "ntp"` by exact name, so
    either name the SFT phase `"ntp"` in a dedicated SFT run OR generalize
    `MuxLoop` phase membership to a config list (`ntp_phases: ["ntp", "schema_sft"]`)
    — prefer generalizing via config over overloading magic phase strings.
  - `_loop_loss` (`nextlat` / `jepa` / other non-ntp phases) serves MUX
    composite batches from `TokenMux` (`step > ntp_steps` switches
    `TokenMux.sample` to `{"mux": ...}`; note `TokenMux.sample` switches on
    `step <= ntp_steps` — with `step` passed by the engine as global optimizer
    step starting at 1, set `ntp_steps: 0` for a pure loop-phase run or a
    dedicated SFT task).
- Freezing vs training trunk:
  - If trunk weights are trained during SFT, the target model changes during
    SFT — fine for comparing SFT quality, but draft/verify parity must be
    measured against the **same frozen verifier weights** at eval time
    (use a frozen copy of each arm's current model or eval-mode trunk for
    both draft and verify inside acceptance metrics).
  - `MuxLoop` already has `freeze` / `unfreeze` constructor globs; if you
    freeze trunk parameters, ensure `train.param_groups` rules still cover
    every parameter (engine requires full coverage even for `requires_grad=False`
    params; torch optimizers and HOLON skip `p.grad is None`). Also ensure
    holon-routed params are 2D matrices with `min(dim) >= 4` (P1 guardrail).
- `cmHC` health metrics on every row: `train_H_latent`, `train_content_frac`,
  `train_erank` are only produced in `_loop_loss` (not plain NTP). Add a
  lightweight router-entropy / latent-stat computation to whichever SFT path
  the arms run so guardrails have data on every logged row.

### 4.5 Corrected metrics and guardrail baselines

Measured baselines from the completed 250m run (`nextlat` phase, last 2,000
steps) so thresholds are calibrated to reality, not guesses:

| Metric | Source in code | Measured in 250m run | v2 guardrail | Reconciled threshold / note |
|---|---|---|---|---|
| `H_latent` | `EntropyProbe.summary` (`H / ln(24)`) | median 0.491, p5 0.458, p95 0.574 | `0.45–0.75` | Keep `0.45–0.75` on `train_H_latent` for loop phase — consistent with observed p5 0.458 |
| `content_frac` | `latent_stats` on stacked `lat` `[B, K, D]`: `||z - z.mean(0)||_F^2 / ||z||_F^2` where mean is over **batch** `B` (per loop step) — fraction of energy not in the batch-shared DC vector | median 0.396, p5 0.348 | `>= 0.35` | `>= 0.30` alarm (`<0.35` already hits baseline p5 0.348); note it tracks batch-shared DC in latent space, not per-position sequence DC |
| `erank` | `effective_rank(lat)` = `exp(H(SVD)) / min(B*K, D)` — normalized 0–1 | median 0.731, p5 0.664 | `>= 0.60` | Keep `>= 0.60` (comfortably below p5 0.66) |
| `p_tokenstd` | `EntropyProbe.router_stats()` — **0 of 2,000 `nextlat` rows in `metrics.csv` contain it** | unlogged | `>= 0.030` | Fix logging first (see below), then set baseline from measured median × 0.7 |

**Why `p_tokenstd` is missing from `metrics.csv`**: `router_stats()` is only
merged into `parts` inside `if train: if probe.stats_on:` (which fires on
`step % probe_every == 0`). `metric_fields` builds the CSV header from the
no-grad dry call (`train_part_names`) and `exp.evaluate()` — neither includes
train-only periodic keys. `csv.DictWriter(..., extrasaction="ignore")` then
**silently discards** `train_p_tokenstd` on the steps it is computed.
Fix: compute and include `p_tokenstd` in `parts` on **every** call (cheap —
reuse the hook rows, or compute over a fixed small slice), and for periodic
metrics return `0.0` placeholders on non-probe steps in dry/eval so the
column exists in `metric_fields` and `train.guards` (which skip missing
columns silently — `continue` — and also skip `""`? Note `float("")` raises
`ValueError` inside `_Guards.check` which is caught by `except (KeyError,
TypeError, ValueError): continue` — so empty cells never trip guards).
Never rely on a metric that is blank on non-probe rows for `streak` guards
without accounting for skipped rows.

**New metrics to emit on every `parts` call** (so columns exist at run start):
`train_schema_alpha` (`alpha_prior` mean), `train_router_prior_snr` (mean of
`||bias_logits|| / ||z_dyn||` — target 0.1–0.4 against unit-variance `z_dyn`,
or post-softmax KL divergence between biased and unbiased permutation
mixtures, which is even more interpretable: `KL(p_mix || p_base)` per
sublayer in nats — target e.g. 0.01–0.15 nats), `train_film_delta_rms`
(`||x' - x|| / ||x||` at loop entry — target 0.05–0.3), and primary draft
metrics:

- `val_draft_accept_rate` (at `K_draft = 2` and `4` vs frozen `K_verify`
  verifier on a fixed held-out prompt set, deterministic seed, temperature
  fixed — both draft and verify at the SAME `T`). Use `T = 1.0` for clean
  lossless rejection sampling AND also log greedy acceptance (`argmax` match
  rate — less noisy on small sample sizes).
- `val_draft_kl` (`KL(p_verify || q_draft)` per horizon position `m = 1..M` —
  compute all positions on the same committed contexts from one teacher-
  forced verify pass, not only accepted prefixes, to avoid selection bias).
  Note the selection-bias trap in v2's metric: acceptance rate measured only
  on already-accepted chains biases toward easy contexts; teacher-forced
  positions remove it.
- `tau_eff` (`mean_tokens_per_verify`) and wall-clock speedup at `batch_size=1`
  measured with `torch.cuda.synchronize()` before/after — on ROCm/Triton
  kernels and `Eval` wrapper overhead, small models are often launch-latency
  bound rather than memory-bandwidth bound (so v2's 2.5–3.2x speedup formula
  must be validated against measured per-call latency of draft step vs verify
  chunk, not assumed FLOP ratios).

---

## 5. Training loss & integration for multi-horizon drafting

Add to `MuxLoop.training_loss` (behind `model.schema.enabled`, default off):

1. **Teacher pass (target `K_verify`, unconditioned)** under `torch.no_grad()`:
   compute `h_ans` (or prompt/continuation hidden states for `forward_ntp`)
   and `p_verify = softmax(lm_head(h_target).float() / T)`.
2. **Draft pass** at `K_draft` (either shallow loop depth in a latent chain
   — i.e., `n_latents=K_draft` in `forward_ntp`/`forward_continuous`, which is
   the architecture's actual meaning of shallow `K` — or direct `h_hat` readout):
   - predict `q_draft = softmax(logits_draft / T)` on **teacher-forced
     prefixes** (standard sequence-level KD: all positions `m` get gradients,
     unlike sample-only drafts which starve rejected positions of signal);
   - loss: `lambda_kd * KL(p_verify || q_draft) + lambda_ce * CE(q_draft, y)`
     + latent/pred regression `lambda_lat * MSE(h_hat, sg(h_target))`
     (+ existing NextLat loss if kept).
   - Train on teacher-forced prefixes, and periodically do closed-loop draft
     rollouts (scheduled sampling) so `q_draft` learns to recover from its
     own draft errors at positions `m > 0` (speculative decoding only queries
     position `m` when positions `<m` matched drafts, not ground truth).
3. **Conditioning signal during training**: supply `u_schema` computed from
   context only (the exact same function used at inference — no ground-truth
   future trace spans in `u_schema`). This is the most important alignment
   rule of Section 3/4: any information leak of future target tokens into
   `u_schema` during training yields high training KL/acceptance and zero
   inference acceptance.
4. **VPO / RL**: not part of this ablation. (`saccade_phases.py` VPO is a
   separate vision-model library; `core/train.py` has no VPO mode.) Run the
   conditioning ablation in SFT first; RL fine-tuning can follow later with
   its own trainer.

Param groups for SFT with `core/train.py` P1 routing:
- `schema_cond.*` projections default to AdamW (fallback `*` rule); if you
  want HOLON on `schema_cond` matrices, their dims (`24 x 256` or `256 x 256`)
  satisfy `min(dim) >= 4` only for the 256x256 ones — 24x256 works (`min=24 >= 4`),
  all 2D here qualify, keep them on AdamW for stability.

---

## 6. Inference & lossless speculative decoding — corrected spec (later milestone)

Only build this after Section 4's SFT ablation proves conditioning lift and
after verifying `K_verify` (try `K_verify` values the model was actually
trained near first, e.g. `K = 4` and `K = 8`, before extrapolating to 16).

### 6.1 APIs that must be added (real signatures on `LatentLM` / `MuxLoop`)

- `LatentLM.forward_decode(input_ids: Tensor, cache: Cache, prefix_len: int) -> Tensor`:
  embeds `input_ids`, calls `self.trunk(emb, prefix_len, cache)`, returns
  `self.lm_head(h)` and `h` (last hidden states). Do NOT wrap it in a way that
  resets `probe.call` or `rc.call` mid-sequence if that changes `gamma`/`mu_s`
  relative to baseline — instead see the determinism invariant below.
- KV cache:
  - Use `transformers.DynamicCache()` (no ring eviction; `crop(tokens_to_remove)`
    removes the trailing N positions and works for rollback). Pass
    `use_cache` via `self.trunk` with `attn_impl="eager"` (reference) or Triton
    (`attend_cached` accepts any `transformers` `Cache` — verify Triton with
    `DynamicCache` on one small batch before relying on speed).
  - Do NOT use `PrefixSlidingRingCache` for speculative decoding:
    `PrefixSlidingRingLayer.crop` raises `NotImplementedError` ("evicted tokens
    are gone"), and speculative drafting mutates ring slots in place.
  - `kv_cache.clone()` does not exist on `DynamicCache` in transformers 5.22 —
    snapshot with `copy.deepcopy(cache)` before verification (or before
    drafting), and restore from the snapshot rather than relying on crop math
    (simpler and exact even for multi-position appends).
  - Keep `window` and positions in mind: `prefix_length = P` is fixed (prompt
    length); `rel_bias` and causal masks index positions by cache offset, so
    latent tokens occupy sequential positions after the prompt. Verification
    geometry must match baseline AR decode geometry **token-for-token in
    position index** — if baseline `generate()` interleaves K latent positions
    before `<eot>`, the verifier's cache must contain those exact K latent
    positions at those exact indices, and draft tokens go at consecutive
    positions after `<eot>`.

### 6.2 Bit-exact parity test (mandatory gate before measuring acceptance)

Write `test_speculative_parity.py` asserting that for `T = 1.0` and fixed seed:
1. **Baseline AR = unconditioned verifier chunk**:
   - Decode N tokens one-by-one with `forward_decode` + `DynamicCache`.
   - Reset from the prompt, run the K latent steps once, then run
     `forward_decode` on chunks of length `M+1` with KV snapshot/rollback at
     random accepted counts `n = 0..M`, feeding back the committed tokens.
   - Assert logits at every committed position match to `< 1e-4` (fp32
     reference; bf16 matmul batch-size effects on Triton kernels can cause
     small numeric differences — test `attn_impl="eager"` in fp32 on GPU/CPU
     for bit-level comparison and allow tiny bf16 tolerance on Triton).
   - Watch out for the three counters (`whiten.k`, `rc.call`, `probe.call`),
     `stream_embed` boundary counter, `hc.cmhc_gamma_override` and
     `hc.router_tau` persistence:
     - `gamma`/`router_tau` must equal what sequential answer decoding sees
       (`gamma_late`, `tau=1.0` — force `R.set_cmhc_loop_state(core, gamma=...,
       router_tau=1.0)` explicitly per pass so it never depends on call count);
     - `mu_s` index `min(rc.call - 1, 31)` must match sequential decode at
       the same absolute position — since sequential decode after K latents
       quickly exceeds `max_steps - 1 = 31` (clamps to slot 31) while early
       answer positions use slots `K+1...`, either reset `rc.call` explicitly
       to a fixed value for all answer passes OR verify parity against
       `forward_continuous`-style teacher forcing where all answer positions
       share the same pass index (parallel teacher forcing already gives
       `mu_s` at one `k` for all positions!). The cleanest target definition:
       **define target `p` as parallel teacher-forced trunk on `[latents, <eot>, prefix_tokens]`**
       — one trunk call where all positions share the exact same `mu_s` and
       `gamma`, and causal attention guarantees each position only sees its
       own prefix! Then parallel chunk verification with KV cache and
       single-token decode BOTH run the trunk on only the new tokens after
       `<eot>` — if single-token decode uses the same `mu_s` slot (set `rc.call`
       so `k` is the answer-pass slot for every answer token), they match.
       Explicitly pin `k_router` for answer decoding rather than letting a
       free-running `call` counter choose different `mu_s` slots. This must
       be fixed and documented for ANY chunked decoding of this model.

### 6.3 Draft & rejection sampling rules

- **Temperature**: divide logits by `temperature` in BOTH `q` and `p` before
  softmax (`q_probs` computed inside draft at temperature `T`). Use `eps=1e-8`
  clamp only for numerical guards, and compute `norm(max(0, p - q))` in
  float32; if `p - q` is all zeros (numerical degenerate case — only possible
  if `q` puts zero mass outside p's support, prevented by `q` softmax being
  strictly positive), fall back to sampling from `p`.
- **Alignment of `p_probs` and `draft_ids`**:
  `verify_input = [last_committed_tok, draft_0, ..., draft_{M-1}]` (length
  `M+1`). `p_probs[:, i]` (logits at input index `i`) is the distribution for
  token at sequence position `last_pos + i + 1` — i.e. `p_probs[:, m]` is the
  verifier distribution for `draft_ids[:, m]`, and `p_probs[:, M]` is the
  bonus distribution after all M drafts. (Check v2's code: `p_probs[:, m]`
  for `m` in `0..M-1` and `p_probs[:, M]` for bonus IS aligned — only the
  `verify_priors` list in v2 was shifted by one (`zeros` at index 0 and
  `u_schemas` at `1..M`). With verifier unconditioned (`schema_prior=None`),
  this whole class of prior-alignment bugs disappears.)
- **KV handling per iteration**:
  1. Snapshot `base_cache = deepcopy(kv_cache)` before verification.
  2. Run `forward_decode(verify_input, kv_cache)` on `kv_cache` (which
     currently ends at the last committed token's position — note
     `last_committed_tok` is already in `kv_cache` from the previous
     iteration if you fed it, so feed only `draft_ids` of length `M`, not
     `M+1`, OR feed `verify_input` and track exact lengths by
     `cache.get_seq_length(layer_idx)` — never guess offsets by counting
     loop indices, always read `get_seq_length()`).
  3. After choosing `n_accepted` and `bonus_tok`, restore
     `kv_cache = base_cache`, then feed the `n_accepted` accepted draft
     tokens (committed tokens, without the bonus token) once so their KV
     entries are clean and committed — `bonus_tok` is fed at the start of
     the next iteration. Simple, zero off-by-one risk, negligible extra cost
     for `n_accepted <= M` tokens at batch 1.
- **EOS**: do not stop the rejection loop merely because an *unaccepted* draft
  token equals EOS; v2's `if (step_tokens == eos_token_id).any(): break` checks
  only `step_tokens` (accepted + bonus — correct), but should truncate
  `out_ids` right after the first EOS so trailing tokens after EOS in a batch
  are not returned.
- **Mode A drafting**: only after retraining `readout` on post-`final_ln`
  next-token hidden states (Section 3.2). Check draft entropy before
  benchmarking — `q` with near-uniform entropy (~11.09 nats on 65k vocab)
  cannot yield non-trivial acceptance.

### 6.4 Benchmark protocol

- Measure baseline `K_verify` AR decode tok/s and verify chunk decode tok/s on
  the same hardware (`torch.cuda.synchronize()`, batch 1, fp32/bf16 as run),
  plus Mode A and Mode B at `M ∈ {4, 6, 8}`.
- Use an analytical expected-throughput model calibrated from **measured**
  per-step latencies `t_draft_step`, `t_verify_chunk(M)`:
  `E[tokens] = sum_{k=0}^{M} P(accept >= k)` (from measured per-position
  acceptance `alpha_m`, `P(accept >= k) = prod_{j<k} alpha_j`),
  `tokens/s = E[tokens] / (M * t_draft_step + t_verify_chunk(M) + t_overhead)`.
  Reject configs whose acceptance lift is eaten by drafting cost.

---

## 7. Revised phased roadmap (reconciled)

Each phase is independently testable on tiny CPU configs (using
`core/tests/toy_models.py` style + tiny `MuxLoop` like `core/tests/test_mux_loop.py`)
before any GPU run, and reuses the P1–P4 optimizer-stack machinery from
`HOLON_CBP_INTEGRATION_PLAN.md` without touching it.

### Phase A — Prior production & horizon readout (reconciles v2 Section 3) — DONE

- `models/schema_rollout.py`: `SchemaRollout` — the SDE unroll
  (`rollout(h0, actions, states=None, teacher_frac) -> (u_schemas [B, M, D],
  zs [B, M, k_latent])`), weight-name-compatible with the head
  (`load_head_weights`), factory `schema_rollout_from_microns`. Actions are
  expected embeddings from the model's own distribution (no-leak rule);
  scheduled sampling draws RNG only under grad.
- `models/mux_loop.py`: `model.schema` config block (off by default);
  `_schema_train` runs the horizon rollout against post-`final_ln` teacher
  states with the closed-loop anneal (`closed_loop_steps`, tf = 1 - step/N);
  loss = `w * (kd_w * KL(p_teach || q_draft) + lat_w * MSE)` at `t_teach`.
  Verified live on the 250m warm start: `schema_kl` ~10 nats vs the head's
  0.0007 near-uniform KL — the target-space fix works.
- Tests: `models/tests/test_schema_rollout.py` (6: shapes/determinism,
  causal no-leak, TF vs closed loop, RNG discipline, grads, weight sharing).

### Phase B — Section 4 conditioning ablation (the core deliverable) — CODE DONE, ARMS READY

- `models/schema_conditioning.py`: `SchemaConditioning` manager + per-sublayer
  `SchemaConditioningModule`. Router prior = permutation-logit bias injected
  in `CMHCLite.width_connection` AFTER the v18 z-score, BEFORE tau/softmax
  (transient `_router_prior_bias`, cleared on read; answer pass bias-free via
  try/finally; `make_teacher` strips it before deepcopy). Entry FiLM at the
  exact seam: after `to_latent`, before normalize/`step_emb`, 2D [B, D].
  Exactly one zero per gate path (random `route_proj` + zero `alpha_prior`;
  zero FiLM weights, no gate) — the dead-init trap is documented and tested.
- Draft pass = `forward_ntp(n_latents=K_draft, schema_u, schema_cond)` — the
  architecture's real shallow depth; rig EMAs + probe frozen during it; arm 0
  runs the SAME draft loss with a no-op manager so the ablation isolates the
  mechanism, not the loss terms.
- Stable parts on every call: `schema_pred_err/kl/tf/draft_kl/draft_ce/alpha`,
  `router_prior_snr` (tensor accumulators, drained at row time — no per-call
  syncs), `film_delta_rms`; `p_tokenstd` now a stable column (the 250m silent
  CSV-drop fix: always-key + bounded tok_rows); `H_latent/content_frac/erank`
  on the ntp loop path. `ntp_phases` config generalizes phase membership
  (arms name their SFT phase `schema_sft`).
- Tests: `core/tests/test_schema_conditioning.py` (7): parts+grads, BIT-EXACT
  zero-shock for all 3 modes, conditioned==unconditioned forward at init,
  conditioning bites once gates move, cond-param grads, engine end-to-end
  columns, and the money test — chunked+resumed schema/cond run reproduces
  the uninterrupted run bit-for-bit.
- Arm configs: `experiments/configs/mux-cmhc-250m-schema-arm{0..3}-hostbound.yaml`
  (unconditioned / router_prior / entry_film / hybrid; identical warm start,
  1000-step `schema_sft` phase, single AdamW — only `cond_mode` differs).
  `cli.py check` passes on GPU; 33 missing warm-start keys = exactly the new
  schema params.
- Bugs found en route: (1) ModuleDict keys can't contain dots (sublayer paths
  sanitized); (2) res_coeff is 4D [B, T, f, 24] — the bias must pad middle
  axes, never batch/permutation; (3) `random.randrange` in cmhc construction
  needs `train.seed_everything`, not `torch.manual_seed`; (4) direct
  `forward_ntp` calls without `rig.reset_probe()` diverge on the gamma
  schedule (pre-existing; v3 6.2 invariant — the tests now carry the
  discipline); (5) looprig liveness guard false-positive: a CONVERGED EMA
  trips the 1e-9 frozen-rms check (hit by the HOLON P4 arm) — now a 50-row
  streak; the not-advancing check stays immediate (p4-armB relaunched).
- NOT YET RUN: the 4 GPU arms (queue after P4 arms finish) and the acceptance
  evaluation of v3 4.3.

### Phase C — Lossless verifier plumbing & parity gate — DONE

- `LatentLM.forward_decode(input_ids, cache, prefix_len) -> (logits, h)`:
  trunk on the new positions only; the caller pins rig state.
- `LoopRig.pin_call(slot)`: pre-sets the router-center/probe call counters
  so the NEXT trunk pass indexes mu_s/gamma at `slot` (the wrappers
  increment-then-read). Decoding that bypasses the wrapped entry methods
  must pin EVERY pass; answer decoding pins slot K (the trained
  forward_continuous answer-pass slot). `install_stream_embed_scale`
  exposes `_stream_embed_reset` so direct-trunk prefill gets the
  boundary-only stream_embed exactly once.
- `models/speculative.py` `SpeculativeDecoder`: prefill (training NTP
  geometry -- x_{K-1} predicts the first continuation token, no eot),
  tensor-level KV snapshot/rollback (`deepcopy` refuses the non-leaf cache
  tensors; the ring cache cannot roll back, so DynamicCache+eager), Mode A
  readout drafts, Mode B shallow conditioned-loop drafts (K_draft+1 passes
  per token, throwaway draft cache, cycle prior from one closed-loop SDE
  step), Leviathan/Chen acceptance (temperature on BOTH p and q; d_1
  validated against the free h_last logits; bonus from
  norm(max(0, p - q)) or p when all accepted), snapshot-restore commit of
  accepted+bonus.
- Parity gate: `core/tests/test_speculative.py` (4) — chunked-verify logits
  == sequential pinned AR logits to 1e-4 at random rollback points (the v3
  6.2 gate); greedy speculative output == greedy AR output EXACTLY (Modes A
  and B); sampled path smoke.
- Bugs found by the gate: the first sampled token must be COMMITTED before
  drafting (drafts otherwise land one position early); per-step q tensors
  stack on the wrong axis; chunk commits can overshoot max_new_tokens.

### Phase D — Inference bakeoff — HARNESS DONE, ARMS PENDING

- `scripts/schema_bakeoff.py`: loads any host-bound config, overrides
  `cond_mode`, times greedy decode at batch 1 (cuda-synchronized): AR
  baseline vs Mode B (Kd x M grid) vs Mode A, reporting tok/s, acceptance,
  tokens/verify, speedup.
- GPU smoke on the warm-started 250m (untrained conditioning): AR 8.4 tok/s;
  Mode A 2.2-2.9 tok/s; Mode B 0.9-1.2 tok/s; acceptance 0.0 across the
  board -- EXPECTED (rollout/conditioning untrained until the schema arms
  run; K_draft=2 drafts of a K=4 model are off-distribution). Mechanics
  exercised end to end; absolute numbers become meaningful only after the
  arm SFTs (Phase B arms, queued behind the P4 runs).
- Decision rule unchanged: promotion needs acceptance lift over the matched
  control AND measured speedup > 1 with the calibrated latency model
  (drafting cost is real at 0% acceptance, ~9x slowdown).

---

## 8. Summary of v2 blockers resolved by this reconciliation

1. Title/scope: conditioning integration (old Section 4) is the main
   deliverable; speculative decoding is downstream and now gated on tests.
2. Nonexistent APIs/modules replaced with concrete files and seams:
   `EngramZeroSlot` is on `q_emb` (and currently receives zero grad);
   `SimplicialSchemaConditioner`/`rollout_horizon`/`forward_step`/
   `init_kv_cache` don't exist.
3. NextLat head predicts loop-step whitened latents from future trace-span
   actions, not sequence positions from context — and its raw `lm_head`
   KL teacher is 99.99% uniform (measured logits std ~0.11, entropy 11.0895 vs
   ln V = 11.0904). Mode A direct LMHead on current `h_hat` would draft
   near-uniform tokens.
4. `K` is a sequential chain of latent sequence tokens appended to KV, not
   per-token depth; parallel verification works via causal teacher-forced
   answer positions after `<eot>`, and router/whitener `mu_s`/`gamma` slot
   counters must be pinned to pass the logit-parity gate.
5. Router prior dims and placement corrected: `router_in` is `n*d_model =
   1024` (not 256), `_stream_dc_offset` centering already exists, and
   `dynamic_residual` is z-scored before `gamma_dyn` — recommend injecting
   bias directly into pre-softmax permutation logits (`[..., 24]`).
6. Dead-init trap avoided: never zero-init both gate `alpha_prior` and
   projection `route_proj`; exactly one is zero.
7. Losslessness: verifier target left unconditioned in first ablation
   (removes horizon-anchor drift, position-0 zero-prior shift, and
   K_verify degradation risk); temperature applied to both `q` and `p`;
   `DynamicCache` snapshot used instead of `PrefixSlidingRingCache` (cannot
   crop) or nonexistent `.clone()`/`truncate_to()`.
8. Harness wiring: 4 independent configs warm-started with `restore_aux`,
   not 4 sequential `train.phases`; SFT via `pretrain` mode + named phase
   (no `sft`/`vpo` engine mode); guardrail metrics emitted unconditionally in
   `parts` (why `p_tokenstd` was silently dropped in the 250m run); guardrail
   thresholds calibrated to measured 250m medians; stochastic `K` claim
   corrected (config uses `fixed` K=4 — `K=12..16` is extrapolation).
