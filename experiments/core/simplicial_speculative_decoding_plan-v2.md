# Implementation Plan: Hierarchical Speculative Decoding with `SimplicialSchemaConditioner`

## 1. Executive Summary & Architectural Insight

**Yes—you can use `SimplicialSchemaConditioner` directly as a zero-overhead speculative drafter at inference time**, combining **self-speculative shallow-loop drafting (`K_draft = 2..4`)** with **simplicial macro-step lookahead** and **exact full-depth verification (`K_verify = 12..16`)** in a single unified model.

In standard NextLat speculative decoding, a latent predictor forecasts future hidden states so a draft head can propose candidate tokens before full model verification. Because your `SimplicialSchemaConditioner` already executes a fast, low-dimensional **Hodge drift-diffusion rollout** on the MICrONS 2-simplex mesh (256 nodes, 1,705 edges, 2,808 triangles) to predict chunk-level target states $\hat{h}_{t+1 \dots t+M}$ and condition the lower-level `cmHC` loop, it provides **two simultaneous speculative mechanisms** without maintaining a separate draft LLM:

1. **Macro-Trajectory Drafting (Simplicial Rollout + Shallow `cmHC` Loop):**
   * At step $t$, `SimplicialSchemaConditioner` rolls out $M$ steps on the lightweight simplicial mesh ($O(256^2)$ FLOPs—negligible compared to the transformer trunk) to emit $M$ predicted latent priors $u_{\text{schema}, t+1 \dots t+M}$ and direct latent state estimates $\hat{h}_{t+1 \dots t+M}$.
   * Either decode draft tokens directly via the tied unembedding head ($\hat{y}_{t+m} \sim \text{LMHead}(\hat{h}_{t+m})$) **or** run a fast, shallow `cmHC` pass ($K_{\text{draft}} = 2$ or $4$, parallelized or lightly stepped) conditioned on $u_{\text{schema}}$ to produce high-acceptance draft distributions $q(\tilde{y}_{t+m} \mid y_{<t+m})$.
2. **Parallel Full-Depth Verification (`K_verify = 12..16`):**
   * Pass the entire $M$-token draft block $[y_t, \tilde{y}_{t+1}, \dots, \tilde{y}_{t+M}]$ through the 4-layer `cmHC` trunk at full reasoning depth $K_{\text{verify}}$ in a **single parallel forward pass** (computing all $M+1$ positions simultaneously along the sequence dimension $S$).
   * Apply standard lossless **Leviathan / Chen rejection sampling** so the output distribution is **mathematically identical** to full-depth $K_{\text{verify}}$ autoregressive decoding.

---

## 2. System Architecture & Data Flow

```text
Prefix Context (y_1 ... y_t)  -->  KV Cache Populated at Full Depth K_verify
                                         │
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │ 1. SIMPLICIAL MACRO-PLANNER (Zero-Trunk)    │
                  │    z_t = simplicial_encode(h_{t, K_verify}) │
                  │    Rollout m = 1..M on 2-simplex mesh:      │
                  │      z_{t+m} = z_{t+m-1} + dt*(-g@D.T + ..) │
                  │      u_schema[m], h_hat[m] = readout(z)     │
                  └──────────────────────┬──────────────────────┘
                                         │
               ┌─────────────────────────┴─────────────────────────┐
               ▼ (Mode A: Zero-Trunk Readout)                      ▼ (Mode B: Shallow Loop K_draft=2..4)
  q_m = softmax(LMHead(h_hat[m]))                  Run K_draft=2..4 cmHC steps conditioned on u_schema[m]
               │                                                   │
               └─────────────────────────┬─────────────────────────┘
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │ 2. PARALLEL VERIFICATION (K_verify = 12..16)│
                  │    Feed [y_t, y~_{t+1} ... y~_{t+M}] in 1   │
                  │    batched sequence pass (S = M + 1)        │
                  │    Compute exact p_m = softmax(LMHead(h_K)) │
                  └──────────────────────┬──────────────────────┘
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │ 3. LOSSLESS REJECTION SAMPLING + KV ROLLBACK│
                  │    Accept prefix up to first rejection n;   │
                  │    Sample bonus token from norm(max(0,p-q)) │
                  │    Truncate KV cache to t + n + 1           │
                  └─────────────────────────────────────────────┘
```

---

## 3. Prerequisites & SFT/VPO Training Alignment

Before deploying speculative decoding at inference time, ensure these three alignment details are active during your **SFT / VPO phase** (remember: `NextLat` / `SimplicialSchemaConditioner` stays off during base pretraining):

1. **Multi-Step Horizon Training (`H = M` steps, e.g., `M = 4` or `8`):**
   * Train `SimplicialSchemaConditioner` not only for single-step $r \to r+1$ loop transitions, but also for **autoregressive chunk rollouts** $m = 1 \dots M$ across sequence positions $t+1 \dots t+M$.
   * Supervise $\hat{h}_{t+m}$ against $\text{sg}(h_{t+m, K_{\text{verify}}})$ **and** add a lightweight **KL distillation loss** $\text{KL}\big(p_{K_{\text{verify}}}(\cdot \mid y_{<t+m}) \,\Vert\, q_{\text{draft}}(\cdot \mid y_{<t+m}, u_{\text{schema}, m})\big)$ so draft probabilities $q$ tightly match full-depth target probabilities $p$ (maximizing acceptance rate $\alpha$).
2. **Zero-Shock Top-Down Conditioning (`alpha_prior` / FiLM):**
   * Activate your chosen top-down schema injection mechanism (evaluated in Section 4) initialized strictly at zero so SFT step `0` matches the pretrained trunk bit-for-bit, allowing Mode B ($K_{\text{draft}} = 2..4$) to steer permutation routing (`H_res`) immediately without waiting 12+ iterations to converge.
3. **Frozen Inference Buffers (`model.eval()`):**
   * Lock `FeedbackWhitener` ZCA matrices, `sc_*` per-step stream EMA means, and E-prop drift matrix `D` during speculative inference so draft and verification passes share **bit-identical** normalization statistics.

---

## 4. Experimental Evaluation: Router Prior Conditioning vs. Entry FiLM Modulation

Before locking the SFT/VPO conditioning architecture, run a controlled 4-arm ablation comparing how `u_schema` steers the lower-level `cmHC` loop. Both mechanisms are initialized at **exact zero** so they produce zero shock when activated at the start of SFT.

### 4.1 Candidate Conditioning Mechanisms

1. **Option 1 — Router Prior Conditioning (`router_prior`):**
   * Injects $u_{\text{schema}}$ directly into the centered router branch (`router_in`) across loop steps $k = 0 \dots K-1$, biasing permutation selection ($H_{\text{res}, k}$) while leaving residual stream magnitudes untouched:
     $$\tilde{X}^{\text{router}}_{t+m, k} = \text{RMSNorm}\big(X_{t+m, k} - \mu_{X, k}\big) + \alpha_{\text{prior}} \, W_{\text{route\_prior}}(u_{\text{schema}, m})$$
     where $\alpha_{\text{prior}} \in \mathbb{R}$ is a learnable scalar initialized to `0.0`.
   * *Hypothesis:* Preserves `FeedbackWhitener` RMS (`0.035`) and `content_frac` (`~0.46`) cleanly because it modulates **routing topology** rather than injecting additive/multiplicative energy into the residual stream.

2. **Option 2 — Entry FiLM Modulation (`entry_film`):**
   * Modulates $h_0$ once at loop entry (`k == 0`, right after `EngramZeroSlot` and **before** `to_latent` / `FeedbackWhitener`) via zero-initialized scale and shift projections:
     $$h'_{0, t+m} = h_{0, t+m} \odot \big(1 + \gamma_{\text{schema}}(u_{\text{schema}, m})\big) + \beta_{\text{schema}}(u_{\text{schema}, m})$$
     where the final linear layers of $\gamma_{\text{schema}}$ and $\beta_{\text{schema}}$ are zero-initialized.
   * *Hypothesis:* Directly injects semantic subgoal content into the feature space at `k == 0` (benefiting Mode A zero-trunk drafting and shallow `K_draft = 2` passes), though strong $\beta_{\text{schema}}$ shifts could interact with `FeedbackWhitener` covariance if unregularized.

3. **Option 3 — Hybrid (`hybrid_film_router`):**
   * Combines Entry FiLM at `k == 0` with Router Prior Conditioning across `k = 0..K-1`, allowing separate learned gates ($\gamma_{\text{schema}}, \beta_{\text{schema}}$ vs. $\alpha_{\text{prior}}$) to allocate capacity between content priming and routing bias.

### 4.2 Controlled Ablation Matrix (4 Arms)

Run all 4 arms from the **exact same pretrained checkpoint** on a fixed SFT reasoning split (e.g., 500–1,000 steps of CodeParrot / GSM8K reasoning traces, `M = 6`, `K_draft = 2`, `K_verify = 16`):

| Arm | Conditioning Active | Init State | Purpose |
| :--- | :--- | :--- | :--- |
| **Arm 0 (`unconditioned`)** | None ($\alpha_{\text{prior}} = 0$, FiLM off) | Baseline | Measures baseline SFT loss and self-speculative acceptance rate with no schema prior. |
| **Arm 1 (`router_prior`)** | Router Prior only | $\alpha_{\text{prior}} = 0.0$ | Isolates pure permutation-routing steering across $k = 0 \dots K-1$. |
| **Arm 2 (`entry_film`)** | Entry FiLM at `k == 0` only | $\gamma, \beta = \mathbf{0}$ | Isolates feature-level subgoal priming before `FeedbackWhitener`. |
| **Arm 3 (`hybrid`)** | Both Entry FiLM + Router Prior | Both zero-init | Tests whether content priming + routing steering are complementary or redundant. |

### 4.3 Evaluation Metrics & Decision Criteria

Evaluate every arm at checkpoints `step = {100, 300, 600, 1000}` on held-out validation sequences across three dimensions:

1. **Speculative Drafting Quality (Primary Inference Metric):**
   * **Draft Acceptance Rate ($\alpha_{\text{accept}}$) at `K_draft = 2` and `K_draft = 4`:** Fraction of $M=6$ draft tokens accepted by the `K_verify = 16` verifier (target: **$\ge +8\%$ absolute lift** over `Arm 0`).
   * **Draft-to-Verify KL Divergence ($\text{KL}(p_{K_{\text{verify}}} \Vert q_{K_{\text{draft}}})$):** Measures how tightly the shallow draft distribution tracks full-depth predictions across chunk positions $m = 1 \dots 6$.
   * **Mean Tokens per Verify Step ($\tau_{\text{eff}}$) & Wall-Clock Speedup:** End-to-end throughput gain at `batch_size = 1`.
2. **Task & Reasoning Accuracy:**
   * **Held-Out SFT Cross-Entropy & Pass@1 / Exact-Match Accuracy** at `K_verify = 16` (ensures top-down conditioning improves—or at minimum never degrades—full-depth reasoning quality).
   * **Shallow-Loop Accuracy (`K = 4` standalone):** Tests whether schema conditioning lets the model solve reasoning steps in fewer iterations.
3. **`cmHC` Internal Health & Non-Collapse Guardrails:**
   * **`p_tokenstd` (`>= 0.030`) & `H_latent` (`0.45–0.75`):** Verifies that `router_prior` does not collapse permutation diversity into a static macro-bias (`p_tokenstd` must remain token-responsive).
   * **`content_frac` (`>= 0.35`) & `erank` (`>= 0.60`):** Verifies that `entry_film` ($\beta_{\text{schema}}$) does not re-introduce a shared chunk-level DC carrier wave.
   * **Prior Signal-to-Norm Ratio (`||alpha_prior * W(u)|| / ||RMSNorm(X - mu)||`):** Should stabilize in **`0.10–0.40`** (if `< 0.02`, the prior is ignored; if `> 1.0`, it risks overriding token-level routing).

### 4.4 Drop-In Dual-Conditioning Wrapper (`SchemaConditioningModule`)

```python
class SchemaConditioningModule(nn.Module):
    """
    Supports toggling `mode in {'none', 'router_prior', 'entry_film', 'hybrid'}`
    with guaranteed zero-shock initialization at SFT step 0.
    """
    def __init__(self, d_model: int, router_dim: int, mode: str = "router_prior"):
        super().__init__()
        assert mode in {"none", "router_prior", "entry_film", "hybrid"}
        self.mode = mode

        if mode in {"router_prior", "hybrid"}:
            self.route_proj = nn.Linear(d_model, router_dim, bias=False)
            self.alpha_prior = nn.Parameter(torch.zeros(1))  # Zero-init scalar gate

        if mode in {"entry_film", "hybrid"}:
            self.film_gamma = nn.Linear(d_model, d_model, bias=False)
            self.film_beta = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_beta.weight)

    def apply_entry_film(self, h_0: torch.Tensor, u_schema: torch.Tensor | None) -> torch.Tensor:
        if u_schema is None or self.mode not in {"entry_film", "hybrid"}:
            return h_0
        gamma = self.film_gamma(u_schema)
        beta = self.film_beta(u_schema)
        return h_0 * (1.0 + gamma) + beta

    def apply_router_prior(self, router_normed: torch.Tensor, u_schema: torch.Tensor | None) -> torch.Tensor:
        if u_schema is None or self.mode not in {"router_prior", "hybrid"}:
            return router_normed
        return router_normed + self.alpha_prior * self.route_proj(u_schema)
```

---

## 5. Reference PyTorch Implementation (`speculative_simplicial.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplicialSpeculativeDecoder:
    """
    Lossless speculative decoder for looping MUX-cmHC + SimplicialSchemaConditioner.
    Supports:
      - Mode A (`draft_loops=0`): Direct simplicial readout drafting (fastest, ~0 trunk FLOPs)
      - Mode B (`draft_loops=2..4`): Schema-conditioned shallow cmHC loop drafting (highest acceptance)
    """

    def __init__(
        self,
        model: nn.Module,
        schema_conditioner: nn.Module,
        draft_horizon: int = 6,
        draft_loops: int = 2,
        verify_loops: int = 16,
    ):
        self.model = model
        self.schema = schema_conditioner
        self.M = draft_horizon
        self.K_draft = draft_loops
        self.K_verify = verify_loops

    @torch.inference_mode()
    def _draft_chunk(
        self,
        last_token_id: torch.Tensor,      # [B, 1]
        h_last_verified: torch.Tensor,    # [B, 1, D] converged state at K_verify
        kv_cache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates M draft tokens and their draft probability distributions q_1..q_M.
        Returns:
            draft_ids: [B, M]
            draft_probs: [B, M, V]
            u_schemas: [B, M, D] (reused during full verification pass)
        """
        B = last_token_id.size(0)

        # 1. Roll out SimplicialSchemaConditioner for M future steps
        # Returns predicted priors u_schemas: [B, M, D] and latent estimates h_hats: [B, M, D]
        u_schemas, h_hats = self.schema.rollout_horizon(h_last_verified.squeeze(1), horizon=self.M)

        draft_ids = []
        draft_probs = []

        if self.K_draft == 0:
            # Mode A: Ultra-fast zero-trunk drafting directly from simplicial readout + tied LM head
            logits_all = F.linear(h_hats, self.model.tok_emb.weight)  # [B, M, V]
            draft_probs_t = F.softmax(logits_all, dim=-1)
            draft_ids_t = torch.multinomial(draft_probs_t.view(-1, draft_probs_t.size(-1)), 1).view(B, self.M)
            return draft_ids_t, draft_probs_t, u_schemas

        # Mode B: Shallow schema-conditioned cmHC loop (K_draft = 2..4)
        # Clone/snapshot KV cache state for temporary draft steps
        draft_kv = kv_cache.clone()
        curr_tok = last_token_id

        for m in range(self.M):
            u_m = u_schemas[:, m : m + 1, :]  # [B, 1, D]
            logits_m, _ = self.model.forward_step(
                input_ids=curr_tok,
                num_loops=self.K_draft,
                schema_prior=u_m,
                kv_cache=draft_kv,
                use_engram=True,
            )  # [B, 1, V]
            probs_m = F.softmax(logits_m[:, -1, :], dim=-1)  # [B, V]
            next_tok = torch.multinomial(probs_m, num_samples=1)  # [B, 1]

            draft_ids.append(next_tok)
            draft_probs.append(probs_m)
            curr_tok = next_tok

        return torch.cat(draft_ids, dim=1), torch.stack(draft_probs, dim=1), u_schemas

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,  # [1, S_prompt] (batch=1 for clean variable-length acceptance)
        max_new_tokens: int = 256,
        eos_token_id: int = 2,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, dict]:
        assert prompt_ids.size(0) == 1, "Reference loop assumes B=1 for ragged acceptance lengths."
        self.model.eval()
        self.schema.eval()

        kv_cache = self.model.init_kv_cache(batch_size=1, max_seq_len=prompt_ids.size(1) + max_new_tokens + self.M + 2)

        # 1. Prefill prompt at full depth K_verify
        logits, h_K = self.model.forward_step(
            input_ids=prompt_ids,
            num_loops=self.K_verify,
            schema_prior=None,
            kv_cache=kv_cache,
            use_engram=True,
        )
        first_probs = F.softmax(logits[:, -1, :] / max(temperature, 1e-5), dim=-1)
        next_tok = torch.multinomial(first_probs, num_samples=1)  # [1, 1]
        generated = [prompt_ids, next_tok]
        h_last = h_K[:, -1:, :]  # [1, 1, D]

        total_drafted = 0
        total_accepted = 0
        verify_calls = 0

        while sum(t.size(1) for t in generated) - prompt_ids.size(1) < max_new_tokens:
            # 2. Draft M candidate tokens using SimplicialSchemaConditioner
            draft_ids, q_probs, u_schemas = self._draft_chunk(next_tok, h_last, kv_cache)
            total_drafted += self.M

            # 3. Verify all M+1 tokens [next_tok, draft_0 ... draft_{M-1}] in ONE parallel pass at K_verify
            verify_input = torch.cat([next_tok, draft_ids], dim=1)  # [1, M+1]
            # Pad schema prior with zeros at position 0 (next_tok) and u_schemas at 1..M
            verify_priors = torch.cat([torch.zeros_like(u_schemas[:, :1, :]), u_schemas], dim=1)

            verify_logits, verify_h_K = self.model.forward_step(
                input_ids=verify_input,
                num_loops=self.K_verify,
                schema_prior=verify_priors,
                kv_cache=kv_cache,
                use_engram=True,
            )  # [1, M+1, V], [1, M+1, D]
            verify_calls += 1

            p_probs = F.softmax(verify_logits / max(temperature, 1e-5), dim=-1)  # [1, M+1, V]

            # 4. Lossless Rejection Sampling across positions m = 0 .. M-1
            n_accepted = 0
            bonus_tok = None
            for m in range(self.M):
                tok_m = draft_ids[0, m].item()
                p_m = p_probs[0, m, tok_m]
                q_m = q_probs[0, m, tok_m].clamp_min(1e-8)

                accept_prob = torch.minimum(torch.ones_like(p_m), p_m / q_m)
                if torch.rand((), device=prompt_ids.device) < accept_prob:
                    n_accepted += 1
                    total_accepted += 1
                else:
                    # Reject at step m: sample corrected token from norm(max(0, p_m - q_m))
                    residual_dist = torch.clamp(p_probs[0, m] - q_probs[0, m], min=0.0)
                    residual_dist = residual_dist / residual_dist.sum().clamp_min(1e-8)
                    bonus_tok = torch.multinomial(residual_dist, num_samples=1).unsqueeze(0)
                    break

            # If all M draft tokens were accepted, sample bonus token from position M
            if bonus_tok is None:
                bonus_tok = torch.multinomial(p_probs[0, self.M], num_samples=1).unsqueeze(0)

            # 5. Commit accepted tokens + bonus token & truncate KV cache to exact accepted length
            accepted_slice = draft_ids[:, :n_accepted]
            step_tokens = torch.cat([accepted_slice, bonus_tok], dim=1)  # [1, n_accepted + 1]
            generated.append(step_tokens)

            # Roll back KV cache entries beyond (prev_len + n_accepted + 1)
            kv_cache.truncate_to(kv_cache.seq_len - (self.M - n_accepted))
            h_last = verify_h_K[:, n_accepted : n_accepted + 1, :]
            next_tok = bonus_tok

            if (step_tokens == eos_token_id).any():
                break

        out_ids = torch.cat(generated, dim=1)
        stats = {
            "acceptance_rate": total_accepted / max(total_drafted, 1),
            "mean_tokens_per_verify": (total_accepted + verify_calls) / max(verify_calls, 1),
            "verify_calls": verify_calls,
        }
        return out_ids, stats
```

---

## 6. Phased Implementation & Benchmarking Roadmap

### Phase 1: KV Cache & `schema_prior` Plumbing (`1–2 Days`)
* **KV-Cache Support in `cmHC` Loop:** Ensure your 4-layer `cmHC` trunk caches `(K, V)` states **per loop iteration `k = 0 .. K_verify - 1`** (`kv_cache[layer][k]`).
  * *Critical invariant:* Because `K_draft = 2..4` uses the exact same weights and `sc_*` EMA buffers for iterations `k = 0 .. K_draft - 1`, those first `K_draft` KV entries can even be **reused directly** by the verification pass so `K_verify` only computes iterations `k = K_draft .. K_verify - 1` for accepted prefixes.
* **Causal Engram Compatibility:** Ensure `ContextGatedEngram` (when active) hashes only backward tokens $x_{t-n+1:t}$ and uses strictly left-padded `Conv1D` so drafting $M$ tokens in sequence matches parallel verification bit-for-bit.

### Phase 2: Conditioning Ablation & Horizon Distillation (`1–2 Days`)
* Run the **4-arm conditioning ablation (`unconditioned`, `router_prior`, `entry_film`, `hybrid`)** from Section 4 on your SFT split (`M = 6`, `K_draft = 2`, `K_verify = 16`).
* Select the winning conditioning mode based on **Draft Acceptance Rate ($\alpha_{\text{accept}}$)**, **SFT Pass@1**, and **`cmHC` health (`p_tokenstd >= 0.030`, `content_frac >= 0.35`, `erank >= 0.60`)**.

### Phase 3: Mode A vs. Mode B Inference Bakeoff (`1 Day`)
Benchmark the winning conditioning mode on held-out CodeParrot / reasoning prompts comparing:
1. **Baseline:** Standard autoregressive decoding at `K_verify = 16` (`1` token per forward pass).
2. **Mode A (`K_draft = 0`):** Direct simplicial readout drafting (`M = 4, 6, 8`).
3. **Mode B (`K_draft = 2` and `K_draft = 4`):** Schema-conditioned shallow `cmHC` drafting (`M = 4, 6, 8`).

**Target Speedup Formula:**
$$\text{Wall-Clock Speedup} \approx \frac{\mathbb{E}[\text{accepted tokens}] + 1}{1 + M \cdot \frac{K_{\text{draft}}}{K_{\text{verify}}} + c_{\text{verify}}(M)}$$
For `K_verify = 16`, `K_draft = 2`, `M = 6`, and a `65%` acceptance rate (`~4.9` tokens per verify step), Mode B delivers a **~2.5×–3.2× lossless wall-clock speedup** on memory-bandwidth-bound batch-1 generation.

---

## 7. Key Edge Cases & Guardrails

* **Self-Speculative KV Sharing Optimization:** When running Mode B (`K_draft = 2`), iterations `k = 0, 1` for the accepted tokens have **already been computed** during drafting (provided `verify_priors` matches `u_schemas`). Caching `X_{k=K_draft}` lets the verification pass start at loop step `k = K_draft` rather than `k = 0`, cutting verification FLOPs by an additional `K_draft / K_verify` (`12.5%–25%`).
* **Dynamic Horizon Adaptation (`M`):** Monitor rolling `acceptance_rate` during generation—if `acceptance_rate > 0.75` (e.g., structured code boilerplate or Engram-assisted syntax), dynamically increase `M` from `4 -> 8`; if `acceptance_rate < 0.35` (high-entropy branching), drop `M` to `2` to avoid wasted draft FLOPs.
* **Stochastic Loop Alignment:** Because your base model was pretrained with stochastic $K \in \{4, 6, 8, 12, 16\}$, `K_draft = 4` is already natively in-distribution for the unembedding head from day one.
