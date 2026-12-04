# History compressor: `/compact` + durable memo

Two changes to `HistoryCompressor` (`crates/agent/src/history.rs`):
1. **No default compressor model** — rules-only truncation by default;
   `/compact backend=… model=…` configures one, persisted per agent.
2. **Durable summarizer memo** — successful compressions cached in the
   DB keyed by model identity, so a restart re-pays only the new right
   spine of the summary tree, not the whole history.

Branch `refactor`. **Workspace: 593 tests pass / 0 fail.**

## 1. `/compact`, rules-only default

**Removed the implicit defaults** from `llung-client/agents.rs::spawn_agent`:
- the SmolVLM-at-hardcoded-port-9931 router-mode special case, and
- the Anthropic cheap-model (`claude-haiku-4-5`) special case.

`uses_smolvlm` deleted. (`Anthropic::compressor()` / `smolvlm()`
constructors remain as plain helpers but are no longer auto-selected.)

**New flow:**
- `CompressorConfig { backend: Option<String>, model: Option<String> }`
  (history.rs, serde). `backend: None` = rules-only.
- `build_compressor(cfg, budget, store)` constructs the configured
  backend exactly like an agent backend (API key loaded for cloud),
  or `rules_only` when unset. No implicit model.
- Spawn reads the persisted per-agent config (DB `agent_compressor`),
  default rules. `LLUNG_COMPRESSOR=rules` still forces truncation.
- `AgentCommand::SetCompressor { config }` rebuilds + swaps the
  compressor (`ctx.compressor` is an `Arc`; a running compactor keeps the
  old one until it finishes), clears the cached view, persists the
  choice. `GetCompressor` reports it.
- `/compact` (shared dispatcher → TUI/CLI/FFI all get it):
  - `/compact` — list each local agent's choice.
  - `/compact backend=X model=Y` — all local agents.
  - `/compact <agent> backend=X model=Y` — one agent.
  - `/compact [agent] rules` — back to truncation.
- `agents.toml`: `compressor_backend` / `compressor_model` per entry;
  the C5 host applies them via `SetCompressor` after spawn; `--save`
  captures the current choice.

The `AgentLoopContext::new` "upgrade rules → own model" fallback is now
inert for the default (rules_only is `pinned_rules`), so nothing
silently reintroduces a model.

## 2. Durable memo

- DB table `compressor_memo(model_key, req_hash, summary, created_at)`,
  PK `(model_key, req_hash)`.
- `ModelSummarizer` gains `store: Option<Arc<Mutex<Database>>>` +
  `model_key`, attached via `with_store`. `ask()` checks the in-proc
  memo, then the durable memo, then calls the model; successes are
  written to both. **Fallbacks are never stored** (a model that was down
  gets asked again later) — same rule as the in-proc memo.
- **Model identity is part of the key** (`{BackendKind:?}/{model}`): two
  compressors never read each other's summaries. Budget is already in
  the system prompt, hence in `req_hash`.
- The store is a *dedicated* DB connection (`Arc<Mutex<Database>>`),
  locked only for quick synchronous get/put — never across an await
  (Database is `!Sync`; the mutex makes the handle `Send+Sync` for the
  `Summarizer: Send+Sync` bound). `ctx.memo_store` shares it so
  `/compact` rebuilds with the same store.
- Eviction: `compressor_memo_put` trims oldest rows past 100k.

Why the memo (not a per-tip view cache) is the real fix: the tree uses
power-of-two `aligned_split`, so the left spine's summarizer requests
are byte-identical across rebuilds/restarts. A durable memo means a
restart hits those instead of re-calling the model — only the O(log n)
right spine is new work. Persisting a flattened view per tip would only
help an *unchanged* chat; one new message invalidates it.

## Tests (+5)
- history: `compressor_config_defaults_to_rules_and_describe`,
  `build_compressor_rules_is_not_model_backed`,
  `durable_memo_survives_a_new_summarizer` (fresh summarizer + same
  store/model = 0 model calls; different model key = isolated).
- db: `compressor_config_and_memo_round_trip` (config save/load/replace,
  memo put/get/overwrite, model-key isolation).
- orchestrator: `set_compressor_swaps_and_persists` (rules→model→rules,
  persistence, GetCompressor).
- CLI smoke: `/compact` lists rules; `/compact scout backend=llamacpp
  model=inkling-small` sets; `/compact scout rules` resets.

## Notes / caveats
- **Default behavior change (intended):** llamacpp/Anthropic agents now
  compress by truncation until you run `/compact`. Quality is opt-in.
- `/compact <agent>` with no config prints usage (ambiguous intent);
  `/compact` alone lists all. Fine for now.
- A model-backed compressor whose server is down falls back to
  rule-based truncation per request (never breaks a turn) — unchanged.
- The durable memo stores summary text plaintext in the local DB, same
  as the messages already there.
- View-by-tip persistence deliberately NOT added (the memo is the win);
  trivial to add later if "return to an unchanged chat" should skip even
  the CPU tree rebuild.
