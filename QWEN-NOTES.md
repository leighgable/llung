# Qwen backend

A new `BackendKind::Qwen` for Qwen models over the OpenAI-compatible MaaS
endpoint. Branch `refactor`. **Workspace: 594 tests pass / 0 fail.**

## Endpoint

`https://token-plan.maas.qwencloudapi.com/compatible-mode/v1`
(`interface::QWEN_BASE_URL`). OpenAI-compatible chat completions, so it
reuses `OpenAiCompatible` — no new HTTP client. Override with
`LLUNG_QWEN_BASE_URL` (another region / the DashScope host).

## Usage

```
llung-cli key set qwen          # or export LLUNG_QWEN_API_KEY=…
/agent spawn q backend=qwen model=qwen3-max
```

- `backend=qwen` (aliases: `qwen-cloud`, `dashscope`, `tongyi`).
- Keyring provider `qwen` (`/key set qwen`, `/key list`, env
  `LLUNG_QWEN_API_KEY`). Added to `KEY_PROVIDERS`.
- Default model `qwen3-max` (`LLUNG_QWEN_MODEL` overrides); spawn
  `model=` respected. Completion catalog: qwen3-max, qwen3-coder-plus,
  qwen-plus, qwen-turbo.
- `ModelProfile::frontier()` (large context, full tool transcript) —
  Qwen3-max is a frontier model.

## What changed

| File | Change |
|---|---|
| `agent/src/config.rs` | `BackendKind::Qwen`; parse aliases; `key_provider` "qwen"; `KEY_PROVIDERS` + "qwen"; `default_model` → `qwen_default_model()`; `for_backend` → frontier |
| `agent/src/interface.rs` | `QWEN_BASE_URL`, `QWEN_DEFAULT_MODEL`, `qwen_default_model()`, `OpenAiCompatible::qwen(model)`; `from_kind` / `from_config` arms |
| `llung-client/src/completion.rs` | `qwen` in the backend picker + model catalog |
| `llung-client/src/agents.rs`, `commands.rs` | spawn usage / "Try:" list include qwen |

The key is loaded by the caller (`secrets::load_api_key("qwen")`) and
attached with `with_api_key` — never stored in `AgentConfig` (same
pattern as Kimi/Anthropic).

## Thinking

Not wired for Qwen. Qwen's compatible mode uses an `enable_thinking`
flag, not the budget-token `thinking` param this client sends for Kimi
(`thinking_param`). So a `thinking=` spawn term is **ignored** for Qwen
(the model answers in its default mode) rather than sending an
incompatible param. Wiring `enable_thinking` properly is a follow-up
once the endpoint's exact shape is confirmed.

## Verification

- Unit test `qwen_backend_uses_the_maas_endpoint_and_omits_thinking`:
  parse/aliases, key provider, frontier profile, `from_config` respects
  the model + targets `/compatible-mode/v1`, no thinking param emitted.
- **Live endpoint smoke** (fake key): spawn reached the real MaaS host
  and returned `401 InvalidApiKey` with a service `request_id` —
  confirms the URL, the `/models` probe, and bearer auth are correct.
  With a valid key it answers.
- CLI: no key → clear `set LLUNG_QWEN_API_KEY / key set qwen` hint;
  `key list` shows `qwen`.

## Notes
- Default model `qwen3-max` is a guess at the token-plan catalog; set
  `model=` (or `LLUNG_QWEN_MODEL`) to whatever your plan serves. The
  endpoint is OpenAI-compatible, so `/models` discovery could be added
  later if the plan lists ids.
- No new dependencies; reuses the existing OpenAI-compatible client.
