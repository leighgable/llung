//! Model ids and budgets an agent uses when its spawn line names none.

/// Model id when a spawn line names none.
pub const ANTHROPIC_DEFAULT_MODEL: &str = "claude-sonnet-4-5";

/// History compression for Anthropic agents: the small, cheap model
/// (the agent's own model would bill Sonnet/Opus rates for summaries).
/// Override with `LLUNG_ANTHROPIC_COMPRESSOR_MODEL`.
pub const ANTHROPIC_COMPRESSOR_MODEL: &str = "claude-haiku-4-5";
/// Display fallback for the local llama-server's model id. llama-server
/// identifies models by their full GGUF path, so this friendly name is
/// only used until `discover_model()` (or a failed spawn's `probe()`
/// warning) replaces it with the live id. Override with
/// `LLUNG_LLAMA_MODEL`.
pub const LLAMA_FALLBACK_MODEL: &str = "sensenova-9b";
/// Default Qwen model id when a spawn line names none. Override with
/// `LLUNG_QWEN_MODEL`.
pub const QWEN_DEFAULT_MODEL: &str = "qwen3-max";
/// The default Qwen model id (`LLUNG_QWEN_MODEL` overrides).
pub fn qwen_default_model() -> String {
    std::env::var("LLUNG_QWEN_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| QWEN_DEFAULT_MODEL.into())
}
/// Default ceiling (BYTES) for the history view fed to the agent's
/// model (OptChat VIEW).
pub const DEFAULT_CONTEXT_BUDGET: usize = 32_000;