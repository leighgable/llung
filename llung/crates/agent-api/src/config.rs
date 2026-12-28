/// Which model server an agent talks to. The local backends speak to
/// localhost servers; `Kimi`/`KimiCoding` (Moonshot AI, OpenAI-compatible)
/// and `Anthropic` (native Messages API) are cloud backends with an API
/// key from `llung_core::secrets`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    /// llama.cpp's llama-server (OpenAI-compatible, any model GGUF the
    /// operator serves — vision-capable via --mmproj) on port 9931.
    /// Model id is auto-discovered from `/v1/models` at spawn.
    LlamaCpp,
    /// Lemonade server (OpenAI-compatible) on port 13305.
    Lemonade,
    // Ollama API human-coded attempt!
    Ollama,
    /// "Kimi for Coding" subscription endpoint (api.kimi.com/coding/v1).
    /// Same keyring provider as `Kimi` ("kimi"), different host and
    /// model namespace (e.g. `kimi-for-coding`).
    KimiCoding,
    /// Anthropic's Claude models over the native Messages API
    /// (api.anthropic.com/v1/messages) — `interface::Anthropic`, not
    /// `OpenAiCompatible`. Keyring provider "anthropic".
    Anthropic,
    /// Qwen models over the OpenAI-compatible MaaS endpoint
    /// (token-plan.maas.qwencloudapi.com/compatible-mode/v1). Keyring
    /// provider "qwen"; base URL overridable with `LLUNG_QWEN_BASE_URL`.
    Qwen,
    /// Deepseek models over the OpenAI-compatible endpoint
    /// (api.deepseek.com). Keyring provider "deepseek"; base URL
    /// overridable with `LLUNG_DEEPSEEK_BASE_URL`.
    Deepseek,
    /// NVIDIA NIM models over the OpenAI-compatible integrate.api.nvidia.com
    /// endpoint. Keyring provider "nvidia"; base URL overridable with
    /// `LLUNG_NVIDIA_BASE_URL`.
    Nvidia,
}

impl BackendKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace(['.', '_', '-'], "").as_str() {
            "llamacpp" | "llama" => Some(Self::LlamaCpp),
            "lemonade" => Some(Self::Lemonade),
            "ollama" => Some(Self::Ollama),
            "kimicoding" | "kimiforcoding" | "kfc" => Some(Self::KimiCoding),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "qwen" | "qwencloud" | "dashscope" | "tongyi" => Some(Self::Qwen),
            "deepseek" | "ds" => Some(Self::Deepseek),
            "nvidia" | "nim" => Some(Self::Nvidia),
            _ => None,
        }
    }

    /// Cloud backends need an API key before they can answer.
    pub fn needs_api_key(&self) -> bool {
        self.key_provider().is_some()
    }

    /// The provider name used for key storage/lookup (`llung_core::secrets`).
    pub fn key_provider(&self) -> Option<&'static str> {
        match self {
            BackendKind::KimiCoding => Some("kimi"),
            BackendKind::Ollama => Some("ollama"),
            BackendKind::Anthropic => Some("anthropic"),
            BackendKind::Qwen => Some("qwen"),
            BackendKind::Deepseek => Some("deepseek"),
            BackendKind::Nvidia => Some("nvidia"),
            BackendKind::LlamaCpp | BackendKind::Lemonade => None,
        }
    }

    /// Every keyring provider (`/key list`): model backends, plus
    /// `github` (optional token for web_fetch: rate limits, private repos).
    pub const KEY_PROVIDERS: &'static [&'static str] =
        &["kimi", "anthropic", "qwen", "deepseek", "nvidia", "github", "ollama"];

    /// Model id when a spawn line names none.
    pub fn default_model(&self) -> String {
        match self {
            BackendKind::Ollama => "gemma4:31b".into(),
            BackendKind::KimiCoding => "kimi-for-coding".into(),
            BackendKind::Anthropic => crate::models::ANTHROPIC_DEFAULT_MODEL.into(),
            BackendKind::Qwen => crate::models::qwen_default_model(),
            BackendKind::Deepseek => crate::models::deepseek_default_model(),
            BackendKind::Nvidia => crate::models::nvidia_default_model(),
            BackendKind::LlamaCpp | BackendKind::Lemonade => AgentConfig::default().model,
        }
    }
}

/// Reasoning effort for thinking models (Kimi K2 Thinking and friends).
/// Maps to a token budget in the request — see
/// `thinking_param` in the agent crate's `interface` module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingLevel {
    Low,
    Medium,
    High,
}

impl ThinkingLevel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low" | "l" => Some(Self::Low),
            "medium" | "med" | "m" => Some(Self::Medium),
            "high" | "h" => Some(Self::High),
            _ => None,
        }
    }

    /// Tokens the model may spend reasoning before answering.
    pub fn budget_tokens(&self) -> u64 {
        match self {
            ThinkingLevel::Low => 2_048,
            ThinkingLevel::Medium => 8_192,
            ThinkingLevel::High => 32_768,
        }
    }
}

impl Default for BackendKind {
    fn default() -> Self {
        Self::LlamaCpp
    }
}

/// How the harness drives a class of model: context size, tool-loop
/// limits, prompt shape. Derived from the backend, not configured per
/// spawn — small local models and frontier cloud models need opposite
/// trade-offs (a small model drowns in a long transcript; a frontier
/// model loses the plot without one).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelProfile {
    /// Byte budget of the history view (`HistoryCompressor::context_budget`).
    pub context_budget: usize,
    /// Tool executions per turn before the turn is handed back.
    pub max_tool_steps: u32,
    /// Cap (chars) on ONE tool result fed back into the prompt.
    pub tool_feedback_chars: usize,
    /// Feed the turn's whole tool transcript back (assistant call /
    /// user result pairs). Off: only the latest result plus one-line
    /// summaries of earlier steps (what small models handle best).
    pub full_transcript: bool,
    /// Cap (chars) on the whole in-turn transcript; older results are
    /// elided first. Only with `full_transcript`.
    pub transcript_chars: usize,
    /// Attach images the agent published this turn (`show_image`) to
    /// the tool result, so a vision model sees its own plots. Only with
    /// `full_transcript`.
    pub see_own_images: bool,
}

impl ModelProfile {
    /// Small local models (LFM and friends) — and the default.
    pub fn small_model() -> Self {
        Self {
            context_budget: crate::models::DEFAULT_CONTEXT_BUDGET,
            max_tool_steps: 8,
            tool_feedback_chars: 4_000,
            full_transcript: false,
            transcript_chars: 0,
            see_own_images: false,
        }
    }

    /// Frontier models with large context windows (Claude, 200k tokens).
    /// ~400 KB of history (~100k tokens) stays verbatim — no summarizer
    /// calls until a topic outgrows it. One tool result is fed back at
    /// 12k chars: a full frontier model can follow a truncated result
    /// and `read` for more, and 16k × 24 steps of full-file dumps is
    /// what pushed a research topic to 269% of its context budget
    /// (2026-12-28 deepseek runaway).
    pub fn frontier() -> Self {
        Self {
            context_budget: 400_000,
            max_tool_steps: 24,
            tool_feedback_chars: 12_000,
            full_transcript: true,
            transcript_chars: 120_000,
            see_own_images: true,
        }
    }

    /// The profile for a backend, with `LLUNG_CONTEXT_BUDGET` (bytes)
    /// and `LLUNG_MAX_TOOL_STEPS` overrides applied — e.g. a smaller
    /// budget to cap what a long topic costs per turn on a paid model.
    pub fn for_backend(kind: BackendKind) -> Self {
        let mut profile = match kind {
            // kimi-for-coding: 256k context, multimodal. The small-model
            // shape (latest result + one-line step summaries, 4k results,
            // 32 KB history, 8 steps) made it re-run tools it couldn't
            // see the output of and stop mid-task (cad session, Nov 30).
            BackendKind::Anthropic
            | BackendKind::KimiCoding
            | BackendKind::Qwen
            | BackendKind::Deepseek
            | BackendKind::Nvidia => Self::frontier(),
            // The platform Kimi models keep the small-model shape they
            // were tuned with.
            BackendKind::LlamaCpp | BackendKind::Lemonade | BackendKind::Ollama => {
                Self::small_model()
            }
        };
        use llung_settings::keys;
        if let Some(bytes) = keys::CONTEXT_BUDGET.number().filter(|b| *b > 0) {
            profile.context_budget = bytes as usize;
        }
        if let Some(steps) = keys::MAX_TOOL_STEPS.number().filter(|s| *s > 0) {
            profile.max_tool_steps = steps.min(u32::MAX as u64) as u32;
        }
        profile
    }
}

#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub model: String,
    pub name: String,
    pub model_url: Option<String>,
    pub backend: BackendKind,
    pub max_history: usize,
    /// Reasoning effort for thinking-model backends; None sends no
    /// thinking parameter (plain model behavior).
    pub thinking: Option<ThinkingLevel>,
    /// Being ids allowed to drive this agent (plan C1). An @mention from
    /// anybody else is stored as chat but never triggers or steers a
    /// turn. Verified senders only: the gossipsub signing author mapped
    /// to a being through the local `machines` table (device
    /// certificates, C2, extend this to the owner's remote devices) —
    /// never a message's self-reported `sender_id`/`sender_name`.
    ///
    /// EMPTY MEANS NOBODY: the list is seeded with the account's human
    /// being at spawn (`llung-client`), and `/agent deny` can empty it
    /// again. Failing closed is the point — an agent with sandboxed bash
    /// and a GPU must not answer whoever learns the topic name.
    pub authorized: Vec<String>,
    /// Plan C7: when a run's notify-watch fires, ALSO take a model turn
    /// ("run finished; summarize metrics.csv…"). Costs tokens, hence
    /// opt-in; the no-token notify post happens regardless.
    pub wake_on_run_end: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model: crate::models::LLAMA_FALLBACK_MODEL.into(),
            name: "llung-agent".into(),
            // No explicit override: `backend` picks the endpoint
            // (llama.cpp llama-server :9931 by default).
            model_url: None,
            backend: BackendKind::LlamaCpp,
            max_history: 20,
            thinking: None,
            // Fail closed until the spawner seeds the owner (see the
            // field doc): a default of "everyone" is exactly the hole
            // plan C1 closes.
            authorized: Vec::new(),
            wake_on_run_end: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_parsing_includes_ollama() {
        assert_eq!(BackendKind::parse("ollama"), Some(BackendKind::Ollama));
        assert_eq!(BackendKind::parse("llama.cpp"), Some(BackendKind::LlamaCpp));
        assert_eq!(BackendKind::parse("lemonade"), Some(BackendKind::Lemonade));
        assert_eq!(
            BackendKind::parse("kimi-coding"),
            Some(BackendKind::KimiCoding)
        );
        assert_eq!(
            BackendKind::parse("KimiForCoding"),
            Some(BackendKind::KimiCoding)
        );
        assert_eq!(
            BackendKind::parse("anthropic"),
            Some(BackendKind::Anthropic)
        );
        assert_eq!(BackendKind::parse("Claude"), Some(BackendKind::Anthropic));
        assert_eq!(BackendKind::parse("deepseek"), Some(BackendKind::Deepseek));
        assert_eq!(BackendKind::parse("ds"), Some(BackendKind::Deepseek));
        assert_eq!(BackendKind::parse("nvidia"), Some(BackendKind::Nvidia));
        assert_eq!(BackendKind::parse("nim"), Some(BackendKind::Nvidia));
        assert_eq!(BackendKind::parse("openai"), None);
    }

    #[test]
    fn ollama_needs_a_stored_key() {
        assert!(BackendKind::Ollama.needs_api_key());
        assert_eq!(BackendKind::Ollama.key_provider(), Some("ollama"));
    }
    #[test]
    fn kimi_needs_a_stored_key() {
        // Coding plan shares the same keyring entry as the platform key.
        assert!(BackendKind::KimiCoding.needs_api_key());
        assert_eq!(BackendKind::KimiCoding.key_provider(), Some("kimi"));
        assert!(BackendKind::Ollama.needs_api_key());
        assert_eq!(BackendKind::Ollama.key_provider(), Some("ollama"));
        assert!(BackendKind::Anthropic.needs_api_key());
        assert_eq!(BackendKind::Anthropic.key_provider(), Some("anthropic"));
        assert!(BackendKind::Deepseek.needs_api_key());
        assert_eq!(BackendKind::Deepseek.key_provider(), Some("deepseek"));
        assert!(BackendKind::Nvidia.needs_api_key());
        assert_eq!(BackendKind::Nvidia.key_provider(), Some("nvidia"));
        for kind in [
            BackendKind::Ollama,
            BackendKind::Anthropic,
            BackendKind::Deepseek,
            BackendKind::Nvidia,
        ] {
            let provider = kind.key_provider().unwrap();
            assert!(
                BackendKind::KEY_PROVIDERS.contains(&provider),
                "{provider} unlisted"
            );
        }
        assert!(!BackendKind::LlamaCpp.needs_api_key());
        assert_eq!(BackendKind::LlamaCpp.key_provider(), None);
    }

    #[test]
    fn profiles_follow_the_backend() {
        if std::env::var("LLUNG_CONTEXT_BUDGET").is_ok()
            || std::env::var("LLUNG_MAX_TOOL_STEPS").is_ok()
        {
            return; // overrides set in this environment
        }
        assert_eq!(
            ModelProfile::for_backend(BackendKind::Anthropic),
            ModelProfile::frontier()
        );
        assert_eq!(
            ModelProfile::for_backend(BackendKind::KimiCoding),
            ModelProfile::frontier()
        );
        assert!(
            ModelProfile::for_backend(BackendKind::KimiCoding).see_own_images,
            "kimi-for-coding is multimodal: it sees its own plots/renders"
        );
        assert_eq!(
            ModelProfile::for_backend(BackendKind::Ollama),
            ModelProfile::small_model()
        );
        assert_eq!(
            ModelProfile::for_backend(BackendKind::LlamaCpp),
            ModelProfile::small_model()
        );
        let f = ModelProfile::frontier();
        assert!(f.context_budget > ModelProfile::small_model().context_budget);
        assert!(
            f.transcript_chars >= f.tool_feedback_chars,
            "one result must fit the transcript"
        );
    }

    #[test]
    fn thinking_levels_parse_and_have_ordered_budgets() {
        assert_eq!(ThinkingLevel::parse("low"), Some(ThinkingLevel::Low));
        assert_eq!(ThinkingLevel::parse("MED"), Some(ThinkingLevel::Medium));
        assert_eq!(ThinkingLevel::parse("high"), Some(ThinkingLevel::High));
        assert_eq!(ThinkingLevel::parse("extreme"), None);
        assert!(
            ThinkingLevel::Low.budget_tokens() < ThinkingLevel::Medium.budget_tokens()
                && ThinkingLevel::Medium.budget_tokens() < ThinkingLevel::High.budget_tokens()
        );
    }
}
