//! Small pure helpers moved verbatim from `tui/src/app.rs`.

/// Target number of mesh-dialed peers (outbound p2p connections). With
/// deterministic single-direction dialing, a group of N members forms
/// ~N/2 outbound + N/2 inbound links per node; gossipsub's own mesh
/// targets ~6 peers, so this sits comfortably above it.
pub const MESH_TARGET: usize = 8;

/// Should we dial this presence-advertising peer to grow the p2p mesh?
/// Pure decision — unit tested.
///
/// - Deterministic direction (`own_machine < their_machine`): exactly
///   one side dials, halving full-mesh connections.
/// - Cap: bounds outbound connections as the group scales.
/// - Dedup: never re-dial a machine (presence repeats every 15s).
pub fn should_dial_for_mesh(
    own_machine: &str,
    their_machine: &str,
    mesh_dialed_count: usize,
    already_dialed: bool,
    target: usize,
) -> bool {
    !already_dialed && own_machine < their_machine && mesh_dialed_count < target
}

/// Human description of an effect tier for permission prompts.
pub fn tier_label(tier: agent::effects::Tier) -> &'static str {
    use agent::effects::Tier;
    match tier {
        Tier::Wasm => "",
        Tier::FsRead => " (filesystem read)",
        Tier::Edit => " (file edit)",
        Tier::ProcBash => " (sandboxed shell)",
        Tier::Repl => " (interpreter)",
        Tier::Gpu => " (GPU)",
        Tier::Host => " (host publish)",
        Tier::Net => " (network)",
    }
}

/// Bytes of the budgeted summary-tree view an agent would read for
/// `messages` — a dry-run with the rule-based summarizer (no model
/// calls, so the status row stays instant). Returns None when the
/// compressor cannot run (shouldn't happen; the caller falls back).
pub fn compressed_view_bytes(
    messages: &[llung_core::network::message::ChatMessage],
    budget: usize,
) -> Option<usize> {
    use agent::history::{HeadlineSummarizer, HistoryCompressor};
    let compressor = HistoryCompressor::new(Box::new(HeadlineSummarizer::new()), budget);
    let tree = futures::executor::block_on(compressor.compress(messages));
    let view = compressor.flatten_budgeted(&tree, budget);
    Some(view.len())
}

/// 950 → "950", 3456 → "3.5k", 1_234_567 → "1.2M".
pub fn human_len(n: usize) -> String {
    if n < 1_000 {
        n.to_string()
    } else if n < 1_000_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_dialing_is_directional_capped_and_deduped() {
        // Direction: exactly one side dials.
        assert!(should_dial_for_mesh("aaa", "bbb", 0, false, 8));
        assert!(!should_dial_for_mesh("bbb", "aaa", 0, false, 8));
        assert!(!should_dial_for_mesh("aaa", "aaa", 0, false, 8), "never dial self");
        // Dedup.
        assert!(!should_dial_for_mesh("aaa", "bbb", 1, true, 8));
        // Cap.
        assert!(!should_dial_for_mesh("aaa", "zzz", 8, false, 8));
        assert!(should_dial_for_mesh("aaa", "zzz", 7, false, 8));
    }

    #[test]
    fn tier_labels_describe_effect_classes() {
        assert_eq!(tier_label(agent::effects::Tier::Wasm), "");
        assert_eq!(tier_label(agent::effects::Tier::ProcBash), " (sandboxed shell)");
        assert_eq!(tier_label(agent::effects::Tier::Gpu), " (GPU)");
    }

    #[test]
    fn human_len_scales() {
        assert_eq!(human_len(950), "950");
        assert_eq!(human_len(3_456), "3.5k");
        assert_eq!(human_len(1_234_567), "1.2M");
    }
}
