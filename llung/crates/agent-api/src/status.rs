// crates/agent-api/src/status.rs
//
// What an agent is doing right now, shared with the UI. The agent loop
// is busy (and deaf to commands) during a turn, so the UI reads this
// snapshot instead of asking the loop: `/status`, the status row, and
// the watchdog all look here.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The current activity of an agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Waiting for messages / wake-ups.
    Idle,
    /// Building the history view (summarizer model calls).
    Compressing,
    /// Waiting on the agent's own model.
    Thinking,
    /// Running a tool.
    Tool(String),
    /// Waiting for the operator to answer a permission prompt.
    AwaitingPermission(String),
    /// The agent loop died (panic outside a turn); see the log.
    Crashed(String),
}

impl Phase {
    pub fn label(&self) -> String {
        match self {
            Phase::Idle => "idle".into(),
            Phase::Compressing => "compressing history".into(),
            Phase::Thinking => "thinking".into(),
            Phase::Tool(t) => format!("running {t}"),
            Phase::AwaitingPermission(e) => format!("waiting for permission: {e}"),
            Phase::Crashed(e) => format!("CRASHED ({e})"),
        }
    }
}

/// Snapshot of one agent's activity.
#[derive(Debug, Clone)]
pub struct AgentStatus {
    pub name: String,
    pub phase: Phase,
    /// When `phase` began.
    pub phase_since: Instant,
    /// When the running turn began (`None`: no turn).
    pub turn_since: Option<Instant>,
    /// Topic of the running (or last) turn.
    pub topic: String,
    /// Completed tool steps in the running turn.
    pub step: u32,
    /// Turns waiting in the inbox.
    pub queued: usize,
    /// Active wake-up watches, one line each.
    pub watches: Vec<String>,
    /// Standing grants (answered mid-turn from here: the loop is busy).
    pub standing: Vec<String>,
    /// The last turn failure, if any.
    pub last_error: Option<String>,
}

impl AgentStatus {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            phase: Phase::Idle,
            phase_since: Instant::now(),
            turn_since: None,
            topic: String::new(),
            step: 0,
            queued: 0,
            watches: Vec::new(),
            standing: Vec::new(),
            last_error: None,
        }
    }

    /// One line for `/status` and the status row, e.g.
    /// `scout: running gpu:torch 4m (turn 12m, step 3) · 1 queued · 2 watches`.
    pub fn summary(&self) -> String {
        let mut s = format!("{}: {}", self.name, self.phase.label());
        if !matches!(self.phase, Phase::Idle | Phase::Crashed(_)) {
            s.push_str(&format!(" {}", human_duration(self.phase_since.elapsed())));
        }
        if let Some(t) = self.turn_since {
            s.push_str(&format!(
                " (turn {}, step {})",
                human_duration(t.elapsed()),
                self.step
            ));
        }
        if self.queued > 0 {
            s.push_str(&format!(" · {} queued", self.queued));
        }
        if !self.watches.is_empty() {
            s.push_str(&format!(
                " · {} watch{}",
                self.watches.len(),
                if self.watches.len() == 1 { "" } else { "es" }
            ));
        }
        s
    }

    /// Short form for the status row: `scout (gpu:torch 4m)`.
    pub fn short(&self) -> String {
        match &self.phase {
            Phase::Idle if self.watches.is_empty() => self.name.clone(),
            Phase::Idle => format!("{} (watching)", self.name),
            Phase::Tool(t) => format!(
                "{} ({t} {})",
                self.name,
                human_duration(self.phase_since.elapsed())
            ),
            Phase::AwaitingPermission(_) => format!("{} (needs permission)", self.name),
            Phase::Crashed(_) => format!("{} (crashed)", self.name),
            p => format!(
                "{} ({} {})",
                self.name,
                p.label(),
                human_duration(self.phase_since.elapsed())
            ),
        }
    }
}

/// Shared handle: the agent writes, the UI reads.
pub type StatusHandle = Arc<Mutex<AgentStatus>>;

pub fn new_handle(name: &str) -> StatusHandle {
    Arc::new(Mutex::new(AgentStatus::new(name)))
}

/// Apply `f` to the status (poisoned locks are recovered: status is
/// advisory and must never take the agent down).
pub fn update(handle: &StatusHandle, f: impl FnOnce(&mut AgentStatus)) {
    let mut guard = handle.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut guard);
}

pub fn snapshot(handle: &StatusHandle) -> AgentStatus {
    handle.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Enter `phase` (resets the phase clock only when it changes).
pub fn set_phase(handle: &StatusHandle, phase: Phase) {
    update(handle, |s| {
        if s.phase != phase {
            s.phase = phase;
            s.phase_since = Instant::now();
        }
    });
}

/// `42s`, `12m`, `3h05m`.
pub fn human_duration(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m", secs / 60)
    } else {
        format!("{}h{:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_names_phase_turn_queue_and_watches() {
        let h = new_handle("scout");
        assert_eq!(snapshot(&h).summary(), "scout: idle");
        update(&h, |s| {
            s.turn_since = Some(Instant::now());
            s.step = 3;
            s.queued = 1;
            s.watches = vec!["w1".into(), "w2".into()];
        });
        set_phase(&h, Phase::Tool("gpu:torch".into()));
        let line = snapshot(&h).summary();
        assert!(line.starts_with("scout: running gpu:torch 0s (turn 0s, step 3)"), "{line}");
        assert!(line.ends_with("· 1 queued · 2 watches"), "{line}");
        assert_eq!(snapshot(&h).short(), "scout (gpu:torch 0s)");
    }

    #[test]
    fn durations_are_compact() {
        assert_eq!(human_duration(Duration::from_secs(42)), "42s");
        assert_eq!(human_duration(Duration::from_secs(12 * 60 + 5)), "12m");
        assert_eq!(human_duration(Duration::from_secs(3 * 3600 + 5 * 60)), "3h05m");
    }
}
