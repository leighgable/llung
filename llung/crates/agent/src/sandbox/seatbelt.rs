// crates/agent/src/sandbox/seatbelt.rs
//
// The macOS backend. Plan A1 lands the SKELETON only: the policy /
// backend split, plus a hard refusal at every entry point so a macOS
// build can never run a tool unsandboxed by accident (plan rule 6:
// "agents never run unsandboxed by default on any platform").
//
// What follows in the next A-track steps, all inside this file:
//   A2  render `spec::Sandbox` into an SBPL profile and run
//       `/usr/bin/sandbox-exec -p <profile> -D K=V … -- sh -c …`;
//       paths go in as `-D` parameters (never spliced into the profile
//       text), canonicalized; reads deny-default; `(deny network*)`.
//       `Sandbox::remapped_binds()` must be REFUSED here — Seatbelt
//       filters paths, it cannot mount (src ≠ dest is bwrap-only).
//   A3  spawn every child in its own process group and kill the group
//       (`process_group(0)` in both `run` and `spawn_piped`).
//   A4  RLIMIT_CPU + a footprint/process-count watchdog for
//       `memory_max` (RLIMIT_AS and RLIMIT_NPROC are not usable here).
//   A5  `closure::Runtime::Bundle` for the shipped app's runtime.
//
// The system and GPU allowlists come from spikes S2/S3; until they are
// recorded, there is nothing safe to render.

use crate::sandbox::process::SandboxOutput;
use crate::sandbox::spec::Sandbox;
use std::time::Duration;

/// Every entry point refuses with this until A2 lands. It names the
/// escape hatch explicitly, the way `bash.rs` labels `LLUNG_SANDBOX=off`.
const NOT_IMPLEMENTED: &str = "sandbox: the macOS Seatbelt backend is not implemented yet (plan A2) \
— refusing to run this tool unsandboxed; LLUNG_SANDBOX=off is the only (explicit, unconfined) \
escape hatch";

impl Sandbox {
    /// Run the policy under Seatbelt. A2 implements this; until then it
    /// is a loud refusal, never a passthrough.
    pub async fn run(&self, _timeout: Duration) -> Result<SandboxOutput, String> {
        Err(NOT_IMPLEMENTED.to_string())
    }

    /// Spawn a long-running sandboxed child with piped stdio (the REPL
    /// manager). A2/A3 implement this.
    pub async fn spawn_piped(&self) -> Result<tokio::process::Child, String> {
        Err(NOT_IMPLEMENTED.to_string())
    }
}
