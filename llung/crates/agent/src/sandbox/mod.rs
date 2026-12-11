// crates/agent/src/sandbox/mod.rs
//
// Sandboxed execution for the effect tiers that need real processes:
// `proc:bash`, `repl:*`, `gpu:*`, plus the pdf helper.
//
// Layout (plan A1 — one policy, per-OS backends):
//
//   spec.rs       the POLICY: what a child may touch (ro/rw paths,
//                 workspace, env, tmp, gpu, memory, no network) and what
//                 it runs. Platform-neutral; this is what callers build.
//   process.rs    shared execution: output cap, wall-clock timeout,
//                 piped spawn, size parsing.
//   closure.rs    runtime resolution (Nix closure / bundle / fallback).
//   bwrap.rs      Linux: policy -> bubblewrap argv (+ systemd scope).
//   seatbelt.rs   macOS: policy -> SBPL profile + sandbox-exec.
//   groups.rs     macOS: process groups, resource watchdog, cleanup.
//   bash.rs, repl.rs, pdf.rs   the callers — they build a policy and
//                 never name a backend.
//
// A new OS is a new backend module, never a new caller: `Sandbox` is
// re-exported below, and each backend adds `run` / `spawn_piped` to it
// under its own `cfg`.

pub mod bash;
pub mod closure;
pub mod pdf;
pub mod process;
pub mod repl;
pub mod spec;
pub mod torus;

#[cfg(target_os = "linux")]
pub mod bwrap;
#[cfg(target_os = "macos")]
pub(crate) mod groups;
#[cfg(target_os = "macos")]
pub mod seatbelt;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!(
    "llung's sandbox has no backend for this OS. Add one under crates/agent/src/sandbox/ \
     (plan A1: build the policy in spec.rs, render and execute it in a per-OS backend module, \
     and never let a tool run unsandboxed by default)."
);

pub use process::{MAX_OUTPUT_BYTES, SandboxOutput};
/// The policy every caller builds; the backend for the host OS supplies
/// `run` / `spawn_piped`.
pub use spec::Sandbox;

/// Resolve the sandbox runtime ahead of the first tool call. The first
/// resolution is the slow part of a cold sandboxed call (~2 s on a Nix
/// host: one closure query per runtime binary); afterwards it's served
/// from the in-process cache and a sandboxed bash call costs ~30 ms.
/// Lookup only — no sandbox or interpreter is started, so this needs no
/// permission grant. Blocking: call it via `spawn_blocking`.
/// Platform-neutral: on non-Nix hosts `resolve_runtime` takes its
/// fallback path and this is near-instant. On macOS it also removes,
/// once per process, what earlier app instances left behind.
pub fn warm_up() {
    #[cfg(target_os = "macos")]
    groups::sweep_stale();
    if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
        return; // tools run unsandboxed: nothing to resolve
    }
    let start = std::time::Instant::now();
    // Exactly what every sandboxed call builds first: the runtime
    // closure plus the optional companions (uv, git).
    let _ = Sandbox::baseline("true", Vec::new());
    repl::warm_closures();
    tracing::debug!(elapsed = ?start.elapsed(), "sandbox warm-up done");
}

/// Kill every sandboxed process this app instance started and remove
/// their temp directories. Blocking. Call on app exit: macOS has no
/// die-with-parent, so sandboxed children outlive the app otherwise.
/// Does nothing on Linux, where bubblewrap ties them to the app.
pub fn shutdown() {
    #[cfg(target_os = "macos")]
    groups::shutdown();
}

/// True (with a note on stderr) when this host cannot run a sandboxed
/// child: the sandbox is switched off or the backend's tool is missing.
#[cfg(test)]
pub(crate) fn backend_missing() -> bool {
    if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
        eprintln!("LLUNG_SANDBOX=off; skipping");
        return true;
    }
    #[cfg(target_os = "linux")]
    if closure::which("bwrap").is_none() {
        eprintln!("bubblewrap not on PATH; skipping");
        return true;
    }
    #[cfg(target_os = "macos")]
    if !std::path::Path::new("/usr/bin/sandbox-exec").exists() {
        eprintln!("sandbox-exec not present; skipping");
        return true;
    }
    false
}
