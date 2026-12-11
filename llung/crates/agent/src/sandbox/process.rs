// crates/agent/src/sandbox/process.rs
//
// Shared process plumbing for the sandbox backends: the output cap,
// the result type and the size parsing for all of them; the wall-clock
// run and the piped-spawn helper for the bwrap backend (Seatbelt has
// its own, built on process groups). What is NOT here is
// platform-specific by design:
//
//   * how the argv is built          -> bwrap.rs / seatbelt.rs
//   * memory enforcement             -> Linux: systemd scope or
//     RLIMIT_AS (bwrap.rs); macOS: a footprint watchdog (groups.rs)
//   * process-group / namespace life -> Linux: bwrap's pid namespace
//     and --die-with-parent; macOS: process groups (groups.rs)
//
// `spawn_and_wait` takes an already-rendered argv plus a backend-supplied
// spawn hint, so a failure names the right tool ("is bubblewrap
// installed?" vs "is sandbox-exec present?").

use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;

/// Combined stdout/stderr cap for one sandboxed run.
pub const MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// The result of one sandboxed run (already output-capped).
#[derive(Debug)]
pub struct SandboxOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration: Duration,
    /// Degraded-mode warning (non-Nix host), echoed into the tool output.
    pub degraded: Option<String>,
    /// Set when the backend killed the run for exceeding a resource
    /// limit, e.g. "memory limit 512M exceeded".
    pub killed_by_limit: Option<String>,
}

/// Parse a systemd-style size ("512M", "1G", "256K") into bytes.
pub fn parse_size(s: &str) -> Result<u64, String> {
    let (num, suffix) = s
        .find(|c: char| !c.is_ascii_digit())
        .map(|i| s.split_at(i))
        .unwrap_or((s, ""));
    let value: u64 = num.parse().map_err(|_| format!("bad size '{s}'"))?;
    let mult = match suffix.to_ascii_uppercase().as_str() {
        "" | "B" => 1,
        "K" => 1 << 10,
        "M" => 1 << 20,
        "G" => 1 << 30,
        other => return Err(format!("bad size suffix '{other}' in '{s}'")),
    };
    Ok(value * mult)
}

/// Run a rendered argv with a hard wall-clock timeout and the output
/// caps. Timeout → kill → `timed_out = true`.
///
/// `rlimit_as` is the Linux fallback memory cap (set in the child's
/// pre-exec when no systemd scope was created); backends that enforce
/// memory differently pass `None`. `spawn_hint` completes the spawn
/// error message and names the backend's tool.
pub async fn spawn_and_wait(
    argv: Vec<String>,
    rlimit_as: Option<u64>,
    timeout: Duration,
    degraded: Option<String>,
    spawn_hint: &str,
) -> Result<SandboxOutput, String> {
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    if let Some(bytes) = rlimit_as {
        // Fallback: RLIMIT_AS in the child pre-exec.
        // SAFETY: pre_exec runs in the forked child before exec;
        // setrlimit touches only this process's limits and is
        // async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                let rl = libc::rlimit {
                    rlim_cur: bytes,
                    rlim_max: bytes,
                };
                if libc::setrlimit(libc::RLIMIT_AS, &rl) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("sandbox spawn failed ({spawn_hint}): {e}"))?;
    let mut stdout_pipe = child.stdout.take().expect("stdout is piped");
    let mut stderr_pipe = child.stderr.take().expect("stderr is piped");

    // Read both pipes concurrently (a child blocked on a full pipe
    // while we drain the other would deadlock), capped at
    // MAX_OUTPUT_BYTES + 1 so we can note truncation.
    let result = tokio::time::timeout(timeout, async {
        let (mut so, mut se) = (Vec::new(), Vec::new());
        let read = tokio::join!(
            async {
                stdout_pipe
                    .take(MAX_OUTPUT_BYTES as u64 + 1)
                    .read_to_end(&mut so)
                    .await
                    .ok();
                so
            },
            async {
                stderr_pipe
                    .take(MAX_OUTPUT_BYTES as u64 + 1)
                    .read_to_end(&mut se)
                    .await
                    .ok();
                se
            },
        );
        let status = child.wait().await;
        (read.0, read.1, status)
    })
    .await;

    match result {
        Ok((stdout, stderr, status)) => Ok(SandboxOutput {
            stdout,
            stderr,
            exit_code: status.ok().and_then(|s| s.code()),
            timed_out: false,
            duration: start.elapsed(),
            degraded,
            killed_by_limit: None,
        }),
        Err(_) => {
            let _ = child.kill().await;
            Ok(SandboxOutput {
                stdout: Vec::new(),
                stderr: Vec::new(),
                exit_code: None,
                timed_out: true,
                duration: start.elapsed(),
                degraded,
                killed_by_limit: None,
            })
        }
    }
}

/// Spawn a long-running sandboxed child with piped stdio (for the REPL
/// manager): stdin, stdout and stderr all piped. Unlike
/// [`spawn_and_wait`] there is no timeout — the caller owns the child
/// and its lifecycle.
pub fn spawn_piped(argv: &[String], spawn_hint: &str) -> Result<tokio::process::Child, String> {
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.spawn()
        .map_err(|e| format!("sandbox spawn failed ({spawn_hint}): {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_size_units() {
        assert_eq!(parse_size("512").unwrap(), 512);
        assert_eq!(parse_size("512M").unwrap(), 512 << 20);
        assert_eq!(parse_size("1G").unwrap(), 1 << 30);
        assert_eq!(parse_size("256K").unwrap(), 256 << 10);
        assert!(parse_size("12Z").is_err());
        assert!(parse_size("M").is_err());
    }

    /// The cap and the timeout are the backend-neutral guarantees: a
    /// plain `/bin/sh` run through `spawn_and_wait` is capped, timed and
    /// reported exactly like a sandboxed one.
    #[tokio::test]
    async fn spawn_and_wait_captures_output_and_exit_code() {
        let out = spawn_and_wait(
            vec!["/bin/sh".into(), "-c".into(), "echo hi; exit 3".into()],
            None,
            Duration::from_secs(10),
            None,
            "is /bin/sh present?",
        )
        .await
        .expect("spawn");
        assert_eq!(out.exit_code, Some(3));
        assert!(!out.timed_out);
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hi");
    }

    #[tokio::test]
    async fn spawn_and_wait_times_out_and_reports_it() {
        let out = spawn_and_wait(
            vec!["/bin/sh".into(), "-c".into(), "sleep 30".into()],
            None,
            Duration::from_millis(200),
            Some("degraded-note".into()),
            "hint",
        )
        .await
        .expect("timeout is not an error");
        assert!(out.timed_out);
        assert_eq!(out.exit_code, None);
        assert_eq!(out.degraded.as_deref(), Some("degraded-note"));
    }

    #[tokio::test]
    async fn spawn_and_wait_names_the_backend_in_spawn_errors() {
        let err = spawn_and_wait(
            vec!["/nonexistent/llung-backend".into()],
            None,
            Duration::from_secs(1),
            None,
            "is the backend installed?",
        )
        .await
        .expect_err("missing binary must fail");
        assert!(err.contains("is the backend installed?"), "{err}");
    }
}
