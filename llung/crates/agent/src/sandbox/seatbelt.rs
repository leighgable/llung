// crates/agent/src/sandbox/seatbelt.rs
//
// The macOS backend: render a `spec::Sandbox` policy into a Seatbelt
// (SBPL) profile and run it with `/usr/bin/sandbox-exec`.
//
// What the child gets:
//   * reads: the fixed system allowlist in `BASE_PROFILE` plus the
//     policy's binds; nothing else, and no metadata outside the
//     ancestors of those paths
//   * writes: the policy's read-write binds and a private temp
//     directory (`HOME`, `TMPDIR`)
//   * no network, no Mach services, no GPU
//   * only the policy's environment
//
// The profile text depends only on the shape of the policy (how many
// paths of which kind, in which order). Every path travels as a `-D`
// parameter and is never written into the profile text.
//
// Seatbelt filters paths, it does not mount: a bind whose destination
// differs from its source is refused, and `create_dev` / `create_proc`
// are ignored. SBPL is last-match-wins, so path rules are emitted
// parent before child and a read-only path inside a writable one keeps
// its write protection.
//
// Process lifetime and resource limits are in `groups.rs`.

use crate::sandbox::groups::{self, Limits};
use crate::sandbox::process::{self, MAX_OUTPUT_BYTES, SandboxOutput};
use crate::sandbox::spec::{BindKind, Sandbox};
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;

const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// The spawn-error hint for this backend (see `process::spawn_and_wait`).
const SPAWN_HINT: &str = "is /usr/bin/sandbox-exec present?";

/// How long `run` keeps reading output after the command has exited
/// and its group is dead. A process outside the group can hold the
/// pipes open, so end-of-file may never come.
const DRAIN_GRACE: Duration = Duration::from_millis(250);

/// Rules every profile starts with: process control, the system
/// runtime, standard device files and POSIX IPC.
const BASE_PROFILE: &str = r##"(version 1)
(deny default)
(allow process-fork)
(allow process-exec)
(allow signal (target same-sandbox))
(allow sysctl-read)
(allow ipc-posix-sem)
(allow ipc-posix-shm* (ipc-posix-name-regex #"^/psm_"))
(allow file-read* (literal "/"))
(allow file-read* (subpath "/usr/lib") (subpath "/System/Library") (subpath "/private/var/db/dyld"))
(allow file-read* (subpath "/bin") (subpath "/usr/bin"))
(allow file-read* (subpath "/usr/share/terminfo"))
(allow file-read* (literal "/private/var/select/sh"))
(allow file-read-metadata (literal "/etc") (literal "/var") (literal "/tmp") (subpath "/private/etc"))
(allow file-read* file-write-data (literal "/dev/null"))
(allow file-read* (literal "/dev/urandom") (literal "/dev/random") (literal "/dev/zero"))
(allow file-read* file-write-data (literal "/dev/stdin") (literal "/dev/stdout") (literal "/dev/stderr") (subpath "/dev/fd"))
"##;

/// How the child may use one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Access {
    Ro,
    Rw,
}

/// The policy's paths, resolved against the filesystem.
#[derive(Debug)]
struct Paths {
    /// Canonical bound paths, parent before child; equal depths keep
    /// policy order.
    layers: Vec<(PathBuf, Access)>,
    /// Symlinks crossed while resolving the binds.
    links: Vec<PathBuf>,
    /// Every ancestor directory of a layer or link, except `/`.
    ancestors: Vec<PathBuf>,
}

/// Resolve `path` like `realpath(3)` and also return every symlink
/// crossed on the way, each as its own canonical location.
fn resolve_with_links(path: &Path) -> std::io::Result<(PathBuf, Vec<PathBuf>)> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let push = |pending: &mut Vec<OsString>, p: &Path| {
        for component in p.components().rev() {
            match component {
                Component::Normal(name) => pending.push(name.to_os_string()),
                Component::ParentDir => pending.push("..".into()),
                _ => {}
            }
        }
    };
    let mut pending: Vec<OsString> = Vec::new();
    push(&mut pending, &absolute);
    let mut resolved = PathBuf::from("/");
    let mut links = Vec::new();
    while let Some(name) = pending.pop() {
        if name == ".." {
            resolved.pop();
            continue;
        }
        let candidate = resolved.join(&name);
        if std::fs::symlink_metadata(&candidate)?.file_type().is_symlink() {
            if links.len() >= 40 {
                return Err(std::io::Error::other("too many levels of symbolic links"));
            }
            let target = std::fs::read_link(&candidate)?;
            links.push(candidate);
            if target.is_absolute() {
                resolved = PathBuf::from("/");
            }
            push(&mut pending, &target);
        } else {
            resolved = candidate;
        }
    }
    Ok((resolved, links))
}

impl Paths {
    /// Resolve the policy's binds plus the private temp directory
    /// (`tmp`, already canonical). Fails on a remapped bind or a bind
    /// source that does not exist.
    fn resolve(spec: &Sandbox, tmp: Option<&Path>) -> Result<Paths, String> {
        if let Some(bind) = spec.remapped_binds().first() {
            return Err(format!(
                "sandbox: cannot expose {} at {}: the macOS sandbox cannot remap paths",
                bind.src.display(),
                bind.dest.display()
            ));
        }
        let mut layers: Vec<(PathBuf, Access)> = Vec::new();
        let mut links: BTreeSet<PathBuf> = BTreeSet::new();
        if let Some(tmp) = tmp {
            layers.push((tmp.to_path_buf(), Access::Rw));
        }
        for bind in &spec.binds {
            let (canonical, crossed) = resolve_with_links(&bind.src)
                .map_err(|e| format!("sandbox: cannot resolve {}: {e}", bind.src.display()))?;
            let access = match bind.kind {
                BindKind::Ro => Access::Ro,
                BindKind::Rw => Access::Rw,
            };
            layers.push((canonical, access));
            links.extend(crossed);
        }
        layers.sort_by_key(|(path, _)| path.components().count());
        let mut ancestors: BTreeSet<PathBuf> = BTreeSet::new();
        for path in layers.iter().map(|(path, _)| path).chain(links.iter()) {
            for ancestor in path.ancestors().skip(1) {
                if ancestor != Path::new("/") {
                    ancestors.insert(ancestor.to_path_buf());
                }
            }
        }
        Ok(Paths {
            layers,
            links: links.into_iter().collect(),
            ancestors: ancestors.into_iter().collect(),
        })
    }

    /// The `-D` parameters the profile from [`profile_text`] refers to.
    fn params(&self) -> Vec<(String, String)> {
        let value = |path: &PathBuf| path.to_string_lossy().into_owned();
        let layers = self.layers.iter().enumerate().map(|(i, (path, _))| (format!("P{i}"), value(path)));
        let links = self.links.iter().enumerate().map(|(i, path)| (format!("L{i}"), value(path)));
        let ancestors = self.ancestors.iter().enumerate().map(|(i, path)| (format!("A{i}"), value(path)));
        layers.chain(links).chain(ancestors).collect()
    }

    fn profile(&self) -> String {
        let kinds: Vec<Access> = self.layers.iter().map(|(_, access)| *access).collect();
        profile_text(&kinds, self.links.len(), self.ancestors.len())
    }
}

/// The SBPL profile for a policy with these path rules, in order.
/// Parameters are named `P<i>` (bound paths), `L<i>` (symlinks) and
/// `A<i>` (ancestor directories).
fn profile_text(layers: &[Access], links: usize, ancestors: usize) -> String {
    let mut text = String::from(BASE_PROFILE);
    for (i, access) in layers.iter().enumerate() {
        match access {
            Access::Ro => {
                text.push_str(&format!("(allow file-read* (subpath (param \"P{i}\")))\n"));
                text.push_str(&format!("(deny file-write* (subpath (param \"P{i}\")))\n"));
            }
            Access::Rw => {
                text.push_str(&format!("(allow file-read* file-write* (subpath (param \"P{i}\")))\n"));
            }
        }
    }
    for i in 0..links {
        text.push_str(&format!("(allow file-read-metadata (literal (param \"L{i}\")))\n"));
    }
    for i in 0..ancestors {
        text.push_str(&format!("(allow file-read-metadata (literal (param \"A{i}\")))\n"));
    }
    text.push_str("(deny network*)\n");
    text
}

/// Everything needed to spawn one sandboxed child.
struct Prepared {
    argv: Vec<String>,
    env: Vec<(String, String)>,
    cwd: Option<PathBuf>,
    /// The child's private temp directory; the caller hands it to
    /// `groups::register` or removes it.
    tmp: Option<PathBuf>,
}

impl Sandbox {
    /// Render the policy: create the private temp directory, resolve
    /// the paths, build the `sandbox-exec` argv and the environment.
    fn prepare(&self) -> Result<Prepared, String> {
        if self.gpu {
            return Err("sandbox: GPU access is not available in the macOS sandbox".into());
        }
        let tmp = if self.tmp { Some(groups::create_tmp()?) } else { None };
        match self.prepare_with(tmp.as_deref()) {
            Ok((argv, env, cwd)) => Ok(Prepared { argv, env, cwd, tmp }),
            Err(e) => {
                if let Some(dir) = &tmp {
                    groups::remove_tmp(dir);
                }
                Err(e)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn prepare_with(
        &self,
        tmp: Option<&Path>,
    ) -> Result<(Vec<String>, Vec<(String, String)>, Option<PathBuf>), String> {
        let paths = Paths::resolve(self, tmp)?;
        let mut argv = vec![SANDBOX_EXEC.to_string(), "-p".into(), paths.profile()];
        for (key, value) in paths.params() {
            argv.push("-D".into());
            argv.push(format!("{key}={value}"));
        }
        argv.push("--".into());
        argv.push(self.program.clone());
        argv.extend(self.program_args.iter().cloned());

        let mut env = self.env.clone();
        if let Some(tmp) = tmp {
            let dir = tmp.to_string_lossy().into_owned();
            env.push(("HOME".into(), dir.clone()));
            env.push(("TMPDIR".into(), dir));
        }
        // Directory services are unreachable, so user lookups by uid fail.
        for name in ["USER", "LOGNAME"] {
            if !env.iter().any(|(key, _)| key == name) {
                env.push((name.into(), "sandbox".into()));
            }
        }
        let cwd = match &self.chdir {
            Some(dir) => Some(
                resolve_with_links(dir)
                    .map_err(|e| format!("sandbox: cannot resolve {}: {e}", dir.display()))?
                    .0,
            ),
            None => None,
        };
        Ok((argv, env, cwd))
    }

    /// Run the policy under Seatbelt with a hard wall-clock timeout and
    /// the output caps. Timeout → the whole process group is killed →
    /// `timed_out = true`. `memory_max` and a process-count cap are
    /// enforced by the polling watchdog; a run it kills reports
    /// `killed_by_limit`. Processes the command leaves running in its
    /// group are killed when it exits. Output written after the command
    /// exited is read for at most `DRAIN_GRACE`.
    pub async fn run(&self, timeout: Duration) -> Result<SandboxOutput, String> {
        let memory = match &self.memory_max {
            Some(limit) => Some(process::parse_size(limit)?),
            None => None,
        };
        let prepared = self.prepare()?;
        let cores = std::thread::available_parallelism().map(|n| n.get() as u64).unwrap_or(1);
        let cpu_secs = timeout.as_secs().max(1).saturating_mul(cores);
        let mut cmd = command(&prepared, Some(cpu_secs));
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let start = Instant::now();
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(e) => {
                if let Some(dir) = &prepared.tmp {
                    groups::remove_tmp(dir);
                }
                return Err(format!("sandbox spawn failed ({SPAWN_HINT}): {e}"));
            }
        };
        let pgid = child.id().expect("a just-spawned child has a pid") as i32;
        let limits = Limits { memory, max_procs: Some(groups::RUN_MAX_PROCS) };
        let group = groups::register(pgid, limits, prepared.tmp.clone(), false);
        let mut stdout_pipe = child.stdout.take().expect("stdout is piped").take(MAX_OUTPUT_BYTES as u64 + 1);
        let mut stderr_pipe = child.stderr.take().expect("stderr is piped").take(MAX_OUTPUT_BYTES as u64 + 1);
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());

        let result = tokio::time::timeout(timeout, async {
            let output = async {
                // A read error ends that stream; what was read is kept.
                let _ = tokio::join!(stdout_pipe.read_to_end(&mut stdout), stderr_pipe.read_to_end(&mut stderr));
            };
            let exit = async {
                let status = child.wait().await;
                // Whatever the command left running in its group goes.
                let _ = tokio::task::spawn_blocking(move || groups::kill_group(pgid)).await;
                status
            };
            tokio::pin!(output, exit);
            tokio::select! {
                _ = &mut output => exit.await,
                status = &mut exit => {
                    let _ = tokio::time::timeout(DRAIN_GRACE, &mut output).await;
                    status
                }
            }
        })
        .await;

        let (exit_code, timed_out) = match result {
            Ok(status) => (status.ok().and_then(|s| s.code()), false),
            Err(_) => {
                let _ = tokio::task::spawn_blocking(move || groups::kill_group(pgid)).await;
                let _ = child.wait().await;
                stdout.clear();
                stderr.clear();
                (None, true)
            }
        };
        groups::release(pgid);
        Ok(SandboxOutput {
            stdout,
            stderr,
            exit_code,
            timed_out,
            duration: start.elapsed(),
            degraded: self.degraded.clone(),
            killed_by_limit: group.killed(),
        })
    }

    /// Spawn a long-running sandboxed child with piped stdio (the REPL
    /// manager). No timeout: the caller owns the child. The child leads
    /// its own process group, which stays registered until it exits;
    /// `memory_max` and a process-count cap apply to it.
    pub async fn spawn_piped(&self) -> Result<tokio::process::Child, String> {
        let memory = match &self.memory_max {
            Some(limit) => Some(process::parse_size(limit)?),
            None => None,
        };
        let prepared = self.prepare()?;
        let mut cmd = command(&prepared, None);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let child = match cmd.spawn() {
            Ok(child) => child,
            Err(e) => {
                if let Some(dir) = &prepared.tmp {
                    groups::remove_tmp(dir);
                }
                return Err(format!("sandbox spawn failed ({SPAWN_HINT}): {e}"));
            }
        };
        let pgid = child.id().expect("a just-spawned child has a pid") as i32;
        let limits = Limits { memory, max_procs: Some(groups::SESSION_MAX_PROCS) };
        groups::register(pgid, limits, prepared.tmp, true);
        Ok(child)
    }
}

/// The command for a prepared sandbox: cleared environment, its own
/// process group, and resource limits applied before exec — the
/// per-user process backstop and, when given, a CPU-time limit in
/// seconds (per process).
fn command(prepared: &Prepared, cpu_secs: Option<u64>) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(&prepared.argv[0]);
    cmd.args(&prepared.argv[1..])
        .env_clear()
        .envs(prepared.env.iter().map(|(key, value)| (key.as_str(), value.as_str())))
        .process_group(0);
    if let Some(cwd) = &prepared.cwd {
        cmd.current_dir(cwd);
    }
    let nproc = groups::nproc_backstop();
    // SAFETY: pre_exec runs in the forked child before exec; setrlimit
    // touches only that process's limits and is async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            for (resource, limit) in [(libc::RLIMIT_NPROC, nproc), (libc::RLIMIT_CPU, cpu_secs)] {
                let Some(limit) = limit else { continue };
                let rl = libc::rlimit { rlim_cur: limit, rlim_max: limit };
                if libc::setrlimit(resource, &rl) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::spec::{Bind, BindKind};

    /// A scratch directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let dir = std::env::temp_dir().join(format!("llung-seatbelt-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
        fn dir(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::create_dir_all(&path).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn skip() -> bool {
        crate::sandbox::backend_missing()
    }

    fn sh(script: &str) -> Sandbox {
        Sandbox::baseline("sh", vec!["-c".into(), script.into()])
    }

    async fn run(sb: &Sandbox) -> SandboxOutput {
        sb.run(Duration::from_secs(20)).await.expect("sandbox run")
    }

    fn text(bytes: &[u8]) -> String {
        String::from_utf8_lossy(bytes).trim().to_string()
    }

    fn gone(pid: i32) -> bool {
        for _ in 0..100 {
            if groups::live_pids(pid).is_empty() && unsafe { libc::kill(pid, 0) } != 0 {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    // ── rendering ────────────────────────────────────────────────────

    #[test]
    fn profile_is_deterministic_and_golden() {
        let text = profile_text(&[Access::Ro, Access::Rw, Access::Ro], 1, 2);
        let expected = [
            BASE_PROFILE,
            "(allow file-read* (subpath (param \"P0\")))\n",
            "(deny file-write* (subpath (param \"P0\")))\n",
            "(allow file-read* file-write* (subpath (param \"P1\")))\n",
            "(allow file-read* (subpath (param \"P2\")))\n",
            "(deny file-write* (subpath (param \"P2\")))\n",
            "(allow file-read-metadata (literal (param \"L0\")))\n",
            "(allow file-read-metadata (literal (param \"A0\")))\n",
            "(allow file-read-metadata (literal (param \"A1\")))\n",
            "(deny network*)\n",
        ]
        .concat();
        assert_eq!(text, expected);
        assert_eq!(text, profile_text(&[Access::Ro, Access::Rw, Access::Ro], 1, 2));
    }

    #[test]
    fn base_profile_is_deny_default_and_names_no_user_path() {
        assert!(BASE_PROFILE.starts_with("(version 1)\n(deny default)\n"));
        assert!(!BASE_PROFILE.contains("/Users"));
        assert!(!BASE_PROFILE.contains("network"));
        assert!(!BASE_PROFILE.contains("mach-lookup"));
        assert!(!BASE_PROFILE.contains("iokit"));
    }

    #[test]
    fn paths_never_reach_the_profile_text() {
        let scratch = Scratch::new("hostile");
        let hostile = scratch.dir("we\"ird (dir) $x 'q' #\"y");
        let mut sb = Sandbox::new("true", Vec::new());
        sb.bind_rw(&hostile, &hostile);
        let paths = Paths::resolve(&sb, None).unwrap();
        let profile = paths.profile();
        assert!(!profile.contains("ird"));
        assert!(paths.params().iter().any(|(key, value)| key == "P0" && value.ends_with("#\"y")));
    }

    #[test]
    fn layers_are_canonical_parent_first_and_keep_policy_order_at_equal_depth() {
        let scratch = Scratch::new("layers");
        let ws = scratch.dir("ws");
        let sub = scratch.dir("ws/experiments");
        let mut sb = Sandbox::new("true", Vec::new());
        sb.bind_rw(&sub, &sub);
        sb.bind_ro(&ws, &ws);
        sb.bind_rw(&ws, &ws);
        let paths = Paths::resolve(&sb, None).unwrap();
        let canonical = |p: &Path| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            paths.layers,
            vec![
                (canonical(&ws), Access::Ro),
                (canonical(&ws), Access::Rw),
                (canonical(&sub), Access::Rw),
            ]
        );
        // Every ancestor of a bound path is listed, the root is not.
        assert!(paths.ancestors.contains(&canonical(&scratch.0)));
        assert!(paths.ancestors.contains(&canonical(&ws)));
        assert!(!paths.ancestors.contains(&PathBuf::from("/")));
    }

    #[test]
    fn resolve_with_links_matches_canonicalize_and_reports_each_link() {
        let scratch = Scratch::new("links");
        let real = scratch.dir("real/inner");
        std::os::unix::fs::symlink("real", scratch.0.join("alias")).unwrap();
        std::os::unix::fs::symlink(scratch.0.join("alias/inner"), scratch.0.join("jump")).unwrap();

        let (resolved, links) = resolve_with_links(&scratch.0.join("jump")).unwrap();
        assert_eq!(resolved, std::fs::canonicalize(&real).unwrap());
        let base = std::fs::canonicalize(&scratch.0).unwrap();
        assert!(links.contains(&base.join("jump")), "{links:?}");
        assert!(links.contains(&base.join("alias")), "{links:?}");

        // The system temp dir is reached through a symlink (/var or /tmp).
        let (tmp, links) = resolve_with_links(Path::new("/tmp")).unwrap();
        assert_eq!(tmp, PathBuf::from("/private/tmp"));
        assert_eq!(links, vec![PathBuf::from("/tmp")]);

        assert!(resolve_with_links(&scratch.0.join("missing")).is_err());
    }

    #[test]
    fn a_remapped_bind_is_refused() {
        let mut sb = Sandbox::new("true", Vec::new());
        sb.binds.push(Bind { src: "/bin".into(), dest: "/opt/bin".into(), kind: BindKind::Ro });
        let err = Paths::resolve(&sb, None).unwrap_err();
        assert!(err.contains("cannot remap"), "{err}");
    }

    #[tokio::test]
    async fn a_missing_bind_source_and_a_gpu_policy_are_refused() {
        let mut sb = Sandbox::new("true", Vec::new());
        sb.bind_ro("/nonexistent/llung-x", "/nonexistent/llung-x");
        let err = sb.run(Duration::from_secs(5)).await.unwrap_err();
        assert!(err.contains("cannot resolve /nonexistent/llung-x"), "{err}");

        let mut sb = Sandbox::new("true", Vec::new());
        sb.enable_gpu();
        let err = sb.run(Duration::from_secs(5)).await.unwrap_err();
        assert!(err.contains("GPU"), "{err}");
        assert!(sb.spawn_piped().await.is_err());
    }

    // ── confinement (real sandbox-exec) ──────────────────────────────

    #[tokio::test]
    async fn smoke_echo_in_seatbelt() {
        if skip() {
            return;
        }
        let out = run(&sh("echo hi; exit 3")).await;
        assert_eq!(out.exit_code, Some(3), "stderr: {}", text(&out.stderr));
        assert_eq!(text(&out.stdout), "hi");
        assert!(!out.timed_out);
        assert!(out.killed_by_limit.is_none());
    }

    #[tokio::test]
    async fn readonly_workspace_is_readable_and_blocks_writes() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("ro-ws");
        let ws = scratch.dir("ws");
        std::fs::write(ws.join("data.txt"), "hello").unwrap();
        let mut sb = sh("pwd; cat data.txt; echo; echo x > new.txt; rm data.txt; echo done");
        sb.workspace(&ws, false);
        let out = run(&sb).await;
        let stdout = text(&out.stdout);
        assert!(stdout.contains("hello"), "{stdout} / {}", text(&out.stderr));
        assert!(stdout.starts_with(&*std::fs::canonicalize(&ws).unwrap().to_string_lossy()), "{stdout}");
        assert!(!ws.join("new.txt").exists());
        assert!(ws.join("data.txt").exists());
    }

    #[tokio::test]
    async fn runs_and_rw_subdir_are_writable_inside_a_readonly_workspace() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("rw-sub");
        let ws = scratch.dir("ws");
        let sub = scratch.dir("ws/experiments");
        let runs = scratch.dir("runs");
        let mut sb = sh("echo a > experiments/a && echo b > \"$LLUNG_RUNS_DIR/b\" && echo c > top.txt");
        sb.workspace(&ws, false);
        sb.bind_rw(&sub, &sub);
        sb.bind_rw(&runs, &runs);
        sb.setenv("LLUNG_RUNS_DIR", runs.to_string_lossy().into_owned());
        let out = run(&sb).await;
        assert_ne!(out.exit_code, Some(0), "the workspace write must fail");
        assert!(sub.join("a").exists(), "stderr: {}", text(&out.stderr));
        assert!(runs.join("b").exists());
        assert!(!ws.join("top.txt").exists());
    }

    #[tokio::test]
    async fn a_readonly_bind_inside_a_writable_workspace_stays_readonly() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("ro-in-rw");
        let ws = scratch.dir("ws");
        let venv = scratch.dir("ws/.venv");
        std::fs::write(venv.join("lib.py"), "x = 1").unwrap();
        let mut sb = sh("echo ok > top.txt; echo evil >> .venv/lib.py; echo evil > .venv/new; mv .venv moved; cat .venv/lib.py");
        sb.workspace(&ws, true);
        sb.bind_ro(&venv, &venv);
        let out = run(&sb).await;
        assert!(ws.join("top.txt").exists(), "stderr: {}", text(&out.stderr));
        assert_eq!(std::fs::read_to_string(venv.join("lib.py")).unwrap(), "x = 1");
        assert!(!venv.join("new").exists());
        assert!(!ws.join("moved").exists());
        assert_eq!(text(&out.stdout), "x = 1");
    }

    #[tokio::test]
    async fn a_writable_bind_of_the_same_path_after_a_readonly_one_wins() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("same-path");
        let ws = scratch.dir("ws");
        let mut sb = sh("echo x > f");
        sb.workspace(&ws, false);
        sb.bind_rw(&ws, &ws);
        let out = run(&sb).await;
        assert_eq!(out.exit_code, Some(0), "stderr: {}", text(&out.stderr));
        assert!(ws.join("f").exists());
    }

    #[tokio::test]
    async fn the_home_directory_and_unlisted_paths_are_unreadable() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("secrets");
        let ws = scratch.dir("ws");
        let private = scratch.dir("private");
        std::fs::write(private.join("key"), "s3cret").unwrap();
        let home = std::env::var("HOME").expect("HOME");
        let script = format!(
            "cat '{key}'; ls '{private}'; ls '{home}'; ls '{home}/.ssh'; test -e '{key}' && echo EXISTS; \
             ln -s '{key}' \"$TMPDIR/link\" && cat \"$TMPDIR/link\"; echo end",
            key = private.join("key").display(),
            private = private.display(),
        );
        let mut sb = sh(&script);
        sb.workspace(&ws, false);
        let out = run(&sb).await;
        let stdout = text(&out.stdout);
        assert_eq!(stdout, "end", "stdout leaked: {stdout} / stderr: {}", text(&out.stderr));
        let stderr = text(&out.stderr);
        assert!(stderr.matches("Operation not permitted").count() >= 4, "{stderr}");
    }

    #[tokio::test]
    async fn writes_outside_the_writable_paths_are_denied() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("write-out");
        let ws = scratch.dir("ws");
        let outside = scratch.dir("outside");
        let script = format!(
            "echo x > '{}/f'; echo x > /private/tmp/llung-seatbelt-test-$$; echo x > \"$TMPDIR/ok\" && echo tmp-ok",
            outside.display()
        );
        let mut sb = sh(&script);
        sb.workspace(&ws, false);
        let out = run(&sb).await;
        assert_eq!(text(&out.stdout), "tmp-ok", "stderr: {}", text(&out.stderr));
        assert!(!outside.join("f").exists());
    }

    #[tokio::test]
    async fn network_is_denied_including_loopback() {
        if skip() {
            return;
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let script = format!(
            "/bin/bash -c 'echo hi > /dev/tcp/127.0.0.1/{port}' && echo CONNECTED; \
             /bin/bash -c 'echo hi > /dev/tcp/1.1.1.1/443' && echo CONNECTED; echo end"
        );
        let out = run(&sh(&script)).await;
        assert_eq!(text(&out.stdout), "end", "stderr: {}", text(&out.stderr));
        listener.set_nonblocking(true).unwrap();
        assert!(listener.accept().is_err(), "nothing may reach the listener");
    }

    #[tokio::test]
    async fn the_environment_is_the_policy_only_and_the_temp_dir_is_private_and_removed() {
        if skip() {
            return;
        }
        let out = run(&sh("env; echo \"TMP=$TMPDIR\"; echo x > \"$HOME/f\" && echo home-ok")).await;
        let stdout = text(&out.stdout);
        // The test harness's own variables do not reach the child.
        assert!(!stdout.contains("CARGO"), "{stdout}");
        assert!(stdout.contains("LANG=C"));
        assert!(stdout.contains("USER=sandbox"));
        assert!(stdout.contains("home-ok"), "{stdout} / {}", text(&out.stderr));
        let tmp = stdout.lines().find_map(|l| l.strip_prefix("TMP=")).expect("TMP line");
        assert!(tmp.contains("llung-sbx-"), "{tmp}");
        assert!(stdout.contains(&format!("HOME={tmp}")));
        assert!(!Path::new(tmp).exists(), "the temp dir is removed after the run");
    }

    // ── lifetime and limits ──────────────────────────────────────────

    #[tokio::test]
    async fn timeout_kills_the_whole_group() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("timeout");
        let runs = scratch.dir("runs");
        let mut sb = sh("/bin/sleep 300 & echo $! > \"$LLUNG_RUNS_DIR/pid\"; /bin/sleep 300");
        sb.bind_rw(&runs, &runs);
        sb.setenv("LLUNG_RUNS_DIR", runs.to_string_lossy().into_owned());
        let start = Instant::now();
        let out = sb.run(Duration::from_secs(1)).await.expect("timeout is not an error");
        assert!(out.timed_out);
        assert_eq!(out.exit_code, None);
        assert!(start.elapsed() < Duration::from_secs(10));
        let pid: i32 = std::fs::read_to_string(runs.join("pid")).unwrap().trim().parse().unwrap();
        assert!(gone(pid), "the forked sleeper must die with the group");
    }

    #[tokio::test]
    async fn processes_left_behind_are_killed_when_the_command_exits() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("leftover");
        let runs = scratch.dir("runs");
        let mut sb = sh("/bin/sleep 300 & echo $! > \"$LLUNG_RUNS_DIR/pid\"; echo done");
        sb.bind_rw(&runs, &runs);
        sb.setenv("LLUNG_RUNS_DIR", runs.to_string_lossy().into_owned());
        let start = Instant::now();
        let out = run(&sb).await;
        assert!(!out.timed_out);
        assert_eq!(text(&out.stdout), "done");
        assert!(start.elapsed() < Duration::from_secs(10), "must not wait for the sleeper");
        let pid: i32 = std::fs::read_to_string(runs.join("pid")).unwrap().trim().parse().unwrap();
        assert!(gone(pid));
    }

    #[tokio::test]
    async fn a_run_over_its_memory_limit_is_killed_and_says_so() {
        if skip() {
            return;
        }
        let mut sb = sh("/usr/bin/perl -e '$x = \"x\" x (400 << 20); sleep 60'");
        sb.memory_max("64M");
        let out = run(&sb).await;
        assert_eq!(out.killed_by_limit.as_deref(), Some("memory limit 64M exceeded"));
        assert!(!out.timed_out);
        assert_ne!(out.exit_code, Some(0));
    }

    #[tokio::test]
    async fn a_run_over_the_process_cap_is_killed_and_says_so() {
        if skip() {
            return;
        }
        // A bounded storm: 150 background sleepers, more than the cap.
        let out = run(&sh("i=0; while [ $i -lt 150 ]; do /bin/sleep 60 & i=$((i+1)); done; wait")).await;
        assert_eq!(
            out.killed_by_limit,
            Some(format!("process limit {} exceeded", groups::RUN_MAX_PROCS))
        );
    }

    #[tokio::test]
    async fn a_pipe_held_outside_the_group_does_not_stall_the_run() {
        if skip() {
            return;
        }
        let scratch = Scratch::new("escapee");
        let runs = scratch.dir("runs");
        // The grandchild starts its own session, keeps stdout open and
        // outlives the command.
        let script = "/usr/bin/perl -MPOSIX -e 'if (fork() == 0) { setsid();                       open(F, \">\", \"$ENV{LLUNG_RUNS_DIR}/pid\"); print F $$; close(F); sleep 120; }' ; \
                      while [ ! -s \"$LLUNG_RUNS_DIR/pid\" ]; do :; done; echo done";
        let mut sb = sh(script);
        sb.bind_rw(&runs, &runs);
        sb.setenv("LLUNG_RUNS_DIR", runs.to_string_lossy().into_owned());
        let start = Instant::now();
        let out = run(&sb).await;
        let escapee: i32 = std::fs::read_to_string(runs.join("pid")).unwrap().trim().parse().unwrap();
        // SAFETY: kill(2) on the process this test started.
        unsafe { libc::kill(escapee, libc::SIGKILL) };
        assert!(!out.timed_out);
        assert_eq!(text(&out.stdout), "done", "stderr: {}", text(&out.stderr));
        assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
    }

    /// A real fork bomb. Opt-in: it relies on the watchdog and the
    /// per-user process backstop to stay contained.
    #[tokio::test]
    #[ignore]
    async fn a_fork_bomb_is_contained() {
        if skip() {
            return;
        }
        let out = run(&sh("b(){ b|b& };b")).await;
        assert!(out.killed_by_limit.is_some() || out.timed_out);
    }

    #[tokio::test]
    async fn a_piped_session_talks_over_pipes_and_dies_as_a_group() {
        if skip() {
            return;
        }
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let sb = sh("/bin/sleep 300 & echo \"$! $TMPDIR\"; while read line; do echo \"got $line\"; done");
        let mut child = sb.spawn_piped().await.expect("spawn");
        let pid = child.id().unwrap() as i32;
        let mut stdin = child.stdin.take().unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let first = lines.next_line().await.unwrap().expect("first line");
        let (sleeper, tmp) = first.split_once(' ').expect("pid and tmp");
        let sleeper: i32 = sleeper.parse().unwrap();
        assert!(Path::new(tmp).is_dir());
        stdin.write_all(b"hello\n").await.unwrap();
        assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("got hello"));

        tokio::task::spawn_blocking(move || groups::kill_group(pid)).await.unwrap();
        let _ = child.wait().await;
        assert!(gone(sleeper), "the session's background process dies with the group");
        // The watchdog releases a session once its leader is gone.
        let mut removed = false;
        for _ in 0..100 {
            if !Path::new(tmp).exists() {
                removed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(removed, "the session temp dir is removed");
    }
}
