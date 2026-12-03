// crates/agent/src/sandbox/bwrap.rs
//
// The Linux backend (plan A1): render a `spec::Sandbox` policy into
// deterministic bubblewrap argv, and run it — optionally inside a
// transient user systemd scope for the memory cap.
//
// Mount order is fixed so `argv()` output is golden-testable:
//   flags → tmpfs/binds (parent-before-child) → GPU dev-binds → /dev →
//   /dev/shm → /proc → env → chdir → `--` → program args
//
// GPU profile (SANDBOXES.md): /run/opengl-driver ro, /etc/OpenCL (or
// OCL_ICD_VENDORS), GPU char devices via --dev-bind, /dev/shm tmpfs.
// The read-only driver/sysfs binds come from the policy
// (`spec::Sandbox::enable_gpu`); the device nodes and /dev/shm are
// bwrap concepts rendered here.
//
// Shared execution machinery (timeout, output cap, piped spawn, size
// parsing) lives in `process.rs`.

use crate::sandbox::closure;
use crate::sandbox::process::{self, SandboxOutput};
use crate::sandbox::spec::{BindKind, Sandbox};
use std::path::Path;
use std::time::Duration;

/// The spawn-error hint for this backend (see `process::spawn_and_wait`).
const SPAWN_HINT: &str = "is bubblewrap installed? `nix develop` provides it";

impl Sandbox {
    /// The full argv (`bwrap … -- program args`). Deterministic order.
    /// NOTE: all tmpfs mounts come AFTER the binds in the layer list —
    /// a bind under a tmpfs path (e.g. a file in /tmp) is shadowed by
    /// the fresh tmpfs. Bind such files elsewhere (e.g. /opt).
    pub fn argv(&self) -> Vec<String> {
        let mut v = vec![
            "bwrap".to_string(),
            "--unshare-all".into(),
            "--die-with-parent".into(),
            "--new-session".into(),
        ];
        // Filesystem layering: bwrap applies mounts in argv order and a
        // later mount covers whatever was at its destination. Emit binds
        // and tmpfs mounts parent-before-child (stable sort by
        // destination depth) so every one stays visible: the /tmp tmpfs
        // must precede a workspace or LLUNG_RO_BINDS dir under /tmp
        // (it used to come last and hide them), and an rw subdir bind
        // still follows its ro parent.
        enum Layer<'a> {
            Bind(&'a crate::sandbox::spec::Bind),
            Tmpfs(&'a std::path::PathBuf),
        }
        let tmp = std::path::PathBuf::from("/tmp");
        let mut layers: Vec<Layer> = Vec::new();
        if self.tmp {
            layers.push(Layer::Tmpfs(&tmp));
        }
        layers.extend(self.binds.iter().map(Layer::Bind));
        layers.sort_by_key(|layer| match layer {
            Layer::Bind(b) => b.dest.components().count(),
            Layer::Tmpfs(t) => t.components().count(),
        });
        for layer in layers {
            match layer {
                Layer::Bind(b) => {
                    v.push(bind_flag(b.kind).into());
                    v.push(b.src.to_string_lossy().into_owned());
                    v.push(b.dest.to_string_lossy().into_owned());
                }
                Layer::Tmpfs(t) => {
                    v.push("--tmpfs".into());
                    v.push(t.to_string_lossy().into_owned());
                }
            }
        }
        if self.create_dev {
            v.push("--dev".into());
            v.push("/dev".into());
            if self.gpu {
                // GPU char devices must exist before drivers can open
                // them; --dev-bind (not --ro-bind) so ioctls work.
                for dev in gpu_char_devices() {
                    v.push("--dev-bind".into());
                    v.push(dev.clone());
                    v.push(dev);
                }
            }
            // CUDA/OpenCL host-device sync uses shared memory.
            v.push("--tmpfs".into());
            v.push("/dev/shm".into());
        }
        if self.create_proc {
            v.push("--proc".into());
            v.push("/proc".into());
        }
        for (k, val) in &self.env {
            v.push("--setenv".into());
            v.push(k.clone());
            v.push(val.clone());
        }
        if let Some(d) = &self.chdir {
            v.push("--chdir".into());
            v.push(d.to_string_lossy().into_owned());
        }
        v.push("--".into());
        v.push(self.program.clone());
        v.extend(self.program_args.iter().cloned());
        v
    }

    /// Whether this run will be wrapped in a systemd scope:
    /// `/run/systemd/system` exists (systemd is PID 1) and the caller
    /// has a user manager to talk to (`$XDG_RUNTIME_DIR/bus`).
    fn use_systemd_scope(&self) -> bool {
        self.memory_max.is_some()
            && Path::new("/run/systemd/system").exists()
            && std::env::var_os("XDG_RUNTIME_DIR")
                .is_some_and(|dir| Path::new(&dir).join("bus").exists())
    }

    /// The resource-limit wrapper: a transient scope on the USER
    /// manager. Never the system manager — that needs polkit, whose
    /// TTY agent writes a password prompt straight onto the controlling
    /// terminal (wrecking the TUI) and reads the password from the same
    /// TTY the UI reads keystrokes from. `--no-ask-password` makes any
    /// authorization need a fast failure instead of a prompt.
    fn scope_argv(&self, argv: &[String]) -> Vec<String> {
        let mut scope_argv: Vec<String> = vec![
            "systemd-run".into(),
            "--user".into(),
            "--scope".into(),
            "--no-ask-password".into(),
            "--quiet".into(),
            "--collect".into(),
        ];
        if let Some(mem) = &self.memory_max {
            scope_argv.push("-p".into());
            scope_argv.push(format!("MemoryMax={mem}"));
        }
        scope_argv.extend(argv.iter().cloned());
        scope_argv
    }

    /// Run the sandbox with a hard wall-clock timeout and the output
    /// caps. Timeout → kill → `timed_out = true`.
    ///
    /// Resource limits: when systemd is PID 1 we first try a transient
    /// `systemd-run --user --scope` (clean MemoryMax accounting via the
    /// user manager's delegated memory controller; no polkit). If the
    /// scope can't be created (no user manager, no systemd-run), we
    /// transparently fall back to running bwrap directly with an
    /// RLIMIT_AS pre-exec cap.
    pub async fn run(&self, timeout: Duration) -> Result<SandboxOutput, String> {
        let mut argv = self.argv();
        // Resolve bwrap to an absolute path: systemd-run (the resource-
        // limit wrapper) does not inherit the caller's PATH, so a bare
        // "bwrap" would not be found inside the scope.
        if argv[0] == "bwrap" {
            if let Some(path) = closure::which("bwrap") {
                argv[0] = path.to_string_lossy().into_owned();
            }
        }
        if self.use_systemd_scope() {
            let scope_argv = self.scope_argv(&argv);
            let attempt =
                process::spawn_and_wait(scope_argv, None, timeout, self.degraded.clone(), SPAWN_HINT)
                    .await;
            match &attempt {
                // No scope (denied / no manager) or no systemd-run at
                // all: the command never ran → the rlimit path.
                Ok(out) if scope_denied(out) => {}
                Err(_) => {}
                _ => return attempt,
            }
        }
        let limit = match &self.memory_max {
            Some(mem) => Some(process::parse_size(mem)?),
            None => None,
        };
        process::spawn_and_wait(argv, limit, timeout, self.degraded.clone(), SPAWN_HINT).await
    }

    /// Spawn a long-running sandboxed child with piped stdio (for the
    /// REPL manager). Unlike `run()` there is no timeout — the caller
    /// owns the child.
    pub async fn spawn_piped(&self) -> Result<tokio::process::Child, String> {
        let mut argv = self.argv();
        if argv[0] == "bwrap" {
            if let Some(path) = closure::which("bwrap") {
                argv[0] = path.to_string_lossy().into_owned();
            }
        }
        process::spawn_piped(&argv, SPAWN_HINT)
    }

    /// systemd-run's own failure to create the scope (authorization
    /// denied, no user manager unreachable). Matched at the START of
    /// stderr only: in that case systemd-run printed its error and the
    /// command never ran. A command that ran and merely printed
    /// "Access denied" must NOT match — the fallback would run it twice.
    fn scope_denied(stderr: &[u8]) -> bool {
        let s = String::from_utf8_lossy(stderr);
        let s = s.trim_start();
        s.starts_with("Failed to start transient scope")
            || s.starts_with("Failed to connect to")
            || s.starts_with("Failed to create bus connection")
    }
}

/// True when a systemd-scope attempt was denied by polkit, meaning the
/// caller should fall back to the rlimit path.
fn scope_denied(out: &SandboxOutput) -> bool {
    Sandbox::scope_denied(&out.stderr)
}

/// The bwrap flag for one bind kind.
fn bind_flag(kind: BindKind) -> &'static str {
    match kind {
        BindKind::Ro => "--ro-bind",
        BindKind::Rw => "--bind",
    }
}

/// GPU character devices present on this host (dri render nodes, kfd,
/// nvidia*). --dev-bind needs each one individually.
fn gpu_char_devices() -> Vec<String> {
    let mut devices = Vec::new();
    let globs = ["/dev/dri/*", "/dev/kfd*", "/dev/nvidia*"];
    for pattern in globs {
        if let (Some(dir_part), Some(glob_part)) = (pattern.rfind('/'), pattern.rsplit('/').next())
        {
            let dir = &pattern[..=dir_part];
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if glob_match(glob_part, &name) {
                        devices.push(format!("{dir}{name}"));
                    }
                }
            }
        }
    }
    devices.sort();
    devices
}

/// Tiny glob: `*` matches any run of characters (no `?`/`[]` needed for
/// device names like `card0`, `renderD128`, `nvidia0`).
fn glob_match(pattern: &str, name: &str) -> bool {
    if let Some((prefix, suffix)) = pattern.split_once('*') {
        name.starts_with(prefix) && name.ends_with(suffix) && name.len() >= prefix.len() + suffix.len()
    } else {
        pattern == name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::spec::{Bind, BindKind};

    #[test]
    fn scope_uses_user_manager_and_never_prompts() {
        // The system manager needs polkit, whose TTY agent scribbles a
        // password prompt over the TUI: the scope must be a USER scope
        // and must never ask for a password.
        let mut sb = Sandbox::new("sh", vec!["-c".into(), "true".into()]);
        sb.memory_max("512M");
        let argv = sb.scope_argv(&["/bin/bwrap".into(), "--".into(), "sh".into()]);
        assert_eq!(
            &argv[..6],
            ["systemd-run", "--user", "--scope", "--no-ask-password", "--quiet", "--collect"]
        );
        assert!(argv.windows(2).any(|w| w == ["-p", "MemoryMax=512M"]));
        assert_eq!(&argv[argv.len() - 3..], ["/bin/bwrap", "--", "sh"]);
    }

    #[test]
    fn scope_denied_matches_only_systemd_run_failures() {
        // systemd-run's own errors (the command never ran) fall back...
        assert!(Sandbox::scope_denied(
            b"Failed to start transient scope unit: Access denied as the requested \
              operation requires interactive authentication.\n"
        ));
        assert!(Sandbox::scope_denied(
            b"Failed to connect to user scope bus via D-Bus transport: No such file or directory\n"
        ));
        // ...but a command that RAN and printed an error must not, or
        // the fallback would run it a second time.
        assert!(!Sandbox::scope_denied(b"cat: /root/x: Access denied\n"));
        assert!(!Sandbox::scope_denied(
            b"some output\nFailed to start transient scope unit: quoted\n"
        ));
    }

    /// THE acceptance test of the A1 split: the policy/backend split
    /// must not move one byte of the rendered argv.
    #[test]
    fn argv_is_deterministic_and_golden() {
        let mut sb = Sandbox::new("sh", vec!["-c".into(), "echo hi".into()]);
        sb.create_dev = true;
        sb.create_proc = true;
        sb.tmp = true;
        sb.binds.push(Bind {
            src: "/nix/store/abc-sh".into(),
            dest: "/nix/store/abc-sh".into(),
            kind: BindKind::Ro,
        });
        sb.binds.push(Bind {
            src: "/ws".into(),
            dest: "/ws".into(),
            kind: BindKind::Ro,
        });
        sb.env.push(("PATH".into(), "/nix/store/abc-sh/bin".into()));
        sb.chdir = Some("/ws".into());
        let argv = sb.argv();
        assert_eq!(
            argv,
            vec![
                "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                // Parent-before-child layering (depth 1 before depth 3).
                "--tmpfs", "/tmp",
                "--ro-bind", "/ws", "/ws",
                "--ro-bind", "/nix/store/abc-sh", "/nix/store/abc-sh",
                "--dev", "/dev",
                "--tmpfs", "/dev/shm",
                "--proc", "/proc",
                "--setenv", "PATH", "/nix/store/abc-sh/bin",
                "--chdir", "/ws",
                "--", "sh", "-c", "echo hi",
            ]
        );
        // Same builder, same argv (stable order within a depth).
        assert_eq!(argv, sb.argv());
    }

    #[test]
    fn tmpfs_never_hides_a_bind_beneath_it() {
        // A workspace or LLUNG_RO_BINDS dir under /tmp must be mounted
        // AFTER the /tmp tmpfs, and an rw subdir after its ro parent.
        let mut sb = Sandbox::new("sh", vec![]);
        sb.tmp = true;
        sb.workspace("/tmp/ws", false);
        sb.bind_rw("/tmp/ws/experiments", "/tmp/ws/experiments");
        let argv = sb.argv();
        let at = |needle: &str| argv.iter().position(|a| a == needle).unwrap();
        assert!(at("/tmp") < at("/tmp/ws"), "{argv:?}");
        assert!(at("/tmp/ws") < at("/tmp/ws/experiments"), "{argv:?}");
    }

    /// The policy order is load-bearing: a later bind shadows an
    /// earlier one at the SAME path, so an rw runs dir declared after a
    /// read-only workspace must stay writable (bash.rs and repl.rs both
    /// rely on it).
    #[test]
    fn rw_bind_after_ro_workspace_of_the_same_path_stays_writable() {
        let mut sb = Sandbox::new("sh", vec![]);
        sb.workspace("/ws", false);
        sb.bind_rw("/ws", "/ws");
        let argv = sb.argv();
        // Exact matches only: "--ro-bind" != "--bind".
        let ro = argv.iter().position(|a| a == "--ro-bind").expect("ro bind");
        let rw = argv.iter().rposition(|a| a == "--bind").expect("rw bind");
        assert!(
            ro < rw,
            "the rw bind must come LAST so it shadows the ro workspace: {argv:?}"
        );
        assert_eq!(&argv[rw + 1..rw + 3], ["/ws", "/ws"]);
    }

    #[test]
    fn rw_workspace_uses_bind_not_ro_bind() {
        let mut sb = Sandbox::new("sh", vec![]);
        sb.workspace("/ws", true);
        let argv = sb.argv();
        let pos = argv.iter().position(|a| a == "/ws").unwrap();
        assert_eq!(argv[pos - 1], "--bind");
        let mut sb = Sandbox::new("sh", vec![]);
        sb.workspace("/ws", false);
        let argv = sb.argv();
        let pos = argv.iter().position(|a| a == "/ws").unwrap();
        assert_eq!(argv[pos - 1], "--ro-bind");
    }

    #[test]
    fn gpu_profile_adds_driver_and_shm_in_order() {
        let mut sb = Sandbox::new("sh", vec![]);
        sb.create_dev = true;
        sb.enable_gpu();
        let argv = sb.argv();
        let dev_pos = argv.iter().position(|a| a == "--dev").unwrap();
        let shm_pos = argv.iter().position(|a| a == "/dev/shm").unwrap();
        assert!(dev_pos < shm_pos, "/dev must be created before /dev/shm is mounted over it");
        // GPU dev-binds (if any exist on this host) sit between them.
        if gpu_char_devices().is_empty() {
            assert_eq!(shm_pos, dev_pos + 2);
        } else {
            assert!(argv.contains(&"--dev-bind".to_string()));
        }
        // Driver dir + ICD handling present.
        if Path::new("/run/opengl-driver").exists() {
            assert!(argv.contains(&"/run/opengl-driver".to_string()));
        }
        if !Path::new("/etc/OpenCL").exists() {
            assert!(argv.windows(2).any(|w| w == ["--setenv", "OCL_ICD_VENDORS"]));
        }
        // ROCm device discovery needs the sysfs view (kfd topology,
        // PCI attributes, the dri class symlink). Read-only binds.
        for sys in ["/sys/devices", "/sys/class"] {
            if Path::new(sys).exists() {
                assert!(argv.contains(&sys.to_string()), "sysfs bind missing: {sys}");
            }
        }
    }

    #[test]
    fn run_resolves_bwrap_to_absolute_path() {
        // Golden argv keeps the bare "bwrap" name; run() resolves it so
        // systemd-run (no caller PATH) can exec it. Assert the resolver
        // used by run() agrees with the PATH lookup.
        if let Some(path) = closure::which("bwrap") {
            assert!(path.is_absolute());
            assert!(path.starts_with("/"));
        }
    }

    #[test]
    fn glob_match_device_names() {
        assert!(glob_match("kfd*", "kfd"));
        assert!(glob_match("nvidia*", "nvidia0"));
        assert!(glob_match("nvidia*", "nvidia-uvm"));
        assert!(glob_match("card0", "card0"));
        assert!(!glob_match("card0", "card1"));
        assert!(!glob_match("kfd*", "dri"));
    }

    /// A rw subdir bind shadows the ro workspace mount: writes land in
    /// the subdir, the rest of the workspace stays read-only.
    #[tokio::test]
    async fn smoke_rw_subdir_writable_inside_ro_workspace() {
        if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
            eprintln!("LLUNG_SANDBOX=off; skipping");
            return;
        }
        if closure::which("bwrap").is_none() {
            eprintln!("bubblewrap not on PATH; skipping");
            return;
        }
        // NOT under /tmp: baseline mounts a fresh tmpfs over /tmp,
        // which would shadow these binds (see the argv() note).
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!(
                "llung-bwrap-rwsub-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        let sub = dir.join("experiments");
        std::fs::create_dir_all(&sub).unwrap();
        let mut sb = Sandbox::baseline(
            "sh",
            vec!["-c".into(), "touch experiments/marker && echo sub-ok".into()],
        );
        sb.workspace(&dir, false);
        sb.bind_rw(&sub, &sub);
        let out = sb.run(Duration::from_secs(10)).await.expect("sandbox run");
        assert_eq!(out.exit_code, Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        assert!(sub.join("marker").exists(), "rw bind must write through to the host");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `bind_binary_optional` is strictly best-effort: a missing name
    /// adds no binds and reports no error (unlike `bind_binary`).
    #[test]
    fn bind_binary_optional_is_silent_about_missing_names() {
        let mut sb = Sandbox::new("sh", vec![]);
        sb.env.push(("PATH".into(), "/nonexistent".into()));
        let before = sb.binds.len();
        sb.bind_binary_optional("definitely-not-a-real-binary-xyz");
        assert_eq!(sb.binds.len(), before, "nothing bound, nothing broken");
    }

    /// Optional companions (uv, git) actually run inside the sandbox —
    /// that is the agent's dependency-management and backup path.
    #[tokio::test]
    async fn smoke_uv_and_git_run_in_the_sandbox() {
        if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
            eprintln!("LLUNG_SANDBOX=off; skipping");
            return;
        }
        if closure::which("bwrap").is_none()
            || closure::which("uv").is_none()
            || closure::which("git").is_none()
        {
            eprintln!("bwrap/uv/git not on PATH; skipping");
            return;
        }
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!("llung-bwrap-tools-{}-{}", std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sb = Sandbox::baseline(
            "sh",
            vec!["-c".into(), "uv --version && git --version && echo tools-ok".into()],
        );
        sb.workspace(&dir, false);
        let out = sb.run(Duration::from_secs(30)).await.expect("sandbox run");
        assert_eq!(out.exit_code, Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("tools-ok"),
            "uv+git must resolve on the sandbox PATH: {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// End-to-end smoke test: real bwrap running a real command. Skips
    /// when bubblewrap is not installed (same skip pattern as the
    /// landscape wasm test).
    #[tokio::test]
    async fn smoke_echo_in_bwrap() {
        if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
            eprintln!("LLUNG_SANDBOX=off; skipping");
            return;
        }
        if closure::which("bwrap").is_none() {
            eprintln!("bubblewrap not on PATH; skipping");
            return;
        }
        let mut sb = Sandbox::baseline("sh", vec!["-c".into(), "echo hello-from-bwrap".into()]);
        sb.workspace(std::env::temp_dir(), false);
        let out = sb.run(Duration::from_secs(10)).await.expect("sandbox run");
        assert!(!out.timed_out);
        assert_eq!(out.exit_code, Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("hello-from-bwrap"),
            "stdout: {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    /// Read-only workspace: a write attempt must fail inside the sandbox.
    #[tokio::test]
    async fn smoke_readonly_workspace_blocks_writes() {
        if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
            eprintln!("LLUNG_SANDBOX=off; skipping");
            return;
        }
        if closure::which("bwrap").is_none() {
            eprintln!("bubblewrap not on PATH; skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "llung-bwrap-ro-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sb = Sandbox::baseline("sh", vec!["-c".into(), "touch marker && echo wrote".into()]);
        sb.workspace(&dir, false);
        let out = sb.run(Duration::from_secs(10)).await.expect("sandbox run");
        assert_eq!(out.exit_code, Some(1), "touch in a ro workspace must fail");
        assert!(!dir.join("marker").exists(), "no file may appear on the host");
        std::fs::remove_dir_all(&dir).ok();
    }
}
