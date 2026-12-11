// crates/agent/src/sandbox/spec.rs
//
// The sandbox POLICY (plan A1): what a child may touch — read-only
// paths, writable paths, the workspace, env, a fresh /tmp, GPU access,
// a memory cap, no network — and what it runs. Platform-neutral.
//
// The backends render it:
//   bwrap.rs     (Linux)  policy -> bubblewrap argv (+ systemd scope)
//   seatbelt.rs  (macOS)  policy -> SBPL profile + sandbox-exec argv
// A new OS is a new backend, never a new caller: `bash.rs`, `repl.rs`
// and `pdf.rs` only build a policy.
//
// Bind ORDER is part of the policy, not a rendering artifact: bwrap
// applies mounts in argv order and a later bind shadows an earlier one
// at the same path (a rw subdir inside a ro workspace, the runs dir
// inside the workspace, a tmpfs over a bind). `binds` therefore keeps
// insertion order, and backends must preserve it — bwrap stable-sorts
// by destination depth, which keeps same-depth entries in policy order.

use crate::sandbox::closure;
use std::path::{Path, PathBuf};

/// Whether a bound path is readable only, or writable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindKind {
    Ro,
    Rw,
}

/// One path the child may see: `src` on the host, visible at `dest`.
///
/// `src != dest` (a remap) is a **bwrap-only** capability: Seatbelt
/// filters paths, it cannot mount. Backends that cannot remap must
/// refuse such a policy instead of silently exposing the wrong path —
/// see [`Sandbox::remapped_binds`].
#[derive(Debug, Clone)]
pub(crate) struct Bind {
    pub src: PathBuf,
    pub dest: PathBuf,
    pub kind: BindKind,
}

/// A sandbox policy: bind intents, env, chdir, resource limits.
/// Build with [`Sandbox::baseline`], tweak, then hand it to a backend
/// (`run` / `spawn_piped`).
pub struct Sandbox {
    pub(crate) program: String,
    pub(crate) program_args: Vec<String>,
    /// Ordered bind intents (see the module note on ordering).
    pub(crate) binds: Vec<Bind>,
    pub(crate) env: Vec<(String, String)>,
    pub(crate) chdir: Option<PathBuf>,
    /// The workspace path, if one was declared (also `chdir` and
    /// `$LLUNG_WORKSPACE`). Its writability lives in `binds`.
    pub(crate) workspace: Option<PathBuf>,
    /// A fresh, empty temp area for the child: bwrap mounts a tmpfs on
    /// `/tmp`, Seatbelt points `TMPDIR`/`HOME` at a private directory.
    pub(crate) tmp: bool,
    /// GPU access. What that means is up to the backend: device nodes
    /// and driver binds on Linux; the Seatbelt backend refuses it.
    pub(crate) gpu: bool,
    /// systemd-style memory limit ("512M"). Enforcement is the
    /// backend's: a systemd scope or RLIMIT_AS on Linux, a polling
    /// footprint watchdog on macOS.
    pub(crate) memory_max: Option<String>,
    /// Always false for now: sandboxes have no network (bwrap
    /// `--unshare-all`, Seatbelt `(deny network*)`). Kept in the policy
    /// so a future backend cannot forget it — no backend reads it yet
    /// because none may offer a network.
    #[allow(dead_code)]
    pub(crate) network: bool,
    /// Degraded-mode warning (non-Nix host), echoed into the tool output.
    pub(crate) degraded: Option<String>,
    // ── bwrap-only concepts. The Seatbelt backend ignores them (macOS
    // has no /dev or /proc to create). ──
    pub(crate) create_dev: bool,
    pub(crate) create_proc: bool,
}

impl Sandbox {
    /// Bare policy with nothing bound. For argv golden tests; real
    /// callers start from [`Sandbox::baseline`].
    pub fn new(program: impl Into<String>, program_args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            program_args,
            binds: Vec::new(),
            env: Vec::new(),
            chdir: None,
            workspace: None,
            tmp: false,
            gpu: false,
            memory_max: None,
            network: false,
            degraded: None,
            create_dev: false,
            create_proc: false,
        }
    }

    /// Standard policy: minimal /dev (with /dev/shm tmpfs), /proc,
    /// tmpfs /tmp, and the runtime toolchain — either the Nix store
    /// closure (hermetic) or wide read-only host binds (degraded, with
    /// a warning carried into the output).
    pub fn baseline(program: impl Into<String>, program_args: Vec<String>) -> Self {
        let mut sb = Self::new(program, program_args);
        sb.create_dev = true;
        sb.create_proc = true;
        sb.tmp = true;
        sb.env.push(("HOME".into(), "/tmp".into()));
        sb.env.push(("TMPDIR".into(), "/tmp".into()));
        sb.env.push(("LANG".into(), "C".into()));
        match closure::resolve_runtime() {
            closure::Runtime::Nix {
                store_paths,
                bin_dirs,
            } => {
                for path in store_paths {
                    sb.bind_ro(path.clone(), path);
                }
                let path_env = bin_dirs
                    .iter()
                    .map(|d| d.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(":");
                sb.env.push(("PATH".into(), path_env));
            }
            closure::Runtime::Fallback => {
                sb.degraded = Some(closure::fallback_warning());
                for dir in closure::fallback_host_binds() {
                    sb.bind_ro(dir.clone(), dir);
                }
                sb.env.push(("PATH".into(), closure::fallback_path()));
                // An interpreter venv stays read-only even inside a
                // writable workspace.
                #[cfg(target_os = "macos")]
                for venv in closure::interpreter_venvs() {
                    sb.bind_ro(venv.clone(), venv);
                }
            }
        }
        // Nice-to-have companions (uv, git — see closure.rs): bound
        // best-effort when present on the host PATH, skipped silently
        // when not; never a reason to degrade the runtime.
        for dep in closure::OPTIONAL_RUNTIME_DEPS {
            sb.bind_binary_optional(dep);
        }
        sb
    }

    pub fn bind_ro(&mut self, src: impl Into<PathBuf>, dest: impl Into<PathBuf>) -> &mut Self {
        self.binds.push(Bind {
            src: src.into(),
            dest: dest.into(),
            kind: BindKind::Ro,
        });
        self
    }

    /// Read-write bind (e.g. `experiments/` inside the otherwise ro
    /// workspace mount — a later bind of a subpath shadows the earlier
    /// ro parent, same as the tmpfs-over-bind note in `bwrap::argv`).
    pub fn bind_rw(&mut self, src: impl Into<PathBuf>, dest: impl Into<PathBuf>) -> &mut Self {
        self.binds.push(Bind {
            src: src.into(),
            dest: dest.into(),
            kind: BindKind::Rw,
        });
        self
    }

    /// Mount the workspace. `writable = false` (the default for the
    /// bash tool) makes it read-only: destructive commands fail instead
    /// of being rolled back later.
    pub fn workspace(&mut self, path: impl Into<PathBuf>, writable: bool) -> &mut Self {
        let path = path.into();
        self.binds.push(Bind {
            src: path.clone(),
            dest: path.clone(),
            kind: if writable { BindKind::Rw } else { BindKind::Ro },
        });
        self.env
            .push(("LLUNG_WORKSPACE".into(), path.to_string_lossy().into_owned()));
        self.chdir = Some(path.clone());
        self.workspace = Some(path);
        self
    }

    pub fn setenv(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.env.push((key.into(), value.into()));
        self
    }

    pub fn memory_max(&mut self, limit: impl Into<String>) -> &mut Self {
        self.memory_max = Some(limit.into());
        self
    }

    /// Bind a binary from the host PATH by name: its full Nix store
    /// closure is mounted read-only and its directory appended to the
    /// sandbox PATH (the closure resolution lives in `closure.rs`).
    pub fn bind_binary(&mut self, name: &str) -> Result<(), String> {
        let path = closure::which(name)
            .ok_or_else(|| format!("'{name}' not found on PATH (is it in the flake devShell?)"))?;
        self.bind_binary_at(&path)
    }

    /// [`Self::bind_binary`] for an explicit path (a Nix store binary
    /// named by an env override rather than found on PATH). On macOS a
    /// binary outside the Nix store is bound as a host binary instead.
    pub fn bind_binary_at(&mut self, path: &Path) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        if !closure::in_nix_store(path) {
            self.bind_host_binary(path);
            return Ok(());
        }
        let path = path.to_path_buf();
        for store_path in closure::store_closure(&path)? {
            self.bind_ro(store_path.clone(), store_path);
        }
        if let Some(dir) = path.parent() {
            self.add_path_dir(dir);
        }
        Ok(())
    }

    /// Best-effort variant of [`bind_binary`]: a missing binary (or a
    /// non-store one on a degraded host) is SKIPPED silently, so these
    /// are strictly nice-to-haves — see `closure::OPTIONAL_RUNTIME_DEPS`.
    pub fn bind_binary_optional(&mut self, name: &str) {
        let Some(path) = closure::which(name) else {
            return;
        };
        // Symlinked profile entries (/run/current-system/sw/bin/git,
        // ~/.nix-profile/bin/...) are not store paths themselves —
        // canonicalize to the real target before asking for its
        // closure. The resolved parent's bin dir goes on the PATH.
        let path = std::fs::canonicalize(&path).unwrap_or(path);
        let Ok(paths) = closure::store_closure(&path) else {
            return;
        };
        for p in paths {
            self.bind_ro(p.clone(), p);
        }
        if let Some(dir) = path.parent() {
            self.add_path_dir(dir);
        }
    }

    /// Bind a binary that is not in the Nix store: every file its
    /// symlink chain passes through, widened to the whole installation
    /// where `closure::install_root` recognises one. Its directory goes
    /// FIRST on the sandbox PATH, ahead of same-named system binaries.
    #[cfg(target_os = "macos")]
    fn bind_host_binary(&mut self, path: &Path) {
        for hop in closure::symlink_chain(path) {
            let bound = closure::install_root(&hop).unwrap_or(hop);
            self.bind_ro(bound.clone(), bound);
        }
        if let Some(dir) = path.parent() {
            let dir = dir.to_string_lossy().into_owned();
            if let Some(entry) = self.env.iter_mut().find(|(k, _)| k == "PATH") {
                let rest: Vec<&str> = entry.1.split(':').filter(|d| *d != dir).collect();
                entry.1 = std::iter::once(dir.as_str()).chain(rest).collect::<Vec<_>>().join(":");
            }
        }
    }

    /// Append a directory to the sandbox PATH env (deduped). Assumes
    /// `baseline()` ran (PATH env entry exists).
    pub fn add_path_dir(&mut self, dir: &Path) {
        let dir = dir.to_string_lossy().into_owned();
        if let Some(entry) = self.env.iter_mut().find(|(k, _)| k == "PATH") {
            if !entry.1.split(':').any(|d| d == dir) {
                entry.1.push(':');
                entry.1.push_str(&dir);
            }
        }
    }

    /// GPU access for the `gpu:*` effects. The policy only records the
    /// request; what it costs is platform-specific:
    ///
    /// * Linux: OpenCL/GL driver dirs, GPU char devices, /dev/shm and
    ///   the sysfs view ROCm/HIP needs for device discovery (below).
    /// * macOS: the Seatbelt backend refuses a GPU policy.
    pub fn enable_gpu(&mut self) -> &mut Self {
        self.gpu = true;
        #[cfg(target_os = "linux")]
        self.gpu_linux_binds();
        self
    }

    /// GPU profile for Phase 4's `gpu:*` effects on Linux: OpenCL/GL
    /// driver dirs, GPU char devices (dev-bind so ioctls work),
    /// /dev/shm. The char devices and /dev/shm are rendered by
    /// `bwrap::argv` (they are not path binds); the driver and sysfs
    /// directories are read-only binds, added here so they keep their
    /// place in the policy order.
    #[cfg(target_os = "linux")]
    fn gpu_linux_binds(&mut self) {
        if Path::new("/run/opengl-driver").exists() {
            self.bind_ro("/run/opengl-driver", "/run/opengl-driver");
        }
        if Path::new("/etc/OpenCL").exists() {
            self.bind_ro("/etc/OpenCL", "/etc/OpenCL");
        } else {
            // NixOS keeps ICD files under the driver dir.
            self.env.push((
                "OCL_ICD_VENDORS".into(),
                "/run/opengl-driver/etc/OpenCL/vendors".into(),
            ));
        }
        // ROCm/HIP userspace (ROCr + libdrm amdgpu) enumerates devices
        // through sysfs: the kfd topology, PCI device attributes, and
        // the /sys/class/dri symlink mapping the render node to its PCI
        // address (amdgpu_get_auth walks it). Without these, GPU
        // discovery silently yields zero devices. Read-only: sysfs is
        // kernel-generated and the driver never writes it.
        for sys in ["/sys/devices", "/sys/bus/pci", "/sys/class", "/sys/dev"] {
            let path = PathBuf::from(sys);
            if path.exists() {
                self.bind_ro(path.clone(), path);
            }
        }
    }

    /// Binds whose destination differs from their source. Only bwrap
    /// can express these; the Seatbelt backend refuses such a policy.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    pub(crate) fn remapped_binds(&self) -> Vec<&Bind> {
        self.binds.iter().filter(|b| b.src != b.dest).collect()
    }
}
