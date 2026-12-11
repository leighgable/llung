// crates/agent/src/sandbox/closure.rs
//
// Minimal runtime resolution for the sandbox. On Nix hosts every dep is
// a store path; `nix-store -qR` gives its full closure, and bwrap ro-binds
// exactly those paths — the sandbox sees a hermetic, immutable toolchain
// and nothing else from the host. On non-Nix hosts (plain `cargo build`)
// there are no store paths to bind, so we degrade: ro-bind the standard
// host dirs (/usr /bin /lib /etc) and carry a warning in the output.
// On macOS the degraded runtime is the system tools the Seatbelt profile
// always allows, plus Homebrew's software directories and the Command
// Line Tools; interpreters found on PATH are bound individually.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The runtime the sandbox can actually provide.
#[derive(Debug, Clone)]
pub enum Runtime {
    /// Nix store closure binds + the PATH that resolves inside.
    Nix { store_paths: Vec<PathBuf>, bin_dirs: Vec<PathBuf> },
    /// Non-Nix host: wide read-only host binds, standard PATH.
    Fallback,
}

/// Binaries a sandboxed shell plausibly needs. Resolved from the
/// harness's PATH at run time — in the nix devshell these are all store
/// paths (bash, coreutils, gnugrep, findutils, gnused, gawk).
const RUNTIME_DEPS: &[&str] = &[
    "sh", "bash", "cat", "ls", "mkdir", "rm", "cp", "mv", "chmod", "head", "tail", "wc", "env",
    "true", "echo", "grep", "sed", "awk", "find", "sort", "uniq", "tr", "pwd", "xargs", "dirname",
];

/// Optional companions, bound BEST-EFFORT into every sandbox: present
/// on the host PATH -> their closure is ro-bound like the runtime
/// deps; absent -> silently skipped. Unlike [`RUNTIME_DEPS`], a missing
/// one must never flip the whole runtime into Fallback. `uv` lets the
/// agent maintain the python env itself (`uv lock` after a pyproject
/// edit); `git` can back experiments up to a repo someday.
pub const OPTIONAL_RUNTIME_DEPS: &[&str] = &["uv", "git"];

fn closure_cache() -> &'static Mutex<HashMap<PathBuf, Vec<PathBuf>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Vec<PathBuf>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The interpreter binaries REPL sessions run.
pub const INTERPRETERS: &[&str] =
    &["python3", "torch-python", "cad-python", "chibi-scheme", "futhark"];

/// Resolve a binary name: an interpreter in the saved interpreter
/// directories first, then any name on the PATH environment variable.
pub fn which(name: &str) -> Option<PathBuf> {
    let saved = if INTERPRETERS.contains(&name) {
        crate::settings::interpreter_dirs()
    } else {
        Vec::new()
    };
    which_in(name, &saved, std::env::var_os("PATH").as_deref())
}

/// The first `name` that is a file in `first`, then in the directories
/// of the PATH-style `path`.
fn which_in(name: &str, first: &[PathBuf], path: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    first
        .iter()
        .cloned()
        .chain(path.into_iter().flat_map(std::env::split_paths))
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// Full Nix store closure of a store path (cached per session).
/// Fails when `nix-store` is unavailable or the path is not in the store.
pub fn store_closure(path: &Path) -> Result<Vec<PathBuf>, String> {
    if let Some(cached) = closure_cache().lock().ok().and_then(|c| c.get(path).cloned()) {
        return Ok(cached);
    }
    let output = std::process::Command::new("nix-store")
        .arg("-qR")
        .arg(path)
        .output()
        .map_err(|e| format!("nix-store -qR failed to start: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "nix-store -qR {} failed: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let closure: Vec<PathBuf> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect();
    if let Ok(mut cache) = closure_cache().lock() {
        cache.insert(path.to_path_buf(), closure.clone());
    }
    Ok(closure)
}

/// Resolve the sandbox runtime. Every dep must resolve to a binary
/// inside /nix/store for the hermetic Nix profile; anything else →
/// `Runtime::Fallback` (callers bind host dirs and warn).
pub fn resolve_runtime() -> Runtime {
    let mut store_paths: Vec<PathBuf> = Vec::new();
    let mut bin_dirs: Vec<PathBuf> = Vec::new();
    for dep in RUNTIME_DEPS {
        let Some(binary) = which(dep) else {
            return Runtime::Fallback;
        };
        if !binary.starts_with("/nix/store") {
            return Runtime::Fallback;
        }
        if let Ok(closure) = store_closure(&binary) {
            store_paths.extend(closure);
        } else {
            return Runtime::Fallback;
        }
        if let Some(dir) = binary.parent() {
            if !bin_dirs.contains(&dir.to_path_buf()) {
                bin_dirs.push(dir.to_path_buf());
            }
        }
    }
    store_paths.sort();
    store_paths.dedup();
    Runtime::Nix { store_paths, bin_dirs }
}

/// Host directories bound read-only in Fallback mode (those that exist).
#[cfg(not(target_os = "macos"))]
pub fn fallback_host_binds() -> Vec<PathBuf> {
    ["/usr", "/bin", "/sbin", "/lib", "/lib64"]
        .iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect()
}

/// The Command Line Tools: the real `git`, `cc` and friends behind the
/// `/usr/bin` shims.
#[cfg(target_os = "macos")]
const COMMAND_LINE_TOOLS: &str = "/Library/Developer/CommandLineTools";

/// Host directories bound read-only in Fallback mode (those that
/// exist): Homebrew's software directories (not its `etc` and `var`)
/// and the Command Line Tools.
#[cfg(target_os = "macos")]
pub fn fallback_host_binds() -> Vec<PathBuf> {
    [
        "/opt/homebrew/Cellar",
        "/opt/homebrew/opt",
        "/opt/homebrew/lib",
        "/opt/homebrew/bin",
        "/opt/homebrew/share",
        "/opt/homebrew/Frameworks",
        COMMAND_LINE_TOOLS,
    ]
    .iter()
    .map(PathBuf::from)
    .filter(|p| p.exists())
    .collect()
}

/// The sandbox PATH in Fallback mode.
#[cfg(not(target_os = "macos"))]
pub fn fallback_path() -> String {
    "/usr/bin:/bin".into()
}

/// The sandbox PATH in Fallback mode. The Command Line Tools come
/// first when installed: the `/usr/bin` developer shims do not work
/// inside the sandbox.
#[cfg(target_os = "macos")]
pub fn fallback_path() -> String {
    let tools = Path::new(COMMAND_LINE_TOOLS).join("usr/bin");
    if tools.is_dir() {
        format!("{}:/usr/bin:/bin", tools.display())
    } else {
        "/usr/bin:/bin".into()
    }
}

/// Why the sandbox is in Fallback mode, for the tool output.
#[cfg(not(target_os = "macos"))]
pub fn fallback_warning() -> String {
    "non-Nix host: sandbox binds host /usr /bin /lib /etc read-only instead of a minimal store closure".into()
}

/// Why the sandbox is in Fallback mode, for the tool output.
#[cfg(target_os = "macos")]
pub fn fallback_warning() -> String {
    "non-Nix host: sandbox uses the host's system tools and Homebrew read-only instead of a pinned runtime".into()
}

/// True when `path` resolves into the Nix store.
pub fn in_nix_store(path: &Path) -> bool {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .starts_with("/nix/store")
}

/// Every path a symlinked file passes through: `path` itself, then
/// each symlink target in turn, ending at the real file. Paths are
/// returned as written in the links (relative targets are joined to
/// the resolved directory of the link).
pub fn symlink_chain(path: &Path) -> Vec<PathBuf> {
    let mut chain = vec![path.to_path_buf()];
    let mut current = path.to_path_buf();
    for _ in 0..32 {
        let Ok(target) = std::fs::read_link(&current) else {
            break;
        };
        let next = if target.is_absolute() {
            target
        } else {
            let parent = current.parent().unwrap_or(Path::new("/"));
            std::fs::canonicalize(parent)
                .unwrap_or_else(|_| parent.to_path_buf())
                .join(target)
        };
        chain.push(next.clone());
        current = next;
    }
    chain
}

/// The self-contained installation a binary belongs to, when its
/// layout is recognised: a Python venv or conda env (`<root>/bin/x`
/// with `pyvenv.cfg` or `conda-meta` in the root), or a framework
/// version (`X.framework/Versions/<v>`). `None` otherwise.
pub fn install_root(binary: &Path) -> Option<PathBuf> {
    let bin_dir = binary.parent()?;
    if bin_dir.file_name().is_some_and(|n| n == "bin") {
        let root = bin_dir.parent()?;
        if root.join("pyvenv.cfg").is_file() || root.join("conda-meta").is_dir() {
            return Some(root.to_path_buf());
        }
    }
    let components: Vec<_> = binary.components().collect();
    for (i, component) in components.iter().enumerate() {
        let is_framework = component.as_os_str().to_string_lossy().ends_with(".framework");
        let versioned = components.get(i + 1).is_some_and(|c| c.as_os_str() == "Versions");
        if is_framework && versioned && components.len() > i + 3 {
            return Some(components[..i + 3].iter().collect());
        }
    }
    None
}

/// Python venvs that provide one of the REPL interpreters `which`
/// finds.
#[cfg(target_os = "macos")]
pub fn interpreter_venvs() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for name in ["python3", "torch-python", "cad-python"] {
        let Some(root) = which(name).and_then(|path| install_root(&path)) else {
            continue;
        };
        if root.join("pyvenv.cfg").is_file() && !roots.contains(&root) {
            roots.push(root);
        }
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn which_finds_store_binaries_in_the_nix_devshell() {
        let sh = which("sh").expect("sh on PATH");
        // In the nix devshell this is a store path; on a bare non-nix
        // host the same assertion holds for the Fallback decision — the
        // test only requires resolution, not store membership.
        assert!(sh.is_absolute());
    }

    #[test]
    fn optional_runtime_deps_are_strictly_optional() {
        // Disjoint from the mandatory set: a missing RUNTIME_DEPS entry
        // degrades the whole sandbox to Fallback, which must never
        // happen over a nice-to-have.
        for name in OPTIONAL_RUNTIME_DEPS {
            assert!(
                !RUNTIME_DEPS.contains(name),
                "{name} must stay optional"
            );
        }
        // In the nix devShell both are present; the smoke test in
        // bwrap.rs verifies they run sandboxed.
        if which("uv").is_none() || which("git").is_none() {
            eprintln!("uv/git not on PATH; presence half of the assertion skipped");
        }
    }

    #[test]
    fn symlink_chain_follows_absolute_and_relative_links() {
        let dir = std::env::temp_dir().join(format!("llung-chain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("real/bin")).unwrap();
        std::fs::create_dir_all(dir.join("front/bin")).unwrap();
        let real = dir.join("real/bin/tool-1.0");
        std::fs::write(&real, "x").unwrap();
        // relative link next to the real file, absolute link elsewhere
        std::os::unix::fs::symlink("tool-1.0", dir.join("real/bin/tool")).unwrap();
        std::os::unix::fs::symlink(dir.join("real/bin/tool"), dir.join("front/bin/tool")).unwrap();

        let chain = symlink_chain(&dir.join("front/bin/tool"));
        assert_eq!(chain.len(), 3, "{chain:?}");
        assert_eq!(chain[0], dir.join("front/bin/tool"));
        assert_eq!(chain[1], dir.join("real/bin/tool"));
        assert_eq!(
            std::fs::canonicalize(&chain[2]).unwrap(),
            std::fs::canonicalize(&real).unwrap()
        );
        // A plain file is its own chain.
        assert_eq!(symlink_chain(&real), vec![real.clone()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_root_recognises_venvs_and_frameworks_only() {
        let dir = std::env::temp_dir().join(format!("llung-root-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("venv/bin")).unwrap();
        std::fs::write(dir.join("venv/pyvenv.cfg"), "home = /x\n").unwrap();
        std::fs::create_dir_all(dir.join("plain/bin")).unwrap();

        assert_eq!(install_root(&dir.join("venv/bin/python3")), Some(dir.join("venv")));
        // An ordinary prefix is not widened to its parent directory.
        assert_eq!(install_root(&dir.join("plain/bin/tool")), None);
        assert_eq!(
            install_root(Path::new("/L/Python.framework/Versions/3.14/bin/python3.14")),
            Some(PathBuf::from("/L/Python.framework/Versions/3.14"))
        );
        assert_eq!(install_root(Path::new("/L/Python.framework/Versions")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn which_searches_the_given_directories_before_the_path() {
        let root = std::env::temp_dir().join(format!("llung-which-{}", std::process::id()));
        let (first, on_path) = (root.join("first"), root.join("path"));
        for dir in [&first, &on_path] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(on_path.join("python3"), "").unwrap();
        std::fs::write(on_path.join("sh"), "").unwrap();
        let path = std::env::join_paths([&on_path]).unwrap();

        let dirs = vec![first.clone()];
        assert_eq!(which_in("python3", &dirs, Some(&path)), Some(on_path.join("python3")));
        std::fs::write(first.join("python3"), "").unwrap();
        assert_eq!(which_in("python3", &dirs, Some(&path)), Some(first.join("python3")));
        assert_eq!(which_in("sh", &dirs, Some(&path)), Some(on_path.join("sh")));
        assert_eq!(which_in("python3", &dirs, None), Some(first.join("python3")));
        assert_eq!(which_in("absent", &dirs, Some(&path)), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn which_missing_binary_returns_none() {
        assert!(which("definitely-not-a-real-binary-xyz").is_none());
    }

    #[test]
    fn store_closure_lists_the_path_itself_and_deps() {
        let Some(sh) = which("sh") else {
            eprintln!("no sh on PATH; skipping");
            return;
        };
        if !sh.starts_with("/nix/store") {
            eprintln!("sh is not a store path ({}); skipping", sh.display());
            return;
        }
        let closure = store_closure(&sh).expect("nix-store -qR");
        // The query was a file INSIDE a store path (e.g. .../bin/sh);
        // the closure lists store path roots, so assert on the root.
        let components: Vec<_> = sh.components().collect();
        let store_root: PathBuf = components.iter().take(4).collect();
        assert!(
            closure.contains(&store_root),
            "closure must include the containing store path {store_root:?}: {closure:?}"
        );
        // glibc must be in the closure of any dynamic binary.
        assert!(
            closure.iter().any(|p| p.to_string_lossy().contains("glibc")),
            "closure missing glibc: {closure:?}"
        );
    }

    #[test]
    fn store_closure_errors_cleanly_off_nix() {
        let tmp = std::env::temp_dir();
        // A non-store path must not produce a bogus closure.
        if !tmp.starts_with("/nix/store") {
            assert!(store_closure(&tmp).is_err());
        }
    }

    #[test]
    fn resolve_runtime_is_deterministic() {
        // Two calls hit the same cache path and agree on the variant.
        let a = resolve_runtime();
        let b = resolve_runtime();
        assert!(matches!(
            (&a, &b),
            (Runtime::Nix { .. }, Runtime::Nix { .. }) | (Runtime::Fallback, Runtime::Fallback)
        ));
    }
}
