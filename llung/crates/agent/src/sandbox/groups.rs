// crates/agent/src/sandbox/groups.rs
//
// Process-group supervision for the macOS backend. Every sandboxed child
// leads its own process group; this module keeps the registry of live
// groups, enforces their memory and process-count limits from a polling
// watchdog thread, kills groups, and removes what dead app instances
// left behind.
//
// The limits are soft: a group can exceed them for up to one poll
// interval before it is killed. A child that leaves its group (its own
// session or process group) is neither counted nor killed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

/// How often the watchdog samples every registered group.
const POLL: Duration = Duration::from_millis(100);

/// Process cap for one-shot runs.
pub(crate) const RUN_MAX_PROCS: usize = 64;
/// Process cap for long-lived REPL sessions.
pub(crate) const SESSION_MAX_PROCS: usize = 256;

/// Prefix of the per-sandbox temp directories and their record files.
const TMP_PREFIX: &str = "llung-sbx-";
/// Suffix of the record file written next to a temp directory.
const RECORD_SUFFIX: &str = ".group";

/// `sys/proc_info.h`: list the pids owned by one uid.
const PROC_UID_ONLY: u32 = 4;
/// `sys/proc.h`: zombie process status.
const SZOMB: u32 = 5;

/// Soft limits for one group; `None` means unlimited.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Limits {
    /// Summed physical footprint of the group, in bytes.
    pub memory: Option<u64>,
    /// Number of live processes in the group.
    pub max_procs: Option<usize>,
}

/// One registered sandbox process group.
pub(crate) struct Group {
    pgid: i32,
    limits: Limits,
    /// The sandbox's private temp directory, removed on release.
    tmp: Option<PathBuf>,
    /// Sessions are released by the watchdog once their leader has
    /// exited; one-shot runs are released by their caller.
    session: bool,
    killed: OnceLock<String>,
}

impl Group {
    /// Why the watchdog killed this group, if it did.
    pub(crate) fn killed(&self) -> Option<String> {
        self.killed.get().cloned()
    }
}

fn registry() -> &'static Mutex<HashMap<i32, Arc<Group>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<i32, Arc<Group>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register the group led by `pgid` and start supervising it.
pub(crate) fn register(pgid: i32, limits: Limits, tmp: Option<PathBuf>, session: bool) -> Arc<Group> {
    if let Some(dir) = &tmp {
        write_record(dir, pgid);
    }
    let group = Arc::new(Group {
        pgid,
        limits,
        tmp,
        session,
        killed: OnceLock::new(),
    });
    registry().lock().unwrap().insert(pgid, group.clone());
    ensure_watchdog();
    group
}

/// Stop supervising `pgid` and remove its temp directory. Does not
/// kill anything.
pub(crate) fn release(pgid: i32) {
    let group = registry().lock().unwrap().remove(&pgid);
    if let Some(dir) = group.as_ref().and_then(|g| g.tmp.as_ref()) {
        remove_tmp(dir);
    }
}

/// Kill and release every registered group. Blocking.
pub(crate) fn shutdown() {
    let pgids: Vec<i32> = registry().lock().unwrap().keys().copied().collect();
    for pgid in pgids {
        kill_group(pgid);
        release(pgid);
    }
}

fn ensure_watchdog() {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("llung-sandbox-watchdog".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(POLL);
                    let groups: Vec<Arc<Group>> = registry().lock().unwrap().values().cloned().collect();
                    for group in groups {
                        check(&group);
                    }
                }
            });
    });
}

/// One watchdog pass over one group.
fn check(group: &Group) {
    if group.session && !is_live(group.pgid) {
        // The leader is gone: whatever it left in the group goes too.
        kill_group(group.pgid);
        release(group.pgid);
        return;
    }
    if group.killed.get().is_some() {
        return;
    }
    let pids = live_pids(group.pgid);
    if let Some(max) = group.limits.max_procs
        && pids.len() > max
    {
        let _ = group.killed.set(format!("process limit {max} exceeded"));
        kill_group(group.pgid);
        return;
    }
    if let Some(max) = group.limits.memory
        && pids.iter().map(|pid| footprint(*pid)).sum::<u64>() > max
    {
        let _ = group.killed.set(format!("memory limit {}M exceeded", max >> 20));
        kill_group(group.pgid);
    }
}

/// Kill every process in the group led by `pgid`. Blocking, bounded to
/// about four seconds. The group is stopped first and killed once its
/// size is stable, because a group that keeps forking outruns SIGKILL
/// alone.
pub(crate) fn kill_group(pgid: i32) {
    // SAFETY: getpgrp(2) has no preconditions.
    if pgid <= 1 || pgid == unsafe { libc::getpgrp() } {
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    let (mut previous, mut stable) = (usize::MAX, 0);
    loop {
        // SAFETY: kill(2) on a group this module was handed.
        if unsafe { libc::kill(-pgid, libc::SIGSTOP) } != 0 {
            return; // no such group
        }
        std::thread::sleep(Duration::from_millis(10));
        let count = live_pids(pgid).len();
        if count == 0 {
            break;
        }
        if count == previous {
            stable += 1;
            if stable >= 3 {
                break;
            }
        } else {
            stable = 0;
        }
        previous = count;
        if Instant::now() > deadline {
            break;
        }
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        // SAFETY: as above.
        if unsafe { libc::kill(-pgid, libc::SIGKILL) } != 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
        if live_pids(pgid).is_empty() || Instant::now() > deadline {
            return;
        }
    }
}

/// Members of the group that are running or stopped (not zombies).
pub(crate) fn live_pids(pgid: i32) -> Vec<i32> {
    let mut pids = group_pids(pgid);
    pids.retain(|pid| is_live(*pid));
    pids
}

fn group_pids(pgid: i32) -> Vec<i32> {
    let mut buf = vec![0i32; 4096];
    loop {
        let bytes = (buf.len() * std::mem::size_of::<i32>()) as libc::c_int;
        // SAFETY: the buffer is `bytes` long and outlives the call.
        let n = unsafe { libc::proc_listpgrppids(pgid, buf.as_mut_ptr().cast(), bytes) };
        if n <= 0 {
            return Vec::new();
        }
        if (n as usize) < buf.len() {
            buf.truncate(n as usize);
            buf.retain(|pid| *pid > 0);
            return buf;
        }
        buf = vec![0i32; buf.len() * 4];
    }
}

fn bsd_info(pid: i32) -> Option<libc::proc_bsdinfo> {
    // SAFETY: zeroed is a valid proc_bsdinfo; the kernel fills at most
    // `size` bytes of it.
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let n = unsafe {
        libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, (&mut info as *mut libc::proc_bsdinfo).cast(), size)
    };
    (n == size).then_some(info)
}

/// True for a process that exists and is not a zombie.
fn is_live(pid: i32) -> bool {
    bsd_info(pid).is_some_and(|info| info.pbi_status != SZOMB)
}

/// When `pid` started, as (seconds, microseconds).
fn start_time(pid: i32) -> Option<(u64, u64)> {
    bsd_info(pid).map(|info| (info.pbi_start_tvsec, info.pbi_start_tvusec))
}

/// Physical memory footprint of one process, in bytes (0 if it is gone).
fn footprint(pid: i32) -> u64 {
    // SAFETY: zeroed is a valid rusage_info_v4; the flavor matches the
    // buffer type.
    let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, (&mut usage as *mut libc::rusage_info_v4).cast())
    };
    if rc == 0 { usage.ri_phys_footprint } else { 0 }
}

/// The `RLIMIT_NPROC` value for a new sandbox child. The limit is
/// per-user on macOS, so this is the user's current process count plus
/// a margin, kept below the per-user maximum. `None` if either number
/// cannot be read.
pub(crate) fn nproc_backstop() -> Option<u64> {
    const MARGIN: u64 = 2048;
    const HEADROOM: u64 = 1024;
    // SAFETY: a null buffer of size 0 asks only for the byte count.
    let bytes = unsafe { libc::proc_listpids(PROC_UID_ONLY, libc::getuid(), std::ptr::null_mut(), 0) };
    if bytes <= 0 {
        return None;
    }
    let current = bytes as u64 / std::mem::size_of::<i32>() as u64;
    let mut max: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated; `max` is `len` bytes long.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.maxprocperuid".as_ptr(),
            (&mut max as *mut libc::c_int).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || max <= 0 {
        return None;
    }
    Some((current + MARGIN).min((max as u64).saturating_sub(HEADROOM)))
}

/// Create a private (0700) temp directory for one sandbox and return
/// its canonical path. The name carries this process's pid and start
/// time so a later instance can tell whose it was.
pub(crate) fn create_tmp() -> Result<PathBuf, String> {
    use std::os::unix::fs::DirBuilderExt;
    let me = std::process::id() as i32;
    let started = start_time(me).map(|(secs, _)| secs).unwrap_or(0);
    let nonce: u64 = {
        use rand::Rng;
        let mut rng = rand::rand_core::UnwrapErr(rand::rngs::SysRng);
        rng.next_u64()
    };
    let dir = std::env::temp_dir().join(format!("{TMP_PREFIX}{me}-{started}-{nonce:016x}"));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&dir)
        .map_err(|e| format!("sandbox: cannot create temp directory {}: {e}", dir.display()))?;
    std::fs::canonicalize(&dir).map_err(|e| format!("sandbox: cannot resolve {}: {e}", dir.display()))
}

fn record_path(tmp: &Path) -> PathBuf {
    let mut name = tmp.as_os_str().to_os_string();
    name.push(RECORD_SUFFIX);
    PathBuf::from(name)
}

/// Record the group's leader and its start time next to the temp
/// directory (outside it: the sandbox can write inside).
fn write_record(tmp: &Path, pgid: i32) {
    if let Some((secs, usecs)) = start_time(pgid) {
        let _ = std::fs::write(record_path(tmp), format!("{pgid} {secs} {usecs}\n"));
    }
}

/// Remove a sandbox temp directory and its record file.
pub(crate) fn remove_tmp(tmp: &Path) {
    let _ = std::fs::remove_dir_all(tmp);
    let _ = std::fs::remove_file(record_path(tmp));
}

/// Remove temp directories left by app instances that no longer run,
/// and kill their recorded groups whose leader is still the same
/// process. Runs once per process; later calls do nothing.
pub(crate) fn sweep_stale() {
    static SWEEP: Once = Once::new();
    SWEEP.call_once(|| sweep_dir(&std::env::temp_dir()));
}

fn sweep_dir(base: &Path) {
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    let me = std::process::id() as i32;
    let registered: Vec<PathBuf> = registry()
        .lock()
        .unwrap()
        .values()
        .filter_map(|g| g.tmp.clone())
        .collect();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(TMP_PREFIX) else {
            continue;
        };
        let mut parts = rest.split('-');
        let (Some(pid), Some(started)) = (
            parts.next().and_then(|p| p.parse::<i32>().ok()),
            parts.next().and_then(|s| s.parse::<u64>().ok()),
        ) else {
            continue;
        };
        let owner_alive = start_time(pid).is_some_and(|(secs, _)| secs == started);
        if owner_alive && pid != me {
            continue;
        }
        let path = entry.path();
        if pid == me && registered.iter().any(|tmp| path.starts_with(tmp) || record_path(tmp) == path) {
            continue;
        }
        if name.ends_with(RECORD_SUFFIX) {
            if let Some((pgid, secs, usecs)) = read_record(&path)
                && start_time(pgid) == Some((secs, usecs))
            {
                kill_group(pgid);
            }
            let _ = std::fs::remove_file(&path);
        } else {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

fn read_record(path: &Path) -> Option<(i32, u64, u64)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut fields = text.split_whitespace();
    Some((fields.next()?.parse().ok()?, fields.next()?.parse().ok()?, fields.next()?.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};

    fn spawn_group(script: &str) -> std::process::Child {
        Command::new("/bin/sh")
            .args(["-c", script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .expect("spawn /bin/sh")
    }

    fn wait_until(mut done: impl FnMut() -> bool, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        while Instant::now() < deadline {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        done()
    }

    #[test]
    fn kill_group_takes_the_leader_and_its_children_without_reaping() {
        let mut child = spawn_group("/bin/sleep 60 & /bin/sleep 60 & wait");
        let pgid = child.id() as i32;
        assert!(wait_until(|| live_pids(pgid).len() == 3, Duration::from_secs(5)));
        let start = Instant::now();
        kill_group(pgid);
        assert!(start.elapsed() < Duration::from_secs(1), "took {:?}", start.elapsed());
        // The leader is an unreaped zombie here; it must not count.
        assert!(live_pids(pgid).is_empty());
        let _ = child.wait();
    }

    #[test]
    fn kill_group_ignores_a_group_that_does_not_exist() {
        let mut child = spawn_group("true");
        let pgid = child.id() as i32;
        let _ = child.wait();
        let start = Instant::now();
        kill_group(pgid);
        assert!(start.elapsed() < Duration::from_millis(200));
    }

    #[test]
    fn watchdog_kills_a_group_over_its_process_limit() {
        let mut child = spawn_group("i=0; while [ $i -lt 40 ]; do /bin/sleep 60 & i=$((i+1)); done; wait");
        let pgid = child.id() as i32;
        let group = register(pgid, Limits { memory: None, max_procs: Some(8) }, None, false);
        let status = child.wait().expect("wait");
        assert!(!status.success());
        assert_eq!(group.killed().as_deref(), Some("process limit 8 exceeded"));
        assert!(wait_until(|| live_pids(pgid).is_empty(), Duration::from_secs(5)));
        release(pgid);
    }

    #[test]
    fn watchdog_kills_a_group_over_its_memory_limit() {
        // 200 MB of touched memory, summed over two processes.
        let hog = "/usr/bin/perl -e '$x = \"x\" x (100 << 20); sleep 60'";
        let mut child = spawn_group(&format!("{hog} & {hog} & wait"));
        let pgid = child.id() as i32;
        let group = register(pgid, Limits { memory: Some(64 << 20), max_procs: None }, None, false);
        let _ = child.wait();
        assert_eq!(group.killed().as_deref(), Some("memory limit 64M exceeded"));
        assert!(wait_until(|| live_pids(pgid).is_empty(), Duration::from_secs(5)));
        release(pgid);
    }

    #[test]
    fn a_session_is_released_and_cleaned_up_when_its_leader_exits() {
        let tmp = create_tmp().expect("tmp");
        let mut child = spawn_group("/bin/sleep 60 & exit 0");
        let pgid = child.id() as i32;
        register(pgid, Limits::default(), Some(tmp.clone()), true);
        assert!(record_path(&tmp).exists());
        let _ = child.wait();
        assert!(wait_until(|| !tmp.exists() && !record_path(&tmp).exists(), Duration::from_secs(5)));
        assert!(!registry().lock().unwrap().contains_key(&pgid));
        // The background sleeper the leader left behind is gone too.
        assert!(wait_until(|| live_pids(pgid).is_empty(), Duration::from_secs(5)));
    }

    #[test]
    fn sweep_removes_what_a_dead_instance_left_and_kills_its_group() {
        let base = create_tmp().expect("scratch base");
        // A pid that is certainly not a running llung: pid 1 with a
        // start time that cannot match.
        let stale_dir = base.join(format!("{TMP_PREFIX}1-1-00000000deadbeef"));
        std::fs::create_dir(&stale_dir).unwrap();
        let mut orphan = spawn_group("/bin/sleep 60");
        let pgid = orphan.id() as i32;
        write_record(&stale_dir, pgid);
        // A directory owned by a live process that is not us is kept.
        let parent = unsafe { libc::getppid() };
        let parent_started = start_time(parent).expect("parent start time").0;
        let foreign = base.join(format!("{TMP_PREFIX}{parent}-{parent_started}-0000000000000001"));
        std::fs::create_dir(&foreign).unwrap();

        sweep_dir(&base);

        assert!(!stale_dir.exists());
        assert!(!record_path(&stale_dir).exists());
        assert!(foreign.exists());
        assert!(wait_until(|| live_pids(pgid).is_empty(), Duration::from_secs(5)));
        let _ = orphan.wait();
        remove_tmp(&base);
    }

    #[test]
    fn sweep_does_not_kill_a_recorded_pid_that_was_reused() {
        let base = create_tmp().expect("scratch base");
        let stale_dir = base.join(format!("{TMP_PREFIX}1-1-00000000feedface"));
        std::fs::create_dir(&stale_dir).unwrap();
        let mut bystander = spawn_group("/bin/sleep 60");
        let pgid = bystander.id() as i32;
        // Same pid, different start time: not the recorded process.
        std::fs::write(record_path(&stale_dir), format!("{pgid} 1 1\n")).unwrap();

        sweep_dir(&base);

        assert_eq!(live_pids(pgid), vec![pgid]);
        kill_group(pgid);
        let _ = bystander.wait();
        remove_tmp(&base);
    }

    #[test]
    fn nproc_backstop_sits_above_the_current_count_and_below_the_maximum() {
        let limit = nproc_backstop().expect("readable on macOS");
        assert!(limit > 100, "{limit}");
        assert!(limit < 1_000_000, "{limit}");
    }
}
