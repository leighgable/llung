// crates/agent/src/tools/host/read.rs
//
// In-process file reader: one call returns a NUMBERED line range of a
// text file, so an agent can study a whole file in 1-3 calls instead of
// paging through it with dozens of `sed -n 'A,Bp'` bash calls (which is
// what burns the per-turn tool budget and sends agents into re-read
// loops). Same `ignore`/scope discipline as glob/grep; no external
// processes.

use serde::Deserialize;
use std::io::Read as _;
use std::path::PathBuf;

/// Caps keep a huge file (or a runaway offset) from blowing up the
/// model's context. 300 lines is ~1.5x a chat panel and ~1/5 of a
/// typical source file; the truncation footer tells the model exactly
/// which offset continues the file. The byte cap binds on minified or
/// generated files where the line count alone would still flood the
/// history (a 23 KB result × dozens of reads is what pushed a research
/// topic to 269% of its context budget, 2026-12-28).
const MAX_LINES: usize = 300;
const MAX_LINE_BYTES: usize = 2 * 1024;
const MAX_OUTPUT_BYTES: usize = 64 * 1024;

#[derive(Deserialize)]
struct ReadArgs {
    /// File to read (relative paths resolve against the workspace).
    path: String,
    /// First line to show, 1-based. Default 1.
    #[serde(default)]
    offset: Option<usize>,
    /// How many lines at most. Default 300 (the cap); pass fewer for
    /// a quick peek — it is always cheaper than a bash sed.
    #[serde(default)]
    limit: Option<usize>,
}

/// Operator-side read (unconfined).
pub fn run(arguments_json: &str) -> Result<String, String> {
    run_in(arguments_json, None)
}

/// `scope`: `Some(places)` for AGENT calls — same rule as grep/glob:
/// the target must be under a readable root.
pub fn run_in(
    arguments_json: &str,
    scope: Option<&crate::places::Places>,
) -> Result<String, String> {
    let args: ReadArgs = serde_json::from_str(arguments_json)
        .map_err(|e| format!("read: arguments must be JSON with a 'path' string: {e}"))?;
    let offset = args.offset.unwrap_or(1).max(1);

    let path: PathBuf = match scope {
        Some(places) => places.readable(&args.path).map_err(|e| format!("read: {e}"))?,
        None => {
            let expanded = shellexpand::tilde(&args.path).to_string();
            std::path::absolute(PathBuf::from(expanded.as_ref() as &str))
                .map_err(|e| format!("read: bad path '{}': {e}", args.path))?
        }
    };
    if !path.is_file() {
        return Err(format!(
            "read: '{}' is not a file (glob to locate files, grep to search contents)",
            path.display()
        ));
    }

    let mut file = std::fs::File::open(&path)
        .map_err(|e| format!("read: cannot open '{}': {e}", path.display()))?;
    // Binary sniff: a NUL in the first 8 KiB means this is not text to
    // page through (images, checkpoints, wasm) — say so in one line.
    let mut sniff = [0u8; 8192];
    let n = file.read(&mut sniff).unwrap_or(0);
    if sniff[..n].contains(&0) {
        let size = path.metadata().map(|m| m.len()).unwrap_or(0);
        return Err(format!(
            "read: '{}' looks binary ({} bytes); use bash (file/xxd) or a domain tool instead",
            path.display(),
            size
        ));
    }
    let mut contents = String::from_utf8_lossy(&sniff[..n]).into_owned();
    file.read_to_string(&mut contents)
        .map_err(|e| format!("read: cannot read '{}': {e}", path.display()))?;

    let lines: Vec<&str> = contents.lines().collect();
    let total = lines.len();
    let limit = args.limit.unwrap_or(MAX_LINES).clamp(1, MAX_LINES);
    if offset > total && total > 0 {
        return Err(format!(
            "read: '{}' has {total} lines; offset {offset} is past the end",
            path.display()
        ));
    }

    let mut out = String::new();
    let mut shown_bytes = 0usize;
    let end = (offset + limit - 1).min(total);
    for (i, line) in lines.iter().enumerate().take(end).skip(offset - 1) {
        let line_no = i + 1;
        let truncated: String = if line.len() > MAX_LINE_BYTES {
            format!("{}… (+{} bytes)", &line[..MAX_LINE_BYTES], line.len() - MAX_LINE_BYTES)
        } else {
            line.to_string()
        };
        shown_bytes += truncated.len();
        if shown_bytes > MAX_OUTPUT_BYTES {
            out.push_str(&format!("      … output cap reached at line {line_no} …\n"));
            break;
        }
        out.push_str(&format!("{:>5}│{truncated}\n", line_no));
    }

    let mut header = format!("{} ({} lines)", path.display(), total);
    if total == 0 {
        header.push_str(", empty file");
    }
    let mut footer = String::new();
    if end < total {
        footer = format!(
            "— showing lines {offset}-{end}; read {} offset={} for more —",
            args.path,
            end + 1
        );
    }
    Ok(format!("{header}\n{out}{footer}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "llung-read-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn file(&self, rel: &str, content: &str) {
            let path = self.0.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, content).unwrap();
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    fn read(path: &std::path::Path, offset: Option<usize>, limit: Option<usize>) -> Result<String, String> {
        let mut args = serde_json::json!({"path": path.to_string_lossy()});
        if let Some(o) = offset {
            args["offset"] = o.into();
        }
        if let Some(l) = limit {
            args["limit"] = l.into();
        }
        run(&args.to_string())
    }

    #[test]
    fn whole_small_file_one_call_with_line_numbers() {
        let dir = TempDir::new("basic");
        dir.file("a.rs", "fn main() {\n    let x = 1;\n}\n");
        let out = read(&dir.0.join("a.rs"), None, None).unwrap();
        assert!(out.contains("a.rs (3 lines)"), "got: {out}");
        assert!(out.contains("    1│fn main() {"), "got: {out}");
        assert!(out.contains("    3│}"), "got: {out}");
        assert!(!out.contains("showing lines"), "no truncation footer: {out}");
    }

    #[test]
    fn long_file_truncates_and_footer_gives_next_offset() {
        let dir = TempDir::new("long");
        let body: String = (1..=1000).map(|i| format!("line {i}\n")).collect();
        dir.file("big.log", &body);
        let out = read(&dir.0.join("big.log"), None, None).unwrap();
        assert!(out.contains("big.log (1000 lines)"), "got: {out}");
        assert!(out.contains("    1│line 1\n"), "got: {out}");
        assert!(out.contains("  300│line 300\n"), "got: {out}");
        assert!(!out.contains("  301│"), "capped at 300: {out}");
        assert!(out.contains("showing lines 1-300"), "got: {out}");
        assert!(out.contains("offset=301"), "got: {out}");

        let rest = read(&dir.0.join("big.log"), Some(401), Some(10)).unwrap();
        assert!(rest.contains("  401│line 401\n"), "got: {rest}");
        assert!(rest.contains("  410│line 410\n"), "got: {rest}");
    }

    #[test]
    fn offset_past_end_and_missing_file_error_loudly() {
        let dir = TempDir::new("errors");
        dir.file("a.txt", "one\ntwo\n");
        let err = read(&dir.0.join("a.txt"), Some(99), None).unwrap_err();
        assert!(err.contains("has 2 lines; offset 99 is past the end"), "got: {err}");
        let err = read(&dir.0.join("nope.txt"), None, None).unwrap_err();
        assert!(err.contains("is not a file"), "got: {err}");
        let err = read(&dir.0, None, None).unwrap_err();
        assert!(err.contains("is not a file"), "got: {err}");
    }

    #[test]
    fn binary_file_refused_with_hint() {
        let dir = TempDir::new("binary");
        dir.file("x.bin", "ab\0cd");
        let err = read(&dir.0.join("x.bin"), None, None).unwrap_err();
        assert!(err.contains("looks binary"), "got: {err}");
    }

    #[test]
    fn scope_confines_to_readable_roots() {
        let dir = TempDir::new("scope");
        dir.file("ws/inside.txt", "hello\n");
        dir.file("secret/outside.txt", "secret\n");
        let places = crate::places::Places::fixed(
            dir.0.join("ws"),
            dir.0.join("ws"),
            vec![dir.0.join("ws")],
        );
        let in_scope = run_in(
            &serde_json::json!({"path": "inside.txt"}).to_string(),
            Some(&places),
        );
        assert!(in_scope.unwrap().contains("hello"));
        let out_of_scope = run_in(
            &serde_json::json!({"path": dir.0.join("secret/outside.txt").to_string_lossy()}).to_string(),
            Some(&places),
        );
        assert!(out_of_scope.unwrap_err().contains("outside"));
    }
}
