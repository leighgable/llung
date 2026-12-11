// crates/agent/src/sandbox/pdf.rs
//
// The `pdf_read` tool (PDF -> Markdown) and the page renderer behind
// `pdf_view`, both via the `llung-pdf` helper (crates/llung-pdf:
// pdf-inspector native text extraction, hayro rasterizer — pure Rust,
// no OCR). The helper runs INSIDE bubblewrap — no network, the one PDF
// bound read-only, a memory and time limit — because a parser fed
// untrusted input can still panic, hang or balloon, and the agent host
// process holds API keys and the grant-signing key.
//
// Tier: FsRead for pdf_read (no prompt): it reads one file the agent may
// already read, writes nothing, and cannot reach the network. pdf_view
// is a Host effect (the orchestrator attaches the image to the result).
//
// Long documents page on the helper's `<!-- page N -->` markers: the
// output is cut at a page boundary near `max_chars`, with a note telling
// the model which `pages` to ask for next.

use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::sandbox::Sandbox;

const DEFAULT_MAX_CHARS: usize = 12_000;
const MAX_MAX_CHARS: usize = 100_000;
/// Native extraction is ~0.1 s, a rendered page ~30 ms: a minute is
/// only ever hit by a pathological file.
const TIMEOUT: Duration = Duration::from_secs(60);
/// A whole parsed document plus up to four page bitmaps.
const MEMORY: &str = "1024M";
/// Most pages `pdf_view` tiles into one image (the helper's limit too).
pub const MAX_VIEW_PAGES: usize = 4;
/// Explicit helper binary (dev builds); otherwise `llung-pdf` on PATH.
const BIN_ENV: &str = "LLUNG_PDF_BIN";

#[derive(Debug, Deserialize)]
struct PdfArgs {
    /// PDF path (workspace-relative, or absolute under a readable root).
    path: String,
    /// 1-indexed page selection, e.g. "1-5" or "2,4,7-9".
    #[serde(default)]
    pages: Option<String>,
    /// Output cap in characters (default 12 000, max 100 000).
    #[serde(default)]
    max_chars: Option<usize>,
}

fn parse_args(arguments_json: &str) -> Result<PdfArgs, String> {
    let args: PdfArgs = serde_json::from_str(arguments_json)
        .map_err(|e| format!("pdf_read: arguments must be JSON with a 'path' string: {e}"))?;
    if args.path.trim().is_empty() {
        return Err("pdf_read: 'path' must not be empty".into());
    }
    if let Some(pages) = &args.pages {
        check_pages("pdf_read", pages)?;
    }
    Ok(args)
}

/// The helper validates ranges; reject anything that isn't a page list
/// before it becomes an argv element.
fn check_pages(tool: &str, pages: &str) -> Result<(), String> {
    if pages.trim().is_empty()
        || !pages.chars().all(|c| c.is_ascii_digit() || matches!(c, ',' | '-' | ' '))
    {
        return Err(format!("{tool}: pages must look like \"3\", \"1-5\" or \"2,4,7-9\" (got '{pages}')"));
    }
    Ok(())
}

/// The helper binary: `$LLUNG_PDF_BIN`, else `llung-pdf` on PATH.
pub fn helper() -> Option<PathBuf> {
    match std::env::var_os(BIN_ENV).filter(|v| !v.is_empty()) {
        Some(p) => Some(PathBuf::from(p)).filter(|p| p.is_file()),
        None => crate::sandbox::closure::which("llung-pdf"),
    }
}

/// PDF magic within the first KiB (some files carry a preamble).
fn looks_like_pdf(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 1024];
    let n = std::fs::File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .unwrap_or(0);
    head[..n].windows(5).any(|w| w == b"%PDF-")
}

pub async fn run(arguments_json: &str, places: &crate::places::Places) -> Result<String, String> {
    let args = parse_args(arguments_json)?;
    let file = checked_pdf("pdf_read", &args.path, places)?;
    let mut argv = vec![file.to_string_lossy().into_owned()];
    if let Some(pages) = &args.pages {
        argv.push("--pages".into());
        argv.push(pages.replace(' ', ""));
    }
    let (stdout, _stderr, note) = exec_helper("pdf_read", &file, argv).await?;
    let text = String::from_utf8_lossy(&stdout);
    let max_chars = args.max_chars.unwrap_or(DEFAULT_MAX_CHARS).clamp(1_000, MAX_MAX_CHARS);
    let mut out = String::new();
    if let Some(note) = note {
        out.push_str(note);
    }
    out.push_str(&page_cut(&text, max_chars));
    Ok(out)
}

/// Pages rendered by the helper into one PNG (tiled two per row when
/// there are several).
pub struct RenderedPages {
    pub png: Vec<u8>,
    /// The helper's summary: pages, page_count, dpi, width, height, ...
    pub meta: serde_json::Value,
    /// The PDF, resolved (for naming the output file).
    pub file: PathBuf,
}

/// `pdf_view`'s rasterizer: up to [`MAX_VIEW_PAGES`] pages of an
/// agent-readable PDF as one PNG small enough to attach to a model
/// prompt (the helper lowers the dpi until it fits `max_bytes`).
pub async fn render(
    path: &str,
    pages: &str,
    dpi: Option<f32>,
    max_bytes: usize,
    places: &crate::places::Places,
) -> Result<RenderedPages, String> {
    check_pages("pdf_view", pages)?;
    let file = checked_pdf("pdf_view", path, places)?;
    let mut argv = vec![
        "render".into(),
        file.to_string_lossy().into_owned(),
        "--pages".into(),
        pages.replace(' ', ""),
        "--max-bytes".into(),
        max_bytes.to_string(),
    ];
    if let Some(dpi) = dpi {
        argv.push("--dpi".into());
        argv.push(dpi.to_string());
    }
    let (png, stderr, _note) = exec_helper("pdf_view", &file, argv).await?;
    if !png.starts_with(b"\x89PNG") {
        return Err("pdf_view: the helper returned no image".into());
    }
    let meta = String::from_utf8_lossy(&stderr)
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str::<serde_json::Value>(l.trim()).ok())
        .unwrap_or_default();
    Ok(RenderedPages { png, meta, file })
}

/// Resolve and sanity-check an agent-named PDF path.
fn checked_pdf(tool: &str, path: &str, places: &crate::places::Places) -> Result<PathBuf, String> {
    let file = places.readable(path)?;
    if !file.is_file() {
        return Err(format!("{tool}: '{path}' is not a file"));
    }
    if !looks_like_pdf(&file) {
        return Err(format!("{tool}: '{path}' is not a PDF (no %PDF- header)"));
    }
    Ok(file)
}

/// Run the helper on `file` (sandboxed unless LLUNG_SANDBOX=off):
/// (stdout, stderr, note). A non-zero exit is an error carrying stderr.
async fn exec_helper(
    tool: &str,
    file: &Path,
    argv: Vec<String>,
) -> Result<(Vec<u8>, Vec<u8>, Option<&'static str>), String> {
    let bin = helper().ok_or_else(|| {
        format!("{tool}: the llung-pdf helper is not installed (flake package llung-pdf)")
    })?;
    let bin = std::fs::canonicalize(&bin).unwrap_or(bin);
    let (stdout, stderr, code, note) = if std::env::var("LLUNG_SANDBOX").as_deref() == Ok("off") {
        let (o, e, c) = run_unsandboxed(&bin, &argv).await?;
        (o, e, c, Some("[sandbox: OFF — LLUNG_SANDBOX=off, llung-pdf ran unsandboxed]\n"))
    } else {
        let mut sb = Sandbox::baseline(bin.to_string_lossy().into_owned(), argv);
        // The helper's store closure (a self-contained binary + libc).
        sb.bind_binary_at(&bin).map_err(|e| {
            format!("{tool}: cannot sandbox {} ({e}) — use the Nix-built helper", bin.display())
        })?;
        sb.bind_ro(file, file);
        sb.memory_max(MEMORY);
        let out = sb.run(TIMEOUT).await?;
        if out.timed_out {
            return Err(format!("{tool}: timed out after {}s", TIMEOUT.as_secs()));
        }
        if let Some(limit) = &out.killed_by_limit {
            return Err(format!("{tool}: killed: {limit}"));
        }
        (out.stdout, out.stderr, out.exit_code, None)
    };
    if code != Some(0) {
        let err = String::from_utf8_lossy(&stderr);
        let err = err.trim().trim_start_matches("llung-pdf: ");
        return Err(format!("{tool}: {err}"));
    }
    Ok((stdout, stderr, note))
}

async fn run_unsandboxed(bin: &Path, argv: &[String]) -> Result<(Vec<u8>, Vec<u8>, Option<i32>), String> {
    let child = tokio::process::Command::new(bin)
        .args(argv)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(TIMEOUT, child).await {
        Ok(Ok(out)) => Ok((out.stdout, out.stderr, out.status.code())),
        Ok(Err(e)) => Err(format!("pdf_read: cannot run {}: {e}", bin.display())),
        Err(_) => Err(format!("pdf_read: timed out after {}s", TIMEOUT.as_secs())),
    }
}

/// Cut `text` to about `max_chars` at a `<!-- page N` boundary, and say
/// which pages to request next. A single page larger than the cap is
/// cut mid-page (with the same note).
fn page_cut(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    const MARK: &str = "\n<!-- page ";
    let byte_cap = text
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let starts: Vec<usize> = text.match_indices(MARK).map(|(i, _)| i).collect();
    let page_at = |i: usize| -> Option<u32> {
        text[i + MARK.len()..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|n| n.parse().ok())
    };
    // Last page boundary under the cap, but never before the first page.
    let cut = starts
        .iter()
        .copied()
        .filter(|&i| Some(i) != starts.first().copied())
        .rfind(|&i| i <= byte_cap);
    let (shown, next_page) = match cut {
        Some(i) => (&text[..i], page_at(i)),
        None => {
            // One page exceeds the cap: hard cut, resume at the next page.
            let mut end = byte_cap;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let next = starts.iter().copied().find(|&i| i > end).and_then(page_at);
            (&text[..end], next)
        }
    };
    let last_page = starts.last().copied().and_then(page_at);
    let mut out = shown.trim_end().to_string();
    out.push_str("\n\n[… output cut at ~");
    out.push_str(&max_chars.to_string());
    out.push_str(" chars");
    match (next_page, last_page) {
        (Some(next), Some(last)) if next <= last => out.push_str(&format!(
            " — call pdf_read again with pages=\"{next}-{last}\" (or a narrower range) to continue]"
        )),
        _ => out.push_str(" — pass a larger max_chars or a page range to see the rest]"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_are_validated() {
        assert!(parse_args(r#"{"path":"a.pdf"}"#).is_ok());
        assert!(parse_args(r#"{"path":" "}"#).is_err());
        // Unknown fields (the old `ocr`) are ignored, not an error.
        assert!(parse_args(r#"{"path":"a.pdf","ocr":"off"}"#).is_ok());
        assert!(parse_args(r#"{"path":"a.pdf","pages":"1-3,5"}"#).is_ok());
        assert!(parse_args(r#"{"path":"a.pdf","pages":"1; rm -rf /"}"#).is_err());
        assert!(parse_args(r#"{"path":"a.pdf","pages":"--ocr"}"#).is_err());
    }

    fn doc(pages: u32, per_page: usize) -> String {
        let mut s = format!("[pdf: x.pdf · {pages} pages · showing all · native text]\n");
        for p in 1..=pages {
            s.push_str(&format!("\n<!-- page {p} -->\n{}\n", "w".repeat(per_page)));
        }
        s
    }

    #[test]
    fn long_output_is_cut_on_a_page_boundary_with_a_resume_hint() {
        let text = doc(10, 1_000);
        let cut = page_cut(&text, 3_500);
        assert!(cut.contains("<!-- page 3 -->"));
        assert!(!cut.contains("<!-- page 4 -->"), "cut before the page that overflows");
        assert!(cut.contains(r#"pages="4-10""#), "{}", &cut[cut.len() - 120..]);
        // Short output passes through untouched.
        assert_eq!(page_cut(&doc(2, 10), 3_500), doc(2, 10));
    }

    #[test]
    fn a_single_huge_page_is_hard_cut() {
        let text = doc(2, 20_000);
        let cut = page_cut(&text, 5_000);
        assert!(cut.chars().count() < 5_300);
        assert!(cut.contains(r#"pages="2-2""#), "{}", &cut[cut.len() - 120..]);
    }

    #[test]
    fn non_pdfs_are_rejected_before_any_process_runs() {
        let dir = std::env::temp_dir().join(format!("llung-pdf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("fake.pdf");
        std::fs::write(&fake, "just text").unwrap();
        assert!(!looks_like_pdf(&fake));
        std::fs::write(&fake, "%PDF-1.7\n...").unwrap();
        assert!(looks_like_pdf(&fake));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// End-to-end through the real helper, when one is built: native
    /// text out of a generated PDF. Runs sandboxed when the helper is a
    /// Nix store binary and bubblewrap is present, else unsandboxed via
    /// LLUNG_PDF_BIN (set by the test from cargo's target dir).
    #[tokio::test]
    async fn reads_a_pdf_through_the_helper() {
        let target_bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/llung-pdf");
        let in_store = helper().is_some_and(|p| {
            std::fs::canonicalize(p).is_ok_and(|p| p.starts_with("/nix/store"))
        });
        if !in_store && !target_bin.is_file() {
            eprintln!("no llung-pdf helper (cargo build -p llung-pdf); skipping");
            return;
        }
        let ws = std::env::temp_dir().join(format!("llung-pdf-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.pdf"), super::minimal_pdf("Hello sandboxed PDF")).unwrap();
        let places = crate::places::Places::fixed(&ws, ws.join("runs"), vec![]);
        if !in_store {
            // SAFETY: test-local env; only this test reads these vars.
            unsafe {
                std::env::set_var(BIN_ENV, &target_bin);
                std::env::set_var("LLUNG_SANDBOX", "off");
            }
        }
        let out = run(r#"{"path":"hello.pdf"}"#, &places).await;
        let image = render("hello.pdf", "1", Some(72.0), 500_000, &places).await;
        let missing = render("hello.pdf", "2", None, 500_000, &places).await;
        if !in_store {
            unsafe {
                std::env::remove_var(BIN_ENV);
                std::env::remove_var("LLUNG_SANDBOX");
            }
        }
        let out = out.expect("pdf_read");
        assert!(out.contains("Hello sandboxed PDF"), "{out}");
        assert!(out.contains("[pdf: hello.pdf · 1 pages"), "{out}");
        assert!(out.contains("\n<!-- page 1 -->\n"), "{out}");
        let image = image.expect("pdf_view render");
        assert!(image.png.starts_with(b"\x89PNG"));
        // US Letter at 72 dpi.
        assert_eq!(image.meta["width"], 612, "{}", image.meta);
        assert_eq!(image.meta["height"], 792);
        assert_eq!(image.meta["page_count"], 1);
        let err = missing.err().expect("page 2 doesn't exist");
        assert!(err.contains("no page 2"), "{err}");
        std::fs::remove_dir_all(&ws).ok();
    }
}

#[cfg(test)]
/// A one-page PDF with one line of Helvetica text (valid xref).
pub(crate) fn minimal_pdf(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf 72 720 Td ({text}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}
