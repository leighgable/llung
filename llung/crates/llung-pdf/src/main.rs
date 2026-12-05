//! `llung-pdf`: PDF -> Markdown (and page images) for the agent's
//! `pdf_read` / `pdf_view` tools.
//!
//! Runs INSIDE the agent sandbox (bubblewrap: no network, the PDF bound
//! read-only), never in the agent host process: even pure-Rust parsers
//! can panic, hang or balloon on hostile input, and here that costs a
//! disposable process with a memory cap and a timeout.
//!
//!   llung-pdf <file.pdf> [--pages 1,3-5]
//!       Native text extraction (pdf-inspector, pure Rust) as Markdown.
//!       No OCR: pages without a text layer (scans, outlined text) come
//!       back empty and are named in the header — look at them with
//!       `render` instead.
//!
//!   llung-pdf render <file.pdf> --pages 3[,4..] [--dpi 110] [--max-bytes N]
//!       Rasterize up to 4 pages (hayro, pure Rust) into ONE PNG on
//!       stdout — several pages are tiled two per row — for a
//!       multimodal model to look at. The resolution drops until the PNG
//!       fits --max-bytes. A one-line JSON summary goes to stderr.
//!
//! Text output (stdout): a one-line `[pdf: …]` header, then per-page
//! Markdown separated by `<!-- page N -->` markers (the agent side pages
//! long documents on those markers). Exit 1 + stderr on failure.

use std::collections::BTreeSet;
use std::io::Write;
use std::process::ExitCode;

use pdf_inspector::{MarkdownProfile, PdfOptions, process_pdf_mem_with_options};

const USAGE: &str = "usage: llung-pdf <file.pdf> [--pages 1,3-5]\n       \
                     llung-pdf render <file.pdf> --pages 3[,4] [--dpi 110] [--max-bytes 500000]";

/// Upper bound on a page range, so `--pages 1-4000000000` can't allocate.
const MAX_PAGE: u32 = 100_000;
/// Pages tiled into one rendered image.
const MAX_RENDER_PAGES: usize = 4;
const DEFAULT_DPI: f32 = 110.0;
const MAX_DPI: f32 = 220.0;
/// Below this the text is unreadable anyway; stop shrinking.
const MIN_DPI: f32 = 30.0;
/// What a model backend accepts as an image attachment
/// (llung_core::media::image::MAX_MODEL_IMAGE_BYTES is 512 KiB).
const DEFAULT_MAX_BYTES: usize = 500_000;
/// Gap between tiled pages (pixels, mid gray).
const GAP: usize = 12;

fn parse_pages(spec: &str) -> Result<BTreeSet<u32>, String> {
    let mut pages = BTreeSet::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (part, part),
        };
        let a: u32 = a.parse().map_err(|_| format!("bad page '{part}'"))?;
        let b: u32 = b.parse().map_err(|_| format!("bad page '{part}'"))?;
        if a == 0 || b < a || b > MAX_PAGE {
            return Err(format!("bad page range '{part}' (pages are 1-indexed)"));
        }
        pages.extend(a..=b);
    }
    if pages.is_empty() {
        return Err(format!("empty page selection '{spec}'"));
    }
    Ok(pages)
}

#[derive(Debug, PartialEq)]
enum Command {
    Text {
        file: String,
        pages: Option<BTreeSet<u32>>,
    },
    Render {
        file: String,
        pages: BTreeSet<u32>,
        dpi: f32,
        max_bytes: usize,
    },
}

fn parse_args(argv: &[String]) -> Result<Command, String> {
    let (render, rest) = match argv.first().map(String::as_str) {
        Some("render") => (true, &argv[1..]),
        _ => (false, argv),
    };
    let mut file = None;
    let mut pages = None;
    let mut dpi = DEFAULT_DPI;
    let mut max_bytes = DEFAULT_MAX_BYTES;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pages" => pages = Some(parse_pages(it.next().ok_or(USAGE)?)?),
            "--dpi" if render => {
                dpi = it
                    .next()
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .ok_or("--dpi takes a positive number")?
                    .clamp(MIN_DPI, MAX_DPI);
            }
            "--max-bytes" if render => {
                max_bytes = it
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|b| *b >= 20_000)
                    .ok_or("--max-bytes takes a number >= 20000")?;
            }
            "-h" | "--help" => return Err(USAGE.into()),
            other if file.is_none() && !other.starts_with("--") => file = Some(other.to_string()),
            _ => return Err(USAGE.into()),
        }
    }
    let file = file.ok_or(USAGE)?;
    if !render {
        return Ok(Command::Text { file, pages });
    }
    let pages = pages.ok_or("render needs --pages (e.g. --pages 3 or --pages 3-4)")?;
    if pages.len() > MAX_RENDER_PAGES {
        return Err(format!(
            "render shows at most {MAX_RENDER_PAGES} pages per image (got {})",
            pages.len()
        ));
    }
    Ok(Command::Render {
        file,
        pages,
        dpi,
        max_bytes,
    })
}

fn page_list(pages: impl IntoIterator<Item = u32>) -> String {
    pages.into_iter().map(|p| p.to_string()).collect::<Vec<_>>().join(",")
}

fn file_name(file: &str) -> String {
    std::path::Path::new(file)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| file.to_string())
}

// ── text ────────────────────────────────────────────────────────────────

fn text(file: &str, pages: Option<&BTreeSet<u32>>) -> Result<String, String> {
    let bytes = std::fs::read(file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let mut opts = PdfOptions::new();
    // Token-efficient Markdown: this text goes into a model's context.
    opts.markdown.profile = MarkdownProfile::Compact;
    opts.markdown.include_page_numbers = true;
    if let Some(pages) = pages {
        opts.page_filter = Some(pages.iter().copied().collect());
    }
    let result = process_pdf_mem_with_options(&bytes, opts)
        .map_err(|e| format!("PDF extraction failed: {e}"))?;
    let markdown = normalize_markers(result.markdown.as_deref().unwrap_or(""));

    let mut notes: Vec<String> = Vec::new();
    let in_scope = |p: &u32| pages.is_none_or(|sel| sel.contains(p));
    let unread: Vec<u32> = result.pages_needing_ocr.iter().copied().filter(in_scope).collect();
    if !unread.is_empty() {
        notes.push(format!(
            "pages {} have little or no extractable text (scanned, or text drawn as \
             outlines) — look at them with pdf_view",
            page_list(unread)
        ));
    }
    let tables: Vec<u32> = result.layout.pages_with_tables.iter().copied().filter(in_scope).collect();
    if !tables.is_empty() {
        notes.push(format!("tables on pages {}", page_list(tables)));
    }
    let shown = match pages {
        None => "all".to_string(),
        Some(sel) => {
            let real: Vec<u32> = sel.iter().copied().filter(|p| *p <= result.page_count).collect();
            if real.is_empty() {
                return Err(format!(
                    "no such page: the document has {} pages",
                    result.page_count
                ));
            }
            format!("pages {}", page_list(real))
        }
    };
    let mut out = format!(
        "[pdf: {} · {} pages · showing {} · {}]\n",
        file_name(file),
        result.page_count,
        shown,
        if notes.is_empty() { "native text".to_string() } else { notes.join(" · ") },
    );
    out.push_str(&markdown);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

/// pdf-inspector writes `<!-- Page N -->`; the agent pages long output
/// on `\n<!-- page N -->` (with a blank line before it).
fn normalize_markers(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len() + 64);
    for line in markdown.lines() {
        let t = line.trim();
        if let Some(n) = t
            .strip_prefix("<!-- Page ")
            .and_then(|r| r.strip_suffix(" -->"))
            .filter(|n| n.chars().all(|c| c.is_ascii_digit()))
        {
            while out.ends_with("\n\n") {
                out.pop();
            }
            out.push_str(&format!("\n<!-- page {n} -->\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

// ── render ──────────────────────────────────────────────────────────────

struct Rendered {
    png: Vec<u8>,
    width: usize,
    height: usize,
    dpi: f32,
    gray: bool,
    page_count: usize,
}

/// One page as an opaque RGB buffer at `dpi`.
fn render_page<'a>(
    page: &'a hayro::hayro_syntax::page::Page<'a>,
    cache: &hayro::RenderCache<'a>,
    dpi: f32,
) -> (usize, usize, Vec<u8>) {
    use hayro::hayro_interpret::InterpreterSettings;
    use hayro::vello_cpu::color::palette::css::WHITE;
    use hayro::{PixmapSettings, RenderSettings};
    let scale = dpi / 72.0;
    let pixmap = hayro::render(
        page,
        cache,
        &InterpreterSettings::default(),
        &RenderSettings::default(),
        &PixmapSettings {
            x_scale: scale,
            y_scale: scale,
            bg_color: WHITE,
        },
    );
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    // Opaque (white background): premultiplied == straight alpha.
    let rgba = pixmap.data_as_u8_slice();
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    (w, h, rgb)
}

/// Tile pages two per row (top-aligned), gray gaps between them.
fn tile(pages: &[(usize, usize, Vec<u8>)]) -> (usize, usize, Vec<u8>) {
    if pages.len() == 1 {
        return pages[0].clone();
    }
    let cols = 2;
    let rows = pages.len().div_ceil(cols);
    let col_w: Vec<usize> = (0..cols)
        .map(|c| pages.iter().skip(c).step_by(cols).map(|p| p.0).max().unwrap_or(0))
        .collect();
    let row_h: Vec<usize> = (0..rows)
        .map(|r| pages.iter().skip(r * cols).take(cols).map(|p| p.1).max().unwrap_or(0))
        .collect();
    let width = col_w.iter().sum::<usize>() + GAP * (cols - 1);
    let height = row_h.iter().sum::<usize>() + GAP * (rows - 1);
    let mut out = vec![160u8; width * height * 3];
    for (i, (w, h, rgb)) in pages.iter().enumerate() {
        let (r, c) = (i / cols, i % cols);
        let x0 = col_w[..c].iter().sum::<usize>() + GAP * c;
        let y0 = row_h[..r].iter().sum::<usize>() + GAP * r;
        for y in 0..*h {
            let src = &rgb[y * w * 3..(y + 1) * w * 3];
            let dst = ((y0 + y) * width + x0) * 3;
            out[dst..dst + w * 3].copy_from_slice(src);
        }
    }
    (width, height, out)
}

/// PNG-encode, as grayscale when no pixel has color (text pages: ~3x
/// smaller).
fn encode_png(width: usize, height: usize, rgb: &[u8]) -> Result<(Vec<u8>, bool), String> {
    let gray = rgb.chunks_exact(3).all(|p| p[0] == p[1] && p[1] == p[2]);
    let (color, data): (png::ColorType, std::borrow::Cow<'_, [u8]>) = if gray {
        (png::ColorType::Grayscale, rgb.chunks_exact(3).map(|p| p[0]).collect::<Vec<_>>().into())
    } else {
        (png::ColorType::Rgb, rgb.into())
    };
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width as u32, height as u32);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::High);
        let mut writer = enc.write_header().map_err(|e| format!("png: {e}"))?;
        writer.write_image_data(&data).map_err(|e| format!("png: {e}"))?;
    }
    Ok((buf, gray))
}

fn render(file: &str, pages: &BTreeSet<u32>, dpi: f32, max_bytes: usize) -> Result<Rendered, String> {
    let bytes = std::fs::read(file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let pdf = hayro::hayro_syntax::Pdf::new(bytes)
        .map_err(|e| format!("cannot parse PDF: {e:?}"))?;
    let all = pdf.pages();
    let page_count = all.len();
    if let Some(bad) = pages.iter().find(|p| **p as usize > page_count) {
        return Err(format!("no page {bad}: the document has {page_count} pages"));
    }
    let cache = hayro::RenderCache::new();
    let mut dpi = dpi;
    loop {
        let rendered: Vec<_> = pages
            .iter()
            .map(|p| render_page(&all[*p as usize - 1], &cache, dpi))
            .collect();
        let (width, height, rgb) = tile(&rendered);
        let (png, gray) = encode_png(width, height, &rgb)?;
        if png.len() <= max_bytes || dpi <= MIN_DPI {
            if png.len() > max_bytes {
                return Err(format!(
                    "even at {MIN_DPI} dpi the image is {} bytes (limit {max_bytes}) — ask for fewer pages",
                    png.len()
                ));
            }
            return Ok(Rendered {
                png,
                width,
                height,
                dpi,
                gray,
                page_count,
            });
        }
        // Bytes scale ~ with pixel area, i.e. dpi²; aim a little under.
        let shrink = (max_bytes as f32 / png.len() as f32).sqrt() * 0.92;
        dpi = (dpi * shrink).floor().max(MIN_DPI);
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse_args(&argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match cmd {
        Command::Text { file, pages } => match text(&file, pages.as_ref()) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("llung-pdf: {e}");
                ExitCode::FAILURE
            }
        },
        Command::Render {
            file,
            pages,
            dpi,
            max_bytes,
        } => match render(&file, &pages, dpi, max_bytes) {
            Ok(r) => {
                eprintln!(
                    "{{\"pages\":[{}],\"page_count\":{},\"dpi\":{},\"width\":{},\"height\":{},\"bytes\":{},\"gray\":{}}}",
                    page_list(pages.iter().copied()),
                    r.page_count,
                    r.dpi.round(),
                    r.width,
                    r.height,
                    r.png.len(),
                    r.gray
                );
                let mut stdout = std::io::stdout().lock();
                if stdout.write_all(&r.png).and_then(|_| stdout.flush()).is_err() {
                    return ExitCode::FAILURE;
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("llung-pdf: {e}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn page_selection_parses_ranges_and_rejects_nonsense() {
        assert_eq!(parse_pages("1,3-5").unwrap().into_iter().collect::<Vec<_>>(), [1, 3, 4, 5]);
        assert_eq!(parse_pages(" 2 , 2-3 ").unwrap().len(), 2);
        for bad in ["0", "5-3", "x", "", "1-4000000000"] {
            assert!(parse_pages(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn text_args() {
        assert_eq!(
            parse_args(&args(&["f.pdf"])).unwrap(),
            Command::Text { file: "f.pdf".into(), pages: None }
        );
        let Command::Text { pages, .. } = parse_args(&args(&["f.pdf", "--pages", "2"])).unwrap() else {
            panic!()
        };
        assert_eq!(pages.unwrap().len(), 1);
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args(&["a.pdf", "b.pdf"])).is_err());
        // OCR is gone: the flag is an error, not silently ignored.
        assert!(parse_args(&args(&["a.pdf", "--ocr", "off"])).is_err());
        assert!(parse_args(&args(&["a.pdf", "--dpi", "100"])).is_err(), "--dpi is render-only");
    }

    #[test]
    fn render_args() {
        let cmd = parse_args(&args(&["render", "f.pdf", "--pages", "3-4", "--dpi", "999"])).unwrap();
        let Command::Render { pages, dpi, max_bytes, .. } = cmd else { panic!() };
        assert_eq!(pages.len(), 2);
        assert_eq!(dpi, MAX_DPI, "clamped");
        assert_eq!(max_bytes, DEFAULT_MAX_BYTES);
        assert!(parse_args(&args(&["render", "f.pdf"])).unwrap_err().contains("--pages"));
        assert!(parse_args(&args(&["render", "f.pdf", "--pages", "1-5"])).unwrap_err().contains("at most 4"));
        assert!(parse_args(&args(&["render", "f.pdf", "--pages", "1", "--max-bytes", "5"])).is_err());
    }

    #[test]
    fn markers_are_lowercased_and_spaced_for_the_agent() {
        let md = "<!-- Page 1 -->\n\n# Title\ntext\n\n<!-- Page 2 -->\nmore\n";
        let out = normalize_markers(md);
        assert!(out.starts_with("\n<!-- page 1 -->\n"), "{out:?}");
        assert!(out.contains("text\n\n<!-- page 2 -->\nmore\n"), "{out:?}");
        assert!(!out.contains("Page"));
    }

    #[test]
    fn tiling_lays_out_two_per_row_with_gaps() {
        let page = |w: usize, h: usize, v: u8| (w, h, vec![v; w * h * 3]);
        let (w, h, rgb) = tile(&[page(10, 20, 0), page(8, 10, 255), page(10, 5, 0)]);
        assert_eq!((w, h), (10 + GAP + 8, 20 + GAP + 5));
        let at = |x: usize, y: usize| rgb[(y * w + x) * 3];
        assert_eq!(at(0, 0), 0, "page 1 top-left");
        assert_eq!(at(10 + GAP, 0), 255, "page 2 right of the gap");
        assert_eq!(at(10, 0), 160, "gap");
        assert_eq!(at(0, 20 + GAP), 0, "page 3 below");
        assert_eq!(at(10 + GAP, 15), 160, "unused cell stays gap-gray");
    }

    #[test]
    fn grayscale_pages_encode_smaller() {
        let gray = vec![200u8; 64 * 64 * 3];
        let (png_gray, is_gray) = encode_png(64, 64, &gray).unwrap();
        assert!(is_gray);
        let mut color = gray.clone();
        color[0] = 10;
        let (png_color, is_gray) = encode_png(64, 64, &color).unwrap();
        assert!(!is_gray);
        assert!(png_gray.len() < png_color.len());
    }
}
