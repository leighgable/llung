//! Path helpers for file mentions and `/plot` (moved verbatim from
//! `tui/src/app.rs` and `tui/src/completion.rs`).

/// `.`, `..`, `./…`, `../…`: a path explicitly relative to the
/// launch directory (pi-style `@./src/main.rs`).
pub fn is_cwd_relative(raw: &str) -> bool {
    matches!(raw, "." | "..") || raw.starts_with("./") || raw.starts_with("../")
}

/// Resolve a cwd-relative path (see [`is_cwd_relative`]) to an absolute
/// one; anything else is only `~`-expanded. Agents and tools may run
/// with a different working directory, so `./x` must not leak through.
pub fn absolutize_cwd(raw: &str) -> String {
    if is_cwd_relative(raw)
        && let Ok(cwd) = std::env::current_dir()
    {
        let p = cwd.join(raw);
        return p.canonicalize().unwrap_or(p).to_string_lossy().into_owned();
    }
    shellexpand::tilde(raw).into_owned()
}

/// `/plot` paths accept the mention form too: strip a leading `@`,
/// expand `~`.
pub fn normalize_plot_path(token: &str) -> String {
    absolutize_cwd(token.strip_prefix('@').unwrap_or(token))
}

/// pi-style file mentions: tokens like `@/path/to.csv` or `@~/data.csv`
/// expand to the plain absolute path plus a small descriptor (CSV
/// shape, or byte size) so the model can call file-reading tools
/// (`plot_device`) with the path instead of transcribing the data.
pub fn expand_file_mentions(text: &str) -> String {
    text.split(' ').map(expand_one_mention).collect::<Vec<_>>().join(" ")
}

fn expand_one_mention(token: &str) -> String {
    let Some(rest) = token
        .strip_prefix('@')
        .filter(|r| {
            r.starts_with('/') || r.starts_with('~') || is_cwd_relative(r)
        })
    else {
        return token.to_string();
    };
    let expanded = absolutize_cwd(rest);
    let Ok(meta) = std::fs::metadata(&expanded) else {
        return token.to_string();
    };
    if !meta.is_file() {
        return token.to_string();
    }
    let desc = if rest.ends_with(".csv") {
        csv_file_desc(&expanded)
    } else {
        format!("{} bytes", meta.len())
    };
    format!("{expanded} (file: {desc})")
}

fn csv_file_desc(path: &str) -> String {
    let Ok(content) = std::fs::read_to_string(path) else {
        return "unreadable".into();
    };
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    let Some(header) = lines.first() else {
        return "empty csv".into();
    };
    let cols = header.split(',').count();
    let rows = lines.len().saturating_sub(1);
    format!("csv, {cols} columns, {rows} rows")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plot_paths_accept_mentions_and_tilde() {
        assert_eq!(normalize_plot_path("@~/Documents/flights.csv"), shellexpand::tilde("~/Documents/flights.csv").to_string());
        assert_eq!(normalize_plot_path("~/Documents/flights.csv"), shellexpand::tilde("~/Documents/flights.csv").to_string());
        assert_eq!(normalize_plot_path("/tmp/x.csv"), "/tmp/x.csv");
    }

    #[test]
    fn file_mentions_expand_with_csv_shape() {
        let dir = std::env::temp_dir();
        let csv = dir.join("llung-mention-test.csv");
        std::fs::write(&csv, "age,height\n30,170\n40,180\n").unwrap();

        let out = expand_file_mentions(&format!("plot @{} please", csv.display()));
        assert!(out.contains(csv.to_str().unwrap()), "{out}");
        assert!(out.contains("csv, 2 columns, 2 rows"), "{out}");

        // Agent mentions (@name) and non-files pass through untouched.
        assert_eq!(expand_file_mentions("@plotter hi"), "@plotter hi");
        assert_eq!(expand_file_mentions("@/no/such/file.csv ok"), "@/no/such/file.csv ok");

        std::fs::remove_file(&csv).ok();
    }
}
