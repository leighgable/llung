//! Minimal UniFFI binding generator for llung-ffi.
//!
//! `uniffi`'s own `cli` feature pulls clap, which the nix vendor set
//! does not carry, so this is a 40-line stand-in over the same
//! `bindgen` API (library mode: it reads the metadata out of the built
//! cdylib, no UDL file needed).
//!
//! Usage:
//!   cargo run -p llung-ffi --bin uniffi-bindgen -- \
//!       <path/to/libllung_ffi.(so|dylib|a)> <out-dir> [--language swift] [--format]

use std::path::PathBuf;

fn main() {
    match run() {
        Ok(()) => {}
        Err(e) => {
            eprintln!("uniffi-bindgen: {e}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut library: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut language = "swift".to_string();
    let mut try_format_code = false;

    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--language" => {
                language = it.next().ok_or("--language needs a value (swift|kotlin|python)")?
            }
            "--format" => try_format_code = true,
            "-h" | "--help" => return Err(usage()),
            other => {
                let path = PathBuf::from(other);
                if library.is_none() {
                    library = Some(path);
                } else if out_dir.is_none() {
                    out_dir = Some(path);
                } else {
                    return Err(format!("unexpected argument: {other}\n\n{}", usage()));
                }
            }
        }
    }

    let library = library.ok_or_else(|| format!("missing <library>\n\n{}", usage()))?;
    let out_dir = out_dir.ok_or_else(|| format!("missing <out-dir>\n\n{}", usage()))?;

    let library = camino::Utf8PathBuf::from_path_buf(library)
        .map_err(|p| format!("library path is not valid UTF-8: {}", p.display()))?;
    let out_dir = camino::Utf8PathBuf::from_path_buf(out_dir)
        .map_err(|p| format!("out-dir is not valid UTF-8: {}", p.display()))?;

    match language.as_str() {
        "swift" => generate(
            &uniffi_bindgen::bindings::SwiftBindingGenerator,
            &library,
            &out_dir,
            try_format_code,
        )?,
        "kotlin" => generate(
            &uniffi_bindgen::bindings::KotlinBindingGenerator,
            &library,
            &out_dir,
            try_format_code,
        )?,
        "python" => generate(
            &uniffi_bindgen::bindings::PythonBindingGenerator,
            &library,
            &out_dir,
            try_format_code,
        )?,
        "ruby" => generate(
            &uniffi_bindgen::bindings::RubyBindingGenerator,
            &library,
            &out_dir,
            try_format_code,
        )?,
        other => return Err(format!("unsupported language '{other}' (swift|kotlin|python|ruby)")),
    }

    println!("wrote {language} bindings to {out_dir}");
    Ok(())
}

/// `BindingGenerator` is not dyn-compatible, so the language dispatch
/// above calls this generic helper once per concrete generator.
fn generate<G: uniffi_bindgen::BindingGenerator>(
    generator: &G,
    library: &camino::Utf8Path,
    out_dir: &camino::Utf8Path,
    try_format_code: bool,
) -> Result<(), String> {
    uniffi_bindgen::library_mode::generate_bindings(
        library,
        None, // every component in the library
        generator,
        &uniffi_bindgen::EmptyCrateConfigSupplier,
        None, // no uniffi.toml override
        out_dir,
        try_format_code,
    )
    .map_err(|e| format!("{e}"))?;
    Ok(())
}

fn usage() -> String {
    "usage: uniffi-bindgen <library> <out-dir> [--language swift|kotlin|python|ruby] [--format]"
        .to_string()
}
