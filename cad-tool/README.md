# llung-cad

The interpreter environment behind the agent's `cad` tool: build123d
(OpenCascade B-rep CAD), manifold3d + trimesh (mesh booleans for existing
STL files) and the `llung_cad` helpers (`src/llung_cad`).

* Separate uv project with its own `uv.lock`: build123d's pins never touch
  the trainer env (`../pyproject.toml`) or the lean repl python
  (`../python-tool`). OCP (OpenCascade bindings) only exists as PyPI
  wheels, so it comes in through uv2nix.
* Nix: `cadFor` in `../flake.nix` builds the venv and exposes it as
  `cad-python` (a distinct name, like `torch-python`). It is on the PATH of
  the research devShell, `llung-research` and `llung-cad`.
  `nix shell .#cad-python` for the interpreter alone.
* Agent side: `Interp::Cad` in `llung/crates/agent/src/sandbox/repl.rs`.
  Each session starts with `from build123d import *; from llung_cad import *`.
  Models go to `$LLUNG_RUNS_DIR/cad/`.

After changing dependencies: `uv lock` here, `git add`, `direnv reload`.

Quick check outside the sandbox:

    LLUNG_RUNS_DIR=/tmp/cad cad-python -c "from build123d import *; from llung_cad import *; save(Box(10, 20, 30), 'demo')"
