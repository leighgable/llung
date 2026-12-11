# Experiment OCI Images with `dockerTools.buildLayeredImage`

## Goal

Add reproducible flake packages that turn an experiment plus its pinned Python
runtime into an OCI/Docker image. Use the self-contained MUX-CMHC looping
language model as the first example:

```bash
nix build .#mux-cmhc-image-cpu
docker load -i result
docker run --rm -v "$PWD/runs:/runs" llung/mux-cmhc:cpu
```

The image runs the trainer in the foreground, writes one run under `/runs`,
and leaves the existing host/agent workflow unchanged. ROCm is a second image
variant using the same code and config. NVIDIA/CUDA is a third variant for
cloud GPUs, built from nixpkgs' prebuilt `torch-bin` wheel (Phase 4b).

This plan targets **training and `check`**, not an inference HTTP service. No
inference server exists in `experiments/` today. Checkpoints, datasets, and host
paths must not be baked into the first images.

## Current-state findings

| Finding | Evidence | Container consequence |
|---|---|---|
| The flake already builds CPU and ROCm Torch environments | `flake.nix`: `researchFor`, `mkPythonSets`, `torch-python`, `torch-python-cpu` | Reuse these environments; do not create a Dockerfile, pip install step, or second dependency resolver. |
| Experiment code is not an installed Python package | `experiments/core/cli.py` inserts `core/` into `sys.path`; `core/train.py` adds `experiments/` and plug-in directories | Copy a curated source tree to a fixed `/opt/llung/experiments` path and invoke the existing CLI. A package/import rewrite is unnecessary and risky for the first implementation. |
| Plug-in loading deliberately supports flat files and source snapshots | `core/train.py`: `_load_file`, `local_sources`, `search_path`; `models/residual.py`: synthetic `_llung_models` package | Preserve file layout and dynamic loading. Include `codetok/tokenizer.json`, sibling model modules, and vendored einops. |
| Config path and output directory are coupled | `core/train.py:execute`: `run_dir = config_path.parent` | A config baked under read-only `/opt` would make training fail. Add an explicit output/run directory before writing the image definition. |
| Runs already have a good container-friendly IPC contract | `metrics.csv`, TensorBoard events, `checkpoints/`, `PID`, `DONE`/`FAILED` in `core/train.py` | Run in the foreground as PID 1 and mount `/runs`; do not use detached `launch` inside a container. |
| `LLUNG_RUNS_DIR` already controls run discovery | `core/cli.py:runs_dir` | Set it to `/runs` so `status`, `ls`, and `stop` work without host home/config files. |
| The example can be fully offline | The local `mux-cmhc-smoke` config uses `models/latent_lm.py:MuxLM`, `residual: cmhc`, eager attention, and `tasks/program_trace.py:ProgramTrace` | Bake code, config, and tokenizer only. No dataset or pretrained weight download is needed. |
| New model files are ignored by default | `.gitignore` contains `experiments/models/*` | New architectures can silently disappear from a Git flake source. Narrow this rule and test image builds from a clean checkout. |
| Runtime and development dependencies are currently one environment | Root `pyproject.toml` includes trainer, test, reporting, and preparation dependencies | Reuse it initially for correctness. Split dependency profiles only after the first image works. |
| ROCm setup is host-specific | `flake.nix` fixes `gfxVersion = "11.5.0"`; research shells add ROCm variables | Build a separate ROCm image and document device/group requirements. The image contains user-space libraries, not the AMD kernel driver. |
| No NVIDIA backend exists | `mkPythonSets` picks `torchWithRocm` or `torch`; `backend` is an unchecked string (a typo silently means CPU) | Add `backend = "cuda"` using `python.pkgs.torch-bin`; validate `backend` with `lib.assertOneOf`. |
| Pinned nixpkgs already ships matching prebuilt CUDA wheels | `torch-bin` 2.15.0 (`+cu132`, cp314), `triton-bin` 3.9.0, `torchvision-bin` 0.29.2 — same versions as `uv.lock`; `cudaPackages` 13.5 = `cuda-bindings` 13.5.0 in `uv.lock` | No source CUDA build. Swap them in through `hacks.nixpkgsPrebuilt`, exactly like ROCm torch. |
| CUDA packages are unfree | Evaluating `torch-bin` needs unfree `cudnn`, `libcublas`, `cuda_*`, `libcusparse_lt`, `libnvshmem`, `triton`, `torch`, … | Scope `allowUnfreePredicate` to the CUDA nixpkgs instance only, so CPU/ROCm/app derivations keep identical hashes. |
| Nix glibc ignores the host `ld.so.cache` | `torch-bin` leaves `libcuda.so.1` unresolved (`autoPatchelfIgnoreMissingDeps`), expects `/run/opengl-driver/lib` | The NVIDIA container toolkit injects the driver into FHS paths (`/usr/lib64`, `/usr/lib/x86_64-linux-gnu`, `/usr/local/nvidia/lib64`, …). The CUDA image needs an `exec` shim that finds `libcuda.so.1` and sets `LD_LIBRARY_PATH`/`TRITON_LIBCUDA_PATH`. |
| Triton JIT needs a C compiler at run time | Flake comment: "triton's JIT uses gcc too"; `prefix` kernels and `torch.compile` are Triton | The planned `copyToRoot` (bash/coreutils/cacert) cannot run any Triton kernel. GPU images need `gcc` and `CC`. |

## Design decisions

1. **One generic image builder, many declarative experiment configs.** Model
   architecture stays in YAML/Python; Nix selects config, source, backend, and
   image metadata.
2. **Reuse the uv2nix environment exactly as built for host research.** This
   prevents image-only dependency differences and keeps the existing Torch
   override logic in one place.
3. **Keep the dynamic plug-in system unchanged.** A proper Python package and
   import cleanup can follow later, but must not gate container support.
4. **Separate immutable inputs from mutable output.** `/opt` and `/nix/store`
   are read-only inputs; `/runs`, `/cache`, and `/tmp` are writable.
5. **Use foreground `run`, not `launch`.** Docker stop sends SIGTERM directly
   to Python, whose existing handler writes `FAILED`. No supervisor is needed.
6. **Build CPU first, then ROCm, then CUDA.** All use the same layered-image
   builder; no build requires Docker or a GPU. Runtime GPU validation is a
   separate step. The CUDA variant must not change any existing derivation
   hash (see Phase 4b "Isolation guarantee").
7. **No checkpoint resume in phase 1.** The engine currently starts fresh and
   rewrites run state. Use one empty output directory per run.

## Proposed file layout

```text
experiments/
  configs/
    mux-cmhc.yaml             # canonical, resolved, self-contained experiment
nix/
  experiment-source.nix       # curated runtime source selection
  experiment-image.nix        # reusable buildLayeredImage function
flake.nix                     # wires backends and package outputs
scripts/
  smoke-experiment-image.sh   # Docker load/check/run assertions
EXPERIMENT-CONTAINER-PLAN.md
```

Do not add a `Dockerfile`; it would bypass the pinned Nix closure and produce a
second build path.

## Phase 1 — Small trainer refactor: config input vs run output — ✅ DONE

> **Status: implemented and tested.** `experiments/core/train.py`,
> `experiments/core/cli.py`, `experiments/core/tests/test_train.py`,
> `experiments/core/tests/test_cli.py`. Core suite: 98 passed (80 existing +
> 18 new). Also smoke-tested with the Nix `torch-python` interpreter, a
> read-only config directory and `PYTHONDONTWRITEBYTECODE=1`. See
> "Implementation notes" below for details beyond the original spec, including
> the TensorBoard part of Phase 1b.

### CLI/API change

Add an optional `--run-dir PATH` to the foreground `run` command:

```bash
python experiments/core/cli.py run /opt/llung/config.yaml \
  --run-dir /runs/mux-cmhc --device cpu
```

Thread it through as:

```python
train.execute(config_path, mode=None, device=None, run_dir=None)
```

Behavior:

- Omitting `--run-dir` preserves current behavior exactly: output remains next
  to `config.yaml`.
- With `--run-dir`, load plug-ins relative to the **original config**, then the
  existing `experiments/` search path. Do not resolve them relative to the
  copied output config.
- Create the requested run directory and write all existing artifacts there.
- Copy the fully merged config, including CLI mode/device overrides, to
  `<run-dir>/config.yaml` so `status`, `ls`, checkpoints, and provenance remain
  self-describing.
- Refuse an external run directory that already contains `config.yaml` or run
  sentinels. This prevents accidental checkpoint/metrics destruction. A rerun
  gets a new `--run-dir`; resume is a separate feature.
- Keep `meta.json.resolved_config`, `meta.json.sources`, `src/`, checkpoints,
  and sentinel semantics unchanged.
- Leave `new`, `check`, `launch`, and host sandbox behavior unchanged in this
  phase. `launch --run-dir` can be added later if needed.

### Tests

Extend `experiments/core/tests/test_cli.py` and/or `test_train.py`:

- External output receives `config.yaml`, `metrics.csv`, checkpoints, and
  `DONE`; the source config directory receives no output.
- Existing no-option runs still pass unchanged.
- Relative `models/...` and `tasks/...` factories resolve from the baked source
  tree, not from `/runs`.
- Existing external output is rejected before deleting `DONE`/`FAILED` or
  truncating metrics.
- `--device` and `--mode` are reflected in the copied resolved config.
- SIGTERM still produces `FAILED` in the explicit output directory.

### Implementation notes (as built)

- `train.execute(config, mode=None, device=None, run_dir=None)`. A `run_dir`
  equal to the config's own directory counts as the legacy in-place run, so
  reruns there still clear stale sentinels.
- `train.claim_run_dir` refuses with `train.RunDirInUse` (a `ValueError`) before
  anything is written if the directory holds any of `config.yaml`,
  `metrics.csv`, `meta.json`, `train.log`, `PID`, `DONE`, `FAILED`,
  `checkpoints/`, `src/` or `events.out.tfevents.*`. Unrelated files (a
  `.keep`, an empty Docker mount) are allowed. It then creates `PID` with
  `O_EXCL`, so two containers racing for one directory cannot both start.
  `cli.py run` reports the error and exits 1 without writing `FAILED`, because
  the directory is not this run's.
- `config.yaml` in the run dir is `yaml.safe_dump` of the merged config
  (defaults + `--mode`/`--device`), written right after parsing. It equals
  `meta.json.resolved_config` and passes `cli.py check` on its own. If the
  config does not parse, the original is copied verbatim next to `FAILED`.
- `meta.json` gains `run_dir`; `config` stays the original config path.
- `new`, `check`, `launch`, `status`, `ls`, `stop` unchanged.
- Interpreter bytecode (`__pycache__`) may still appear next to plug-ins on a
  writable host checkout; images avoid it with `PYTHONDONTWRITEBYTECODE=1`
  and a read-only `/opt`.

## Phase 1b — TensorBoard in every container — ✅ trainer/CLI part DONE

Training already wrote TensorBoard scalars (one point per metrics row: epoch,
generation or RL step). Three things were missing for watching a cloud run
from a laptop:

1. **Liveness.** `SummaryWriter` only flushed every 120 s.
   `Runner.log` now calls `tb.flush()` after each row, the same rule as
   `metrics.csv`. *(Done; test reads scalars via `EventAccumulator` while the
   run is still going.)*
2. **A server.** `cli.py board [DIR] [--host H] [--port P] [--reload S]`
   `exec`s `python -m tensorboard.main --logdir DIR` (default: the runs
   directory), so TensorBoard keeps the PID and receives `docker stop`
   directly. The default bind is `127.0.0.1:6006`; `LLUNG_BOARD_HOST` and
   `LLUNG_BOARD_PORT` override it. `tensorboard` is already in every
   `torch-python*` environment (root `pyproject.toml`), so it adds nothing
   to the image closure. *(Done; test serves a finished run over HTTP.)*
3. **One-container providers.** `cli.py run … --board` (or `LLUNG_BOARD=1`)
   starts TensorBoard as a child of the trainer over the run's **parent**
   directory (`/runs`, so sibling runs can be compared) and terminates it
   when the run ends, including on SIGTERM. A TensorBoard failure, such as
   the port already being in use, never fails training. *(Done; test checks
   `/data/runs` while training, then SIGTERM → `FAILED` + board gone.)*

Container wiring (Phase 4, applies to `cpu`, `rocm` and `cuda` images alike):

```nix
Env = [
  # … Phase 4 list …
  "LLUNG_BOARD=1"            # every `run` serves TensorBoard; -e LLUNG_BOARD=0 disables
  "LLUNG_BOARD_HOST=0.0.0.0" # inside the container; the HOST decides exposure
  "LLUNG_BOARD_PORT=6006"
];
ExposedPorts = { "6006/tcp" = { }; };
```

Security rule: TensorBoard has no authentication. Always publish it on host
loopback only (`-p 127.0.0.1:6006:6006`) and reach it through SSH. Never use
`-p 6006:6006` on a cloud VM, and never use a provider's public port
without the provider's own auth in front.

Document in Phase 5 / `experiments/README.md` (laptop side):

```bash
# on the GPU VM: training + live board in one container
docker run --rm --gpus all --ipc=host -p 127.0.0.1:6006:6006 \
  -v "$PWD/runs:/runs" llung/mux-cmhc:cuda \
  run /opt/llung/config.yaml --run-dir /runs/cuda-01 --device cuda

# on the laptop
ssh -N -L 6006:127.0.0.1:6006 user@gpu-vm   # then open http://localhost:6006

# board that outlives runs (sidecar, same image, read-only runs)
docker run -d --name llung-board -p 127.0.0.1:6006:6006 \
  -v "$PWD/runs:/runs:ro" llung/mux-cmhc:cuda board /runs

# after the VM is gone: pull the runs, view locally
rsync -a user@gpu-vm:runs/ ./cloud-runs/ && torch-python experiments/core/cli.py board ./cloud-runs
```

With the sidecar, start training containers with `-e LLUNG_BOARD=0` so two
servers do not compete for port 6006. Granularity is one point per epoch, so
for long jobs choose `train.batches_per_epoch` to give an epoch every few
minutes. Per-optimizer-step TensorBoard scalars (`train.tb_every`) are a
possible later addition and are not needed for the first images.

## Phase 2 — Canonical MUX-CMHC experiment config — ✅ DONE

> **Status: implemented.** `experiments/configs/mux-cmhc.yaml`,
> `experiments/core/tests/test_configs.py`, `.gitignore`. Core suite: 102
> passed. Full CPU run of the canonical config with `--run-dir`: `DONE` in
> 52 s. It has the same 33 `metrics.csv` columns as `mux-cmhc-smoke`, and the
> loss curve matches (val 121 → 56 → 43, vs smoke 118 → 56).
> See "Implementation notes" at the end of this phase.

Create `experiments/configs/mux-cmhc.yaml` from the working local
`mux-cmhc-smoke` run, resolving harness defaults rather than depending on a
run under `~/.local/share`.

Retain the important experiment choices:

```yaml
mode: pretrain
device: auto
model:
  factory: models/latent_lm.py:MuxLM
  objective: mux
  d_model: 256
  n_layers: 4
  n_heads: 4
  attn_impl: eager
  n_latents: 4
  loop_sampler: poisson
  loop_mean: 4
  loop_min: 1
  loop_max: 8
  residual: cmhc
  residual_opts:
    n: 3
    gamma: 0.9
    num_fracs: 1
    num_model_layers: 4
    stream_embed: true
    reduce: sum
  nextlat:
    enabled: true
    inject: true
task:
  factory: tasks/program_trace.py:ProgramTrace
  steps: 4
  val_size: 64
```

Copy the complete working training, NextLat, monitor, and remaining model
settings from that run; the excerpt above is not a replacement config. Keep
`attn_impl: eager` initially so the same config validates both backends without
Triton autotuning. `device: auto` selects CPU in the CPU environment and ROCm
through Torch's `cuda` API in the ROCm environment.

This is a toy integration image, not a claim that three epochs constitute a
research result. Larger experiments reuse the builder with another config and
read-only data/weight mounts.

Also remove the broad `experiments/models/*` ignore rule. Rely on the existing
`__pycache__/` rule for generated files. Only intentional, tracked source files
should enter flake images.

### Implementation notes (as built)

- **Config.** It is the smoke run's config, plus the harness defaults that
  matter (`init` with explicit nulls) and the task defaults that are pinned
  (`modulus: 100`, `ops: "+-*"`). GA/RL-only `train` keys are left to
  `merge_config`. The header documents usage and notes that `--run-dir` is
  mandatory in practice.
- **`test_configs.py`.** It runs for every `experiments/configs/*.yaml`:
  - no host paths (`/`, `~`, `/home/`, `/nix/store/`);
  - every plug-in source the experiment loads (`Experiment.sources`, i.e.
    the same set as `run_dir/src/`) is tracked by git, which is exactly what
    a flake source contains (skipped outside a git checkout);
  - `check` passes on CPU. The only tolerated warning is the known dead
    `*.residual_scale` parameter (`models/cmhc.py`: "legacy, unused in
    v18"); any other warning fails. Once that parameter is deleted or
    used, drop `KNOWN_DEAD` from the test.
- **`.gitignore`.** The `experiments/models/*` rule is removed. The 22 `.pyc`
  files that were tracked despite `__pycache__/` are now untracked
  (`git rm --cached`; still on disk), so test runs no longer dirty the tree
  or change the flake source hash.
- **Found while narrowing the rule.** Tracked
  `core/tests/test_saccade_phases.py` imports `models/saccade_training.py`,
  which was ignored and is still untracked. A clean checkout fails that test
  module at import. This is the silent-loss problem the rule change targets.
  Commit `saccade_training.py` (or move the test) before Phase 6's
  clean-checkout run. The mux-cmhc image does not depend on it.
- **Newly visible untracked files** (for the owner to decide, not committed
  here): `models/{fae,fovea,saccade,saccade_training}.py` and the
  `models/*.md` notes.

## Phase 3 — Curated experiment source derivation — ✅ DONE

> **Status: implemented and verified.** `nix/experiment-source.nix`, plus the
> `experimentSourceFor` helper and the `mux-cmhc-source` output in `flake.nix`.
> `nix build .#mux-cmhc-source` produces a 1.3 MB tree (34 files). A CPU
> `check` AND a full 3-epoch `run --run-dir` from the read-only store path
> both succeed: same `val_loss` (500.56 for check; 121→56→43 for the run) as
> the repo-path Phase 2 results, and the `run_dir/src/` snapshot captures the
> expected 18 files including `tokenizer.json`. Existing flake outputs are
> unchanged. See "Implementation notes" at the end of this phase.

Implement `nix/experiment-source.nix` with an explicit fileset. Include only
runtime files:

- `core/cli.py`, `core/train.py`, `core/monitor.py`, and `core/tasks.py`;
- required `models/**/*.py` and `models/_vendor/**`;
- `tasks/**/*.py`;
- `codetok/__init__.py` and `codetok/tokenizer.json`;
- `configs/*.yaml` selected by the image.

Exclude:

- `runs/`, checkpoints, metrics, logs, and `.llung-watch-requests.jsonl`;
- tests, Hypothesis databases, `__pycache__`, and `.pyc`;
- papers, Markdown notes, preparation scripts, and unrelated experiment code
  where practical.

The builder can start with a common source set for all experiments. If a model
adds a non-Python resource, expose it through the existing `__snapshot__`
mechanism and add that resource to the source fileset. Add a comment explaining
that dynamic imports cannot be inferred reliably by Nix.

Use a derivation that installs the tree at:

```text
/opt/llung/experiments/
/opt/llung/config.yaml
```

Keep that derivation separate from `pythonEnv` so source/config edits replace a
small image layer while Torch dependency layers remain stable.

### Implementation notes (as built)

- **Signature.** `nix/experiment-source.nix` is a function
  `{ pkgs, config, lib ? pkgs.lib }` → derivation. `config` is the YAML file
  installed as `/opt/llung/config.yaml`; the experiments tree lives at
  `/opt/llung/experiments/`. `flake.nix` wires it through
  `experimentSourceFor = system: config: import ./nix/experiment-source.nix
  { inherit (sharedFor system) pkgs; inherit config; }`, and exposes
  `mux-cmhc-source = experimentSourceFor system ./experiments/configs/mux-cmhc.yaml`.
  Phase 4's `experimentImageFor` will call `experimentSourceFor` to get its
  `experimentRoot`.
- **Explicit, enumerated fileset** (`lib.fileset`), not a `models/*.py` glob:
  a glob would pull untracked `fae.py`/`saccade*.py` in from a dirty tree and
  silently grow the image. The models included are exactly the mux-cmhc import
  graph (`latent_lm`, `transformer`, `residual`, `cmhc`, `feedback`,
  `hres_capture`, `next_latent_mux`), plus `core/{cli,train,monitor,tasks}.py`,
  `tasks/program_trace.py`, `codetok/{__init__.py,tokenizer.json}`, and
  `_vendor/einops`. The einops **test-suite** is subtracted
  (`fs.difference`): it would otherwise reference tf/flax/paddle test imports.
- **Confirms the fileset is complete.** The store-path `run`'s `src/` snapshot
  (the engine's own record of every file the plug-ins actually imported) is a
  strict subset of the baked tree — nothing the model loaded is missing.
- **Comment in the file** states that Nix cannot infer the plug-in graph
  (string factories, `importlib`, the `_llung_models` synthetic package,
  `__snapshot__` resources), so a new architecture or non-Python resource
  must be added to the fileset by hand. The clean-checkout build and the smoke
  script (phase 6) are the backstops.
- **`runCommandLocal`** (a trivial `cp`), platform-independent, so
  `mux-cmhc-source` is exposed for all systems even though the paired Torch
  env and the images are `x86_64-linux`.
- **Not covered here:** `core/saccade_phases.py` is deliberately excluded (a
  separate active-vision arc; imports the untracked `models/saccade_training.py`
  and is unrelated to mux-cmhc).

## Phase 4 — Reusable `buildLayeredImage` function — ✅ DONE (CPU)

> **Status: implemented and verified on CPU.** `nix/experiment-image.nix`, the
> `experimentImageFor` helper and the `mux-cmhc-image-cpu` output in
> `flake.nix`. `nix build .#mux-cmhc-image-cpu` produces a 1.3 GB tarball with
> no Docker or GPU. Loaded into Docker and exercised end to end as non-root
> (uid 1000): image config matches the spec (entrypoint, Cmd, numeric user,
> volumes, env, labels, `StopSignal`); `check`, the default training `run`
> (`DONE`, loss 121→56→43, checkpoints + `src/` snapshot in the mounted
> `/runs`), `status`, `ls`, live TensorBoard over a published
> `127.0.0.1:PORT`, `docker stop`→SIGTERM→`FAILED` (~1 s), and the
> occupied-run-dir refusal all behave as designed. The `rocm` and `cuda`
> outputs are deferred to phases 4b/6. See "Implementation notes" at the end
> of this phase.

Implement `nix/experiment-image.nix` as a function taking approximately:

```nix
{
  name,
  tag,
  pythonEnv,
  experimentRoot,
  defaultConfig ? "/opt/llung/config.yaml",
  defaultRunDir,
  backend ? "cpu",
  gfxVersion ? null,
  sourceRevision ? "dirty",
}
```

Wire it in `flake.nix` through a per-system `experimentImageFor` helper. That
helper obtains `pkgs` from `sharedFor` and `python_torch` from
`researchFor system backend`, ensuring the image and `torch-python*` packages
share Torch construction.

Illustrative package wiring:

```nix
mux-cmhc-image-cpu = experimentImageFor system {
  name = "llung/mux-cmhc";
  tag = "cpu";
  backend = "cpu";
  config = ./experiments/configs/mux-cmhc.yaml;
  defaultRunDir = "/runs/mux-cmhc";
};

mux-cmhc-image-rocm = experimentImageFor system {
  name = "llung/mux-cmhc";
  tag = "rocm";
  backend = "rocm";
  config = ./experiments/configs/mux-cmhc.yaml;
  defaultRunDir = "/runs/mux-cmhc";
  gfxVersion = "11.5.0";
};

mux-cmhc-image-cuda = experimentImageFor system {
  name = "llung/mux-cmhc";
  tag = "cuda";
  backend = "cuda";
  config = ./experiments/configs/mux-cmhc.yaml;
  defaultRunDir = "/runs/mux-cmhc";
};
```

Expose these only for `x86_64-linux` initially. Keep evaluation on Darwin and
other systems lazy and unchanged.

### Image construction

Use the pinned nixpkgs API directly:

```nix
pkgs.dockerTools.buildLayeredImage {
  inherit name tag;
  maxLayers = 100;
  copyToRoot = [
    pythonEnv
    experimentRoot
    pkgs.bash
    pkgs.coreutils
    pkgs.cacert
  ];
  extraCommands = ''
    mkdir -p runs data cache/triton home/llung tmp
    chmod 0777 runs data cache cache/triton home/llung
    chmod 1777 tmp
  '';
  config = {
    Entrypoint = [
      "${pythonEnv}/bin/python"
      "/opt/llung/experiments/core/cli.py"
    ];
    Cmd = [
      "run" "/opt/llung/config.yaml"
      "--run-dir" defaultRunDir
    ];
    WorkingDir = "/opt/llung";
    User = "1000:1000";
    StopSignal = "SIGTERM";
    Env = [
      "HOME=/home/llung"
      "LLUNG_RUNS_DIR=/runs"
      "PYTHONDONTWRITEBYTECODE=1"
      "PYTHONUNBUFFERED=1"
      "HF_HUB_OFFLINE=1"
      "TRANSFORMERS_OFFLINE=1"
      "XDG_CACHE_HOME=/cache"
      "TRITON_CACHE_DIR=/cache/triton"
      "TRITON_CACHE_AUTOTUNING=1"
      "TMPDIR=/tmp"
      "PATH=${pythonEnv}/bin:${pkgs.coreutils}/bin:${pkgs.bash}/bin"
      # TensorBoard (Phase 1b): every `run` serves the board on 6006
      "LLUNG_BOARD=1"
      "LLUNG_BOARD_HOST=0.0.0.0"
      "LLUNG_BOARD_PORT=6006"
    ] ++ lib.optional (gfxVersion != null)
      "HSA_OVERRIDE_GFX_VERSION=${gfxVersion}";
    ExposedPorts = { "6006/tcp" = { }; };  # publish as 127.0.0.1:6006 only
    Volumes = {
      "/runs" = { };
      "/data" = { };
      "/cache" = { };
    };
    Labels = {
      "org.opencontainers.image.title" = name;
      "org.opencontainers.image.revision" = sourceRevision;
      "dev.llung.experiment.backend" = backend;
    };
  };
}
```

The exact Nix syntax can be adjusted during implementation; these are the
required semantics. Keep `created` at the deterministic default rather than
`"now"`. Do not include a Nix database or Nix itself in the runtime image.

Why these details matter:

- Direct Python `Entrypoint` preserves signal handling and makes every normal
  CLI command available by overriding `Cmd`.
- Numeric non-root UID works without building `/etc/passwd`; `HOME` avoids user
  database lookups in libraries.
- Writable cache locations prevent Python, Triton, and plotting libraries from
  trying to write into `/nix/store` or `/opt`.
- Offline flags make accidental network attempts fail immediately. Preparation
  scripts and downloads stay outside training images.
- `buildLayeredImage` keeps large stable dependencies in separate layers; it
  does not by itself reduce the Torch/ROCm closure size.
- Default `run-dir` is fixed for simple use. Another run uses an overridden
  command with a new output path.

GPU images (`rocm`, `cuda`) additionally need, in `copyToRoot`/`Env`:

- `pkgs.gcc` and `CC=${pkgs.gcc}/bin/cc` — Triton compiles a small C launcher
  per kernel; without it every `prefix` kernel and `torch.compile` call fails.
  `attn_impl: eager` hides this in the toy config only.
- For multi-GB images prefer `dockerTools.streamLayeredImage` (a script that
  streams the tarball: `./result | docker load`, or
  `./result | skopeo copy docker-archive:/dev/stdin docker://…`). It avoids a
  second multi-GB tarball in the Nix store. Same arguments otherwise.

### Implementation notes (as built)

- **`contents`, not `copyToRoot`.** The pinned nixpkgs'
  `dockerTools.buildLayeredImage` (via `streamLayeredImage`) takes `contents`;
  `copyToRoot` is rejected (`unexpected argument`). Same effect: each store
  path's tree is laid at `/`. `includeNixDB` defaults false, so no Nix
  database or Nix binary enters the image, as required.
- **`experiment-image.nix` signature** is `{ pkgs, lib?, name, tag, pythonEnv,
  experimentRoot, defaultConfig?, defaultRunDir, backend?, gfxVersion?,
  sourceRevision? }`. `flake.nix`'s `experimentImageFor system { name, tag,
  config, defaultRunDir, backend?, gfxVersion? }` supplies `pythonEnv =
  (researchFor system backend).python_torch` and `experimentRoot =
  experimentSourceFor system config`, so the image and `torch-python*` share
  one Torch construction. `sourceRevision = self.rev or self.dirtyRev or
  "dirty"` (the test image was labelled `…-dirty`, as expected for an
  uncommitted tree).
- **`PATH`** is built with `lib.makeBinPath [ pythonEnv coreutils bash ]`
  (plus `gcc` on GPU), rather than hand-joined.
- **gcc/CC gating.** `gpu = backend != "cpu"`. The CPU image (eager attention,
  no Triton) stays gcc-free; `rocm`/`cuda` add `pkgs.gcc` to `contents`/`PATH`
  and set `CC`. Verified only by construction on CPU; the Triton toolchain is
  a phase-6 GPU-runtime check.
- **Config path resolves through the symlink.** In-container, `cli.py` reports
  the config as the `…-llung-experiment-source` store path (both
  `/opt/llung/config.yaml` and `/opt/llung/experiments` are store symlinks).
  Plug-ins still resolve, because `EXPERIMENTS` derives from the CLI file's
  own location. No behavioural difference.
- **`x86_64-linux` only**, via `lib.optionalAttrs (system == "x86_64-linux")`
  around the image output; Darwin/other systems are untouched and lazy.
- **`maxLayers = 100`; `created` left at the deterministic epoch default.**
- **Not yet done here:** `streamLayeredImage` (plan suggests it for the
  multi-GB GPU images) — the CPU image uses `buildLayeredImage` and a 1.3 GB
  tarball loads fine. Revisit when wiring `cuda` in phase 4b/6.

## Phase 4b — NVIDIA/CUDA backend via `torch-bin` — ⚠️ IMPLEMENTED, NOT TESTED

> **Status: implemented; builds and GPU runtime deliberately NOT exercised**
> (owner is running a CPU experiment on this machine and asked to avoid the
> multi-GB CUDA closure build). `flake.nix` (`mkPythonSets` gains the `cuda`
> backend; `cudaUnfree`; `torch-python-cuda`, `python-env-cuda`,
> `mux-cmhc-image-cuda` outputs on `x86_64-linux`) and `nix/experiment-image.nix`
> (the libcuda-finding entrypoint shim, NVIDIA env, CUDA labels).
>
> Verified by **evaluation only** (no `nix build`): all three CUDA outputs
> produce valid `drvPath`s — so the `torch-bin` / `triton-bin` /
> `torchvision-bin` swap, the scoped `allowUnfreePredicate`, and the
> `torchFrom.version == uv.lock` assert all pass. The isolation guarantee was
> checked mechanically: `default`, `torch-python`/`-cpu`, `python-env`/`-cpu`,
> `llung-research`/`-cpu`, `mux-cmhc-image-cpu`/`-rocm`, and all three
> devShells have **byte-for-byte identical `drvPath`s** before and after this
> change.
>
> **Remaining (needs an NVIDIA host):** `nix build .#mux-cmhc-image-cuda`
> (expect ~5–8 GB, first build fetches/patches `torch-bin` locally), the CUDA
> acceptance test (`torch.__version__` `2.15.0+cu132`, `torch.version.cuda`,
> `torch.cuda.is_available()`, device name, one bf16 matmul, one `@triton.jit`
> kernel), the smoke config on `--device cuda`, and a private-registry push.
> See "Implementation notes" at the end of this phase.

### What `torch-bin` is (and is not)

`python314Packages.torch-bin` is **the full upstream PyTorch CUDA wheel**
(`torch-2.15.0+cu132-cp314`), autopatchelf'd against nixpkgs `cudaPackages`.
It is not a smaller subset of PyTorch. The gain is no source CUDA build
(hours, several GB of build-time CUDA toolkit, rarely cached) — not a small
image. The runtime closure still carries cuDNN, cuBLAS, NCCL, cuSPARSELt,
NVSHMEM, NVRTC, etc. (expect roughly 5–8 GB uncompressed; measure with
`nix path-info -Sh`). It is binary-only (`sourceProvenance =
binaryNativeCode`) and unfree, and Hydra does not build it, so the first build
fetches and patches locally.

The kernel driver and `libcuda.so.1` never enter the image; the host's NVIDIA
container toolkit injects them. CUDA 13.x user space needs a host driver of
branch R580 or newer — check `nvidia-smi` on the target provider before
building for it.

### Python-set recipe (`flake.nix`)

Extend `mkPythonSets` with a third backend. All CUDA-specific changes are
guarded by `backend == "cuda"`, so the CPU and ROCm sets evaluate to the same
derivations as today.

```nix
# Unfree names required by torch-bin/triton-bin/torchvision-bin on the
# pinned nixpkgs (found by evaluating with a tracing predicate). A nixpkgs
# bump that adds one fails eval loudly, naming the package.
cudaUnfree = [
  "torch" "triton" "torchvision"
  "cccl" "cudnn" "cuda_compat" "cuda_crt" "cuda_cudart" "cuda_cupti"
  "cuda_nvcc" "cuda_nvml_dev" "cuda_nvrtc" "cuda_profiler_api"
  "libcublas" "libcudla" "libcufft" "libcufile" "libcusolver"
  "libcusparse" "libcusparse_lt" "libnvfatbin" "libnvjitlink"
  "libnvshmem" "libnvvm"
];

mkPythonSets =
  system: backend:
  assert lib.assertOneOf "backend" backend [ "cpu" "rocm" "cuda" ];
  let
    pkgs = import nixpkgs (
      {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
      }
      # Only the CUDA instance is unfree-enabled; cpu/rocm import exactly
      # as before (no `config` attr at all) → unchanged hashes.
      // lib.optionalAttrs (backend == "cuda") {
        config.allowUnfreePredicate = drv: lib.elem (lib.getName drv) cudaUnfree;
      }
    );
    python = pkgs.python314;
    hacks = pkgs.callPackage pyproject-nix.build.hacks { };
    isCuda = backend == "cuda";

    torchFrom =
      if backend == "rocm" then python.pkgs.torchWithRocm
      else if isCuda then python.pkgs.torch-bin
      else python.pkgs.torch;

    # cpu/rocm: drop every NVIDIA wheel. cuda: still drop the PyPI
    # nvidia-*/cuda-toolkit library wheels (torch-bin links nixpkgs
    # cudaPackages via RPATH) but keep cuda-bindings (+ cuda-pathfinder)
    # from uv.lock — torch-bin lists it as a runtime dependency.
    dropNvidia =
      name:
      lib.hasPrefix "nvidia-" name
      || (if isCuda then name == "cuda-toolkit" else lib.hasPrefix "cuda-" name);
    stripDeps =
      old:
      (old.passthru or { })
      // {
        dependencies = lib.filterAttrs (n: _: !dropNvidia n) (old.passthru.dependencies or { });
      };

    projectOverlay = final: prev: {
      prefix = /* unchanged */;
      torch =
        assert lib.assertMsg (torchFrom.version == prev.torch.version)
          "nixpkgs torch ${torchFrom.version} != uv.lock torch ${prev.torch.version}";
        (hacks.nixpkgsPrebuilt { from = torchFrom; prev = prev.torch; }).overrideAttrs (old: {
          passthru = stripDeps old;
        });
      torchvision = /* cpu/rocm: unchanged expression (see review note R2) */
        if isCuda then
          hacks.nixpkgsPrebuilt { from = python.pkgs.torchvision-bin; prev = prev.torchvision; }
        else /* existing expression */;
    }
    // lib.optionalAttrs isCuda {
      # nixpkgs' triton-bin (= uv.lock 3.9.0) symlinks nixpkgs ptxas and
      # falls back to /run/opengl-driver/lib for libcuda; the PyPI wheel
      # shells out to `ldconfig -p`, which a Nix image does not have.
      triton = hacks.nixpkgsPrebuilt { from = python.pkgs.triton-bin; prev = prev.triton; };
    };
  in
  /* unchanged */;
```

`researchFor` needs no structural change: `researchFor system "cuda"` yields
`python_torch`/`torch-interp`; `gfxVersion` stays ROCm-only. New outputs,
exposed only on `x86_64-linux` (`torch-bin` wheels in the pinned hashes are
x86_64 first; aarch64-linux/GH200 can follow):

```nix
packages = forAllSystems (system: { /* existing, untouched */ }
  // lib.optionalAttrs (system == "x86_64-linux") {
    torch-python-cuda = (researchFor system "cuda").torch-interp;
    python-env-cuda = (mkPythonSets system "cuda").mkVirtualEnv "llung-env" workspace.deps.default;
    mux-cmhc-image-cuda = experimentImageFor system { /* see Phase 4 */ };
  });
```

Do **not** add `cuda` to `llungFor`, `gpuBackendFor`, or the devShells in this
phase; no local NVIDIA host exists, and the CUDA env is a container input only.
Do **not** set nixpkgs `config.cudaSupport = true`: it rebuilds unrelated
packages from source and is unnecessary for `torch-bin`.

### Isolation guarantee (app build stays untouched)

Why it is safe:

- The app (`llungUnwrappedFor`, `llungFor`, `default`, `llung`, `llung-cad`,
  `llung-pdf`) uses `sharedFor`'s nixpkgs instance, never `mkPythonSets`.
- `llung-research*` and `torch-python*` call `mkPythonSets` with `rocm`/`cpu`;
  those calls import nixpkgs with identical arguments and take identical
  overlay branches. `assert`s add no derivation inputs.
- The unfree permission exists only inside the CUDA nixpkgs instance, so no
  unfree package can leak into the app closure by accident.
- Flake outputs are lazy; the CUDA set is never evaluated unless a `*-cuda`
  output is requested.

Prove it mechanically before and after the change (new files must be
`git add`ed for flake eval):

```bash
outs='packages.x86_64-linux.default packages.x86_64-linux.llung
  packages.x86_64-linux.llung-research packages.x86_64-linux.llung-research-cpu
  packages.x86_64-linux.torch-python packages.x86_64-linux.torch-python-cpu
  packages.x86_64-linux.python-env packages.x86_64-linux.python-env-cpu
  devShells.x86_64-linux.app devShells.x86_64-linux.research
  devShells.x86_64-linux.research-cpu'
for o in $outs; do echo "$o $(nix eval --raw ".#$o.drvPath")"; done > /tmp/drv-before
# … apply the CUDA change …
for o in $outs; do echo "$o $(nix eval --raw ".#$o.drvPath")"; done > /tmp/drv-after
diff /tmp/drv-before /tmp/drv-after   # must print nothing
```

Any bug fix to the shared CPU/ROCm overlay (e.g. review note R2) goes in a
separate commit, so this diff stays empty for the CUDA commit.

### CUDA image specifics

Same builder as Phase 4, with:

- **Entrypoint shim** (`/opt/llung/bin/entrypoint`, bash, ends in `exec`, so
  Python is still PID 1 and receives SIGTERM directly):

  ```bash
  #!/bin/bash
  for d in /run/opengl-driver/lib /usr/local/nvidia/lib64 \
           /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    if [ -e "$d/libcuda.so.1" ]; then
      export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-$d}"
      break
    fi
  done
  exec python /opt/llung/experiments/core/cli.py "$@"
  ```

  `LD_LIBRARY_PATH` lists only the driver directory; never the host
  `/nix/store` or CUDA toolkit. All other CUDA libraries come from the closure.
- **Env:** `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`
  (legacy toolkit mode reads these), `CC=${pkgs.gcc}/bin/cc`; no
  `HSA_OVERRIDE_GFX_VERSION`.
- **Labels:** add `dev.llung.experiment.cuda=13` and the minimum driver branch.
- **License:** the image redistributes unfree NVIDIA binaries (cuDNN, cuBLAS,
  ptxas, …). Push to a private registry only, until the NVIDIA EULA terms
  are checked for any public distribution.

### Implementation notes (as built)

- **`mkPythonSets` restructure keeps cpu/rocm byte-for-byte.** `assertOneOf`
  and the `torchFrom.version` assert add no derivation inputs; the nixpkgs
  import uses `… // lib.optionalAttrs isCuda { config.allowUnfreePredicate = …; }`,
  so cpu/rocm import with no `config` attr exactly as before; `torchFrom` /
  `dropNvidia` / `stripDeps` are let-bindings whose cpu/rocm results equal the
  old inline expressions. Confirmed by the empty before/after `drvPath` diff.
- **`dropNvidia`.** cpu/rocm drop `nvidia-*` and `cuda-*`; cuda drops `nvidia-*`
  and `cuda-toolkit` only, **keeping** `cuda-bindings` (+ `cuda-pathfinder`)
  from `uv.lock`, which `torch-bin` lists as a runtime dependency.
- **torchvision.** cuda uses `torchvision-bin` (linked against `torch-bin`);
  the cpu/rocm branch is kept verbatim including the pre-existing R2 quirk
  (`prev = prev.torch`, links nixpkgs' CPU torch), so hashes do not move. Fix
  R2 in its own commit later.
- **triton-bin** is swapped in for cuda only (`lib.optionalAttrs isCuda`),
  because the PyPI triton wheel shells out to `ldconfig -p` (absent in a Nix
  image) while `triton-bin` symlinks nixpkgs' `ptxas` and falls back to
  `/run/opengl-driver/lib` for `libcuda`.
- **Image builder (`nix/experiment-image.nix`).** `cuda = backend == "cuda"`
  selects a bash **entrypoint shim** (`pkgs.writeShellScript`) that scans
  `/run/opengl-driver/lib`, `/usr/local/nvidia/lib64`, `/usr/lib64`,
  `/usr/lib/x86_64-linux-gnu` for `libcuda.so.1`, exports
  `LD_LIBRARY_PATH`/`TRITON_LIBCUDA_PATH` to that dir only, then `exec`s the
  same `python cli.py "$@"` (still PID 1; Cmd overrides work unchanged). Adds
  `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`,
  `CC` (via the shared `gpu` branch), the `gcc` toolchain, and the
  `dev.llung.experiment.cuda=13` / `min-nvidia-driver=580` labels. No
  `HSA_OVERRIDE_GFX_VERSION` (gfxVersion stays null).
- **Not added, by design:** `cuda` is absent from `llungFor`, `gpuBackendFor`,
  and the devShells (no local NVIDIA host; the CUDA env is a container input).
  `config.cudaSupport = true` is NOT set (it would rebuild unrelated packages
  from source and is unnecessary for `torch-bin`).
- **Still `buildLayeredImage`, not `streamLayeredImage`.** The plan suggests
  streaming for the multi-GB image; kept on the one code path for now (`docker
  load -i result` works). Switching to `streamLayeredImage` (`./result | docker
  load`) is a one-line builder change to revisit when the image is first built
  on a GPU host.

## Phase 5 — User-facing container contract — ✅ DONE

> **Status: implemented.** `experiments/README.md` gains a "Scaled-up training
> in containers" section documenting build/load/run, the new-run-dir rule,
> every subcommand, live TensorBoard + SSH tunnel + sidecar + pull-and-view,
> custom config / external data, ROCm, stop behaviour, and verification. The
> CPU and (added this phase) ROCm image outputs both exist and evaluate; the
> CUDA variant stays deferred to phase 4b. All the documented CPU commands are
> exercised by `scripts/smoke-experiment-image.sh` (phase 6).

### CPU smoke run

```bash
mkdir -p runs
nix build .#mux-cmhc-image-cpu
docker load -i result

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/runs:/runs" \
  llung/mux-cmhc:cpu
```

Expected host output:

```text
runs/mux-cmhc/config.yaml
runs/mux-cmhc/meta.json
runs/mux-cmhc/metrics.csv
runs/mux-cmhc/events.out.tfevents.*
runs/mux-cmhc/checkpoints/latest.pt
runs/mux-cmhc/src/
runs/mux-cmhc/DONE
```

A rerun must use a new directory:

```bash
docker run --rm -v "$PWD/runs:/runs" llung/mux-cmhc:cpu \
  run /opt/llung/config.yaml --run-dir /runs/mux-cmhc-02 --device cpu
```

### Inspect without training

```bash
docker run --rm llung/mux-cmhc:cpu \
  check /opt/llung/config.yaml --device cpu

docker run --rm -v "$PWD/runs:/runs" llung/mux-cmhc:cpu \
  status /runs/mux-cmhc

docker run --rm -v "$PWD/runs:/runs" llung/mux-cmhc:cpu ls /runs
```

### Custom config or external data/weights

```bash
docker run --rm \
  -v "$PWD/my-config.yaml:/config/config.yaml:ro" \
  -v "$PWD/experiments-runs:/runs" \
  -v /mnt/teacher-traces:/data/teacher-traces:ro \
  llung/mux-cmhc:cpu \
  run /config/config.yaml --run-dir /runs/custom-01 --device cpu
```

Paths inside a custom config must be container paths. A custom config may use
the built-in `models/...` and `tasks/...` factories; adjacent custom plug-ins
work when its whole directory is mounted read-only. `init.checkpoint`,
`distill.teacher_checkpoint`, and token data remain external inputs, never host
paths captured at Nix evaluation time.

### ROCm runtime

```bash
nix build .#mux-cmhc-image-rocm
docker load -i result

docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  --ipc=host \
  -v "$PWD/runs:/runs" \
  llung/mux-cmhc:rocm
```

Group names/IDs vary by host; document numeric group discovery and avoid
claiming one command fits every distribution. The first ROCm acceptance test
must print `torch.__version__`, `torch.cuda.is_available()`, and the selected
device through the image environment. `HSA_OVERRIDE_GFX_VERSION=11.5.0` is a
current-host default, not a universal AMD setting; make it a builder argument
and allow runtime override.

Do not mount host `/nix/store` or host `LD_LIBRARY_PATH` into the image. The
Nix closure must contain its user-space ROCm libraries. The host still supplies
a compatible kernel driver and device nodes.

### CUDA runtime (cloud NVIDIA host)

```bash
nix build .#mux-cmhc-image-cuda
./result | docker load            # streamLayeredImage; or `docker load -i result`

docker run --rm --gpus all --ipc=host \
  -v "$PWD/runs:/runs" \
  llung/mux-cmhc:cuda \
  run /opt/llung/config.yaml --run-dir /runs/mux-cmhc-cuda --device cuda
```

Podman/CDI hosts use `--device nvidia.com/gpu=all` instead of `--gpus all`.
If `--ipc=host` is disallowed, use `--shm-size=8g` or larger (DataLoader
workers and NCCL use `/dev/shm`). Most cloud GPU providers pull from a
registry rather than accepting a tarball, so CUDA deployment requires the
registry push from "Later optimizations" item 5:

```bash
./result | skopeo copy docker-archive:/dev/stdin \
  docker://REGISTRY/llung/mux-cmhc:cuda-$(git rev-parse --short HEAD)
```

The first CUDA acceptance test prints through the image:
`torch.__version__` (`2.15.0+cu132`), `torch.version.cuda`,
`torch.cuda.is_available()`, `torch.cuda.get_device_name()`, one bf16 matmul,
and one trivial `@triton.jit` kernel (proves `libcuda` lookup, `ptxas`, and
`gcc` together).

### Stop behavior

Use foreground mode and a grace period:

```bash
docker stop --time 30 <container>
```

The existing SIGTERM handler should write `FAILED` with `Stopped` in the run
sentinel. An interrupted optimizer step is not checkpointed; phase 1 does not
promise resume.

## Phase 6 — Verification and acceptance — ✅ DONE (CPU/host; GPU-host deferred)

> **Status: implemented and run on CPU.** `scripts/smoke-experiment-image.sh`
> (all 11 steps pass against Docker 29, non-root uid 1000) and a daemon-free
> `checks.x86_64-linux.mux-cmhc-check` (builds: runs `cli.py check` through the
> Nix CPU Torch interpreter against the curated source store path, in a
> network-less sandbox). Host checks 1–2 pass (102 core tests; canonical
> `check` via `.#torch-python-cpu` → `val_loss 500.56`). The `rocm` image
> builds GPU-free; GPU-host runtime acceptance (ROCm detect, CUDA 4b) remains
> for a machine with the hardware. See "Implementation notes" at the end.

### Host/static checks

1. Run the existing CPU test suites:

   ```bash
   pytest experiments/core/tests experiments/models/tests
   ```

2. Check the canonical config using the exact Nix CPU interpreter:

   ```bash
   nix run .#torch-python-cpu -- \
     experiments/core/cli.py check experiments/configs/mux-cmhc.yaml --device cpu
   ```

   `torch-python` currently exposes an interpreter rather than a Typer app, so
   if `nix run` argument forwarding is awkward, use `nix shell .#torch-python-cpu`
   and invoke `torch-python ...` instead.

3. Build both image tarballs without Docker:

   ```bash
   nix build .#mux-cmhc-image-cpu
   nix build .#mux-cmhc-image-rocm
   ```

4. Repeat from a clean Git checkout or archive. This catches ignored/untracked
   model files and accidental host-path dependencies.

5. Inspect the image config after `docker load`: entrypoint, default command,
   numeric user, volumes, environment, labels, and SIGTERM.

### Container smoke script

Add `scripts/smoke-experiment-image.sh` with a unique temporary run directory
and cleanup trap. It should:

1. Build/load the CPU image.
2. Run `check` and fail on warnings that indicate missing metrics or plug-ins.
3. Run the complete small experiment.
4. Assert process exit zero and `DONE` exists.
5. Assert `FAILED` does not exist and `metrics.csv` has the expected MUX-CMHC
   columns, including loop/NextLat metrics emitted by the config.
6. Assert `latest.pt` and `src/codetok/tokenizer.json` exist.
7. Run `status` and `ls` using only container paths.
8. Start a long-enough run, send Docker stop, and verify `FAILED` plus SIGTERM
   handling in a separate temporary output directory.
9. Confirm no files were written beside `/opt/llung/config.yaml` and no network
   access was needed.
10. During a long run with `-p 127.0.0.1:PORT:6006`, poll
    `curl -s 127.0.0.1:PORT/data/runs` until it lists the run, then
    `curl -s '127.0.0.1:PORT/data/plugin/scalars/scalars?run=RUN&tag=val_loss'`
    returns at least one point (live board through the published port).
11. `docker run … board /runs` on the same image serves finished runs
    (sidecar mode).

Docker-dependent checks belong in this script or an opt-in CI job, not a pure
Nix `check` that assumes a daemon. A Nix `checks.x86_64-linux` entry may run the
source-level `cli.py check` with the CPU interpreter.

### Definition of done

- `.#mux-cmhc-image-cpu` builds from a clean checkout without impure eval.
- The loaded image completes `check` and the canonical toy run as non-root.
- All run artifacts persist under the mounted `/runs` directory.
- Source config and Nix store remain unmodified; no host home directory is
  required.
- The image works without network access.
- `.#mux-cmhc-image-rocm` builds, loads, detects the supported AMD GPU, and
  completes the same smoke config on a ROCm host.
- `.#mux-cmhc-image-cuda` builds on any x86_64-linux machine without a GPU,
  and on an NVIDIA cloud host passes the CUDA acceptance test and completes
  the smoke config with `--device cuda`.
- The before/after `drvPath` diff for all existing app/research outputs is
  empty.
- Existing `nix develop`, app packages, host CLI runs, and tests are unchanged.
- Every image (`cpu`, `rocm`, `cuda`) serves live TensorBoard on 6006 during
  `run` and via `board`, and a laptop sees it through an SSH tunnel.
- `experiments/README.md` documents build/load/run/custom-config/GPU commands.

### Implementation notes (as built)

Done and verified on this CPU/AMD host:

- **`scripts/smoke-experiment-image.sh`** — builds `.#mux-cmhc-image-cpu`,
  loads it, and runs all 11 plan steps as uid 1000: `check` (no writes, only
  the known `residual_scale` warning tolerated); full run → `DONE exit=0`,
  ≥3 metrics rows with `val_loops`/`val_nextlat`/`train_nextlat_kl` columns,
  `checkpoints/latest.pt`, `src/codetok/tokenizer.json`; `status`/`ls` on
  `/runs` paths; `/opt/llung` proven read-only; a long run with
  `-p 127.0.0.1:PORT:6006` whose board lists the run AND returns a `val_loss`
  scalar; `docker stop` → `FAILED(Stopped)`, no `DONE`, read-only config dir
  untouched; a `board /runs` sidecar over a read-only mount; and the offline
  env asserted. `SKIP_BUILD=1` reuses a loaded image; `LLUNG_DOCKER=podman`
  and `LLUNG_SMOKE_PORT` are honoured. The two shell probes override the
  entrypoint (`--entrypoint bash`), since the image entrypoint is the CLI.
- **`checks.x86_64-linux.mux-cmhc-check`** — a `runCommand` that runs the
  canonical config through `(researchFor "cpu").python_torch` against the
  phase-3 source store path. It builds in Nix's network-less sandbox, so a
  green `nix flake check` *is* the offline + no-host-path acceptance for the
  config/source. `created`/hashes are deterministic.
- **`.#mux-cmhc-image-rocm`** added to `flake.nix` (completes phase 4's
  wiring): same builder, `backend = "rocm"`, `gfxVersion` from
  `researchFor`. Evaluates; builds GPU-free.
- **Existing outputs unchanged.** `mux-cmhc-image-cpu`'s `drvPath` is byte-for
  byte the same as before this phase, and `default`/`torch-python-cpu` still
  evaluate — the new `checks` and `rocm` output add nothing to their inputs.

Deferred (needs the hardware or phase 4b):

- `.#mux-cmhc-image-cuda` and the CUDA acceptance test (phase 4b: `torch-bin`
  python-set, scoped unfree).
- ROCm GPU-host runtime acceptance (`torch.cuda.is_available()`, device name,
  the smoke config on `--device cuda` through ROCm).
- A clean-checkout build (host/static check 4): still recommended before a
  release, and it will surface the tracked-test-needs-untracked-file issue
  noted in phase 2 (`test_saccade_phases.py` ↔ `models/saccade_training.py`).

## Later optimizations — deliberately not blockers

1. **Dependency profiles.** Move `pytest` and `hypothesis` to development
   dependencies. Then evaluate a trainer-only profile and an eager-CPU profile
   without `prefix`, Triton, Transformers, preparation tools, or reporting-only
   packages. Keep one lockfile unless dependency constraints force otherwise.
2. **Python package/import cleanup.** Replace flat imports and the synthetic
   CMHC package only with tests covering source snapshots and teacher loading.
   The OCI builder should not depend on this refactor.
3. **Resume support.** Add optimizer/scheduler/RNG state, atomic checkpoints,
   and explicit resume semantics before enabling Docker restart policies.
4. **Inference image.** Add a versioned generation/evaluation CLI first; then
   reuse the builder with a checkpoint input and a separate entrypoint.
5. **Registry publishing.** Push content-addressed images from CI only after
   runtime tests. Avoid mutable `latest` as the only tag.
6. **Further size work.** Measure layer/closure sizes before removing packages.
   ROCm will remain large; layering improves rebuild and transfer behavior, not
   the fundamental runtime footprint.

## Implementation order

1. ~~Add external `--run-dir`, compatibility tests, and overwrite guards.~~
   ✅ Done, together with the TensorBoard flush, `board`, and `run --board`
   (Phase 1b).
2. ~~Add canonical `mux-cmhc.yaml`; narrow the model ignore rule.~~ ✅ Done
   (+ `test_configs.py`, tracked `.pyc` removed).
3. ~~Add curated source derivation and verify CPU `check` from a Nix-store
   path.~~ ✅ Done (`nix/experiment-source.nix`, `.#mux-cmhc-source`; store-path
   `check` and full `run` both verified).
4. ~~Add generic `nix/experiment-image.nix` and CPU flake output.~~ ✅ Done
   (`experimentImageFor`, `.#mux-cmhc-image-cpu`).
5. ~~Build/load/run the CPU image; add the smoke script and documentation.~~
   ✅ Done (`scripts/smoke-experiment-image.sh`, `checks.x86_64-linux`,
   `experiments/README.md`, `.#mux-cmhc-image-rocm`).
6. Add ROCm output and validate on the gfx1150 host.
7. ~~Record existing `drvPath`s; add the `cuda` backend (`torch-bin`,
   `triton-bin`, `torchvision-bin`, scoped unfree); confirm the empty diff.~~
   ✅ Done; empty diff confirmed.
8. ~~Add `torch-python-cuda`~~ ✅ Added (`torch-python-cuda`, `python-env-cuda`,
   `mux-cmhc-image-cuda`), evaluate cleanly. **Not yet built/imported** —
   `torch.cuda.is_available()` without a GPU is untested (owner deferred the
   CUDA closure build).
9. ⚠️ Build the CUDA image, push to a private registry, validate on a cloud
   host — **remaining** (needs an NVIDIA host).
10. Only then consider dependency slimming or Python packaging refactors.

## Review notes on the existing flake/plan

- **R1 — gcc missing in GPU images.** See Phase 4 addendum. Without it the
  first non-eager experiment fails inside the container only.
- **R2 — `torchvision` override bug.** `projectOverlay` passes
  `prev = prev.torch` for torchvision (wrong passthru) and takes
  `python.pkgs.torchvision`, which links nixpkgs' *CPU* torch, so the ROCm env
  carries a second torch. Nothing under `experiments/` imports torchvision:
  drop it from the runtime profile, or fix `prev` and build it against
  the selected torch, in its own commit.
- **R3 — unchecked `backend`.** Any value other than `"rocm"` silently
  builds CPU torch (`LLUNG_GPU=cuda` today yields a CPU env). Fixed by the
  `assertOneOf` above.
- **R4 — ROCm override is host-specific.** Cloud AMD (MI300X, gfx942) needs
  `gfxVersion = null`, and `torchWithRocm`'s GPU targets must include gfx942.
- **R5 — `nix run .#torch-python-cpu`** has no `meta.mainProgram`, so it
  looks for `bin/torch-interp`. Add `meta.mainProgram = "torch-python"` to
  `torch-interp` (`meta` is not a derivation input, so no hash changes).
- **R6 — registry is a blocker for cloud**, not a later optimisation, once
  the CUDA image exists. Tag by Git revision; never only `latest`.
