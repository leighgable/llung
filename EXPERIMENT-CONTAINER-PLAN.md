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

## Phase 2 — Canonical MUX-CMHC experiment config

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

## Phase 3 — Curated experiment source derivation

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

## Phase 4 — Reusable `buildLayeredImage` function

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

## Phase 4b — NVIDIA/CUDA backend via `torch-bin`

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

## Phase 5 — User-facing container contract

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

## Phase 6 — Verification and acceptance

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
2. Add canonical `mux-cmhc.yaml`; narrow the model ignore rule.
3. Add curated source derivation and verify CPU `check` from a Nix-store path.
4. Add generic `nix/experiment-image.nix` and CPU flake output.
5. Build/load/run the CPU image; add the smoke script and documentation.
6. Add ROCm output and validate on the gfx1150 host.
7. Record existing `drvPath`s; add the `cuda` backend (`torch-bin`,
   `triton-bin`, `torchvision-bin`, scoped unfree); confirm the empty diff.
8. Add `torch-python-cuda` and verify `import torch` without a GPU
   (`torch.cuda.is_available()` is `False`, no import error).
9. Add the CUDA image, push to a private registry, validate on a cloud host.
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
