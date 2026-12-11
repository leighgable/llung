# nix/experiment-image.nix -- the reusable OCI image builder for
# experiments (EXPERIMENT-CONTAINER-PLAN.md phase 4).
#
# One generic builder; the experiment (architecture, config) and the
# backend (cpu / rocm / cuda Torch) are arguments. Produces a
# `dockerTools.buildLayeredImage` whose entrypoint is the harness CLI
# running in the foreground as PID 1, so `docker stop` -> SIGTERM ->
# Python's handler -> FAILED (core/train.py). The image is a hermetic
# Nix closure: no Dockerfile, no pip, no Nix inside.
#
# Writable at run time: /runs (output), /data (read-only mounts live
# here by convention), /cache, /tmp. Everything else (/nix/store, /opt)
# is read-only input.
{
  pkgs,
  lib ? pkgs.lib,

  # Image identity.
  name, # e.g. "llung/mux-cmhc"
  tag, # e.g. "cpu"

  # The Torch python environment (a uv2nix virtualenv with bin/python);
  # must match the backend so the image and torch-python* share Torch.
  pythonEnv,
  # Phase 3 source derivation: $out/opt/llung/{experiments,config.yaml}.
  experimentRoot,

  defaultConfig ? "/opt/llung/config.yaml",
  defaultRunDir, # e.g. "/runs/mux-cmhc"

  backend ? "cpu", # cpu | rocm | cuda
  # ROCm iGPU kernel selector; null elsewhere. A builder arg, overridable
  # at run time, NOT a universal AMD setting (phase 5).
  gfxVersion ? null,
  # Baked into an OCI label for provenance; "dirty" for an uncommitted tree.
  sourceRevision ? "dirty",
}:
let
  # GPU backends run Triton, whose JIT compiles a tiny C launcher per
  # kernel: it needs a C compiler at run time. The CPU image with
  # attn_impl: eager never calls Triton, so it stays gcc-free and small.
  gpu = backend != "cpu";
  cuda = backend == "cuda";

  pathDirs = [
    pythonEnv
    pkgs.coreutils
    pkgs.bash
  ]
  ++ lib.optional gpu pkgs.gcc;

  # CUDA: the host's NVIDIA container toolkit injects libcuda.so.1 (and
  # the kernel driver) into FHS paths the Nix glibc does not search,
  # because it ignores the host ld.so.cache. This shim finds the driver
  # dir, points LD_LIBRARY_PATH / TRITON_LIBCUDA_PATH at it (only it —
  # never the host /nix/store or CUDA toolkit; every other CUDA library
  # comes from the image closure), then `exec`s Python so it is still
  # PID 1 and receives SIGTERM directly.
  cudaEntrypoint = pkgs.writeShellScript "llung-cuda-entrypoint" ''
    for d in /run/opengl-driver/lib /usr/local/nvidia/lib64 \
             /usr/lib64 /usr/lib/x86_64-linux-gnu; do
      if [ -e "$d/libcuda.so.1" ]; then
        export LD_LIBRARY_PATH="$d''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export TRITON_LIBCUDA_PATH="''${TRITON_LIBCUDA_PATH:-$d}"
        break
      fi
    done
    exec ${pythonEnv}/bin/python /opt/llung/experiments/core/cli.py "$@"
  '';
in
pkgs.dockerTools.buildLayeredImage {
  inherit name tag;
  # Keep large stable deps (Torch, CUDA/ROCm) in their own layers so a
  # source/config edit re-pushes only the small top layers. Does not
  # shrink the closure.
  maxLayers = 100;
  # `created` is left at the deterministic default (epoch), never "now",
  # so identical inputs yield an identical, content-addressable image.

  # `contents` lands each store path's tree at /: pythonEnv -> /nix/store
  # refs, experimentRoot -> /opt/llung/{experiments,config.yaml}. (This
  # pinned nixpkgs' buildLayeredImage uses `contents`, not the newer
  # `copyToRoot`; same effect.) includeNixDB defaults false, so no Nix
  # database or Nix itself enters the runtime image.
  contents = [
    pythonEnv
    experimentRoot
    pkgs.bash
    pkgs.coreutils
    pkgs.cacert
  ]
  ++ lib.optional gpu pkgs.gcc;

  extraCommands = ''
    mkdir -p runs data cache/triton home/llung tmp
    chmod 0777 runs data cache cache/triton home/llung
    chmod 1777 tmp
  '';

  config = {
    # Direct Python entrypoint: preserves signal handling and makes every
    # CLI subcommand (check, status, ls, board, ...) reachable by
    # overriding Cmd. Default Cmd trains the baked config once into
    # defaultRunDir. CUDA wraps it in the libcuda-finding shim (which
    # still `exec`s the same CLI, so Cmd overrides work identically).
    Entrypoint =
      if cuda then
        [ "${cudaEntrypoint}" ]
      else
        [
          "${pythonEnv}/bin/python"
          "/opt/llung/experiments/core/cli.py"
        ];
    Cmd = [
      "run"
      defaultConfig
      "--run-dir"
      defaultRunDir
    ];
    WorkingDir = "/opt/llung";
    # Numeric non-root UID: no /etc/passwd needed. HOME avoids user-db
    # lookups in libraries (publish with --user "$(id -u):$(id -g)" to
    # own the mounted /runs).
    User = "1000:1000";
    StopSignal = "SIGTERM";
    Env = [
      "HOME=/home/llung"
      "LLUNG_RUNS_DIR=/runs"
      "PYTHONDONTWRITEBYTECODE=1"
      "PYTHONUNBUFFERED=1"
      # Accidental network attempts fail fast; this is a training image.
      "HF_HUB_OFFLINE=1"
      "TRANSFORMERS_OFFLINE=1"
      # Writable caches: keep Python/Triton/plotting out of /nix/store, /opt.
      "XDG_CACHE_HOME=/cache"
      "TRITON_CACHE_DIR=/cache/triton"
      "TRITON_CACHE_AUTOTUNING=1"
      "TMPDIR=/tmp"
      "PATH=${lib.makeBinPath pathDirs}"
      # TensorBoard (phase 1b): every `run` serves the board on 6006.
      # 0.0.0.0 is inside the container; publish as 127.0.0.1:6006 only.
      "LLUNG_BOARD=1"
      "LLUNG_BOARD_HOST=0.0.0.0"
      "LLUNG_BOARD_PORT=6006"
    ]
    # Triton's JIT reads CC for its per-kernel launcher compile.
    ++ lib.optional gpu "CC=${pkgs.gcc}/bin/cc"
    ++ lib.optional (gfxVersion != null) "HSA_OVERRIDE_GFX_VERSION=${gfxVersion}"
    # NVIDIA container toolkit (legacy mode) reads these to pick GPUs and
    # mount the driver. --gpus all overrides them at run time.
    ++ lib.optionals cuda [
      "NVIDIA_VISIBLE_DEVICES=all"
      "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
    ];
    ExposedPorts = {
      "6006/tcp" = { };
    };
    Volumes = {
      "/runs" = { };
      "/data" = { };
      "/cache" = { };
    };
    Labels = {
      "org.opencontainers.image.title" = name;
      "org.opencontainers.image.revision" = sourceRevision;
      "dev.llung.experiment.backend" = backend;
    }
    // lib.optionalAttrs cuda {
      # CUDA 13.x user space needs a host driver of branch R580+.
      "dev.llung.experiment.cuda" = "13";
      "dev.llung.experiment.min-nvidia-driver" = "580";
    };
  };
}
