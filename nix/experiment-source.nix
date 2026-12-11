# nix/experiment-source.nix -- the curated runtime source tree baked into
# experiment images (EXPERIMENT-CONTAINER-PLAN.md phase 3).
#
# Produces a derivation whose $out holds exactly:
#
#     /opt/llung/experiments/   the plug-in tree the CLI runs from
#     /opt/llung/config.yaml    the selected experiment config
#
# so `copyToRoot = [ experimentRoot ... ]` in phase 4 lands them at the
# image's /opt/llung. Kept separate from the Torch python env: a source
# or config edit rebuilds only this small layer, not the Torch closure.
#
# The fileset is EXPLICIT and hand-maintained. Nix cannot infer the
# plug-in graph: factories are named as strings in YAML and loaded at
# run time (core/train.py `_load_file`, `importlib`), and models reach
# siblings through a synthetic package (models/residual.py `_load_cmhc`,
# `_llung_models`) and `__snapshot__` resources (codetok/tokenizer.json).
# A new architecture or its non-Python resources must be ADDED here, or
# it silently disappears from a clean flake build. `scripts/
# smoke-experiment-image.sh` and the clean-checkout build (phase 6)
# guard against omissions.
{
  pkgs,
  # The experiment config installed as /opt/llung/config.yaml. Its
  # factories resolve against /opt/llung/experiments at run time
  # (search_path: config dir, then experiments/).
  config,
  lib ? pkgs.lib,
}:
let
  fs = lib.fileset;
  root = ../experiments;

  # Everything the canonical mux-cmhc experiment imports, and nothing
  # else. Excludes: runs/, checkpoints, logs, tests, Hypothesis dbs,
  # __pycache__/.pyc, papers, Markdown notes, prep/ scripts, and
  # unrelated experiment code (saccade*, fovea, maze, gpt2_to_latentlm,
  # the mux diagnostics, codetok/build.py).
  sourceFiles = fs.unions [
    # core engine + CLI (torch-free monitor; the rest import lazily).
    ../experiments/core/cli.py
    ../experiments/core/train.py
    ../experiments/core/monitor.py
    ../experiments/core/tasks.py # built-in parity/lastbit/tokens tasks

    # models/latent_lm.py:MuxLM and its transitive import graph:
    #   latent_lm -> transformer, next_latent_mux, codetok
    #   transformer -> feedback, residual, next_latent_mux
    #   residual -> cmhc (via _llung_models), _vendor/einops
    #   cmhc -> hres_capture, _vendor/einops
    ../experiments/models/latent_lm.py
    ../experiments/models/transformer.py
    ../experiments/models/residual.py
    ../experiments/models/cmhc.py
    ../experiments/models/feedback.py
    ../experiments/models/hres_capture.py
    ../experiments/models/next_latent_mux.py

    # vendored einops (cmhc/residual dependency), minus its own
    # test-suite (which would drag in tf/flax/paddle test imports).
    ../experiments/models/_vendor/einops-LICENSE
    (fs.difference ../experiments/models/_vendor/einops ../experiments/models/_vendor/einops/tests)

    # tasks/program_trace.py:ProgramTrace -> codetok, numpy
    ../experiments/tasks/program_trace.py

    # shared tokenizer: codetok.__init__ + its __snapshot__ resource.
    ../experiments/codetok/__init__.py
    ../experiments/codetok/tokenizer.json
  ];

  tree = fs.toSource {
    inherit root;
    fileset = sourceFiles;
  };
in
pkgs.runCommandLocal "llung-experiment-source"
  {
    passthru = { inherit tree config; };
  }
  ''
    mkdir -p $out/opt/llung
    cp -r ${tree} $out/opt/llung/experiments
    cp ${config} $out/opt/llung/config.yaml
  ''
