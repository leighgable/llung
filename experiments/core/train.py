#!/usr/bin/env python3
"""core/train.py -- the architecture-agnostic training engine.

RESEARCH-HARNESS-PLAN.md 1.1: Rust never learns what a "training run"
is; this file is the whole trainer. It knows NO model architecture --
the model (and optionally the task) is a plug-in named in config.yaml.
Drive it through the CLI (`python core/cli.py --help`); this module is
the importable engine behind it.

Every experiment is the same loop:

    init -> loop { step -> log -> checkpoint } -> finish

Modes (what one "step" means):
    pretrain supervised epochs (autograd + optimizer)
    distill  pretrain + a frozen teacher forward in the loss
    ga       one generation = evaluate N parameter vectors (no autograd)
    rl       contextual bandit: model logits are a categorical policy,
             task.reward scores the sampled actions (REINFORCE)

Plug-in contract
----------------
config.yaml names factories as "<file.py>:<Name>" or
"<package.module>:<Name>". Relative files resolve against the config's
directory, then experiments/ (so "models/mynet.py:Net" is
experiments/models/mynet.py). The rest of the section is passed as
keyword arguments:

    model:
      factory: models/mynet.py:Net    # -> Net(hidden=64) -> nn.Module
      hidden: 64
    task:
      factory: parity                 # built-in (core/tasks.py: parity, lastbit,
      seq_len: 8                      # tokens) or file.py:Name
                                      # -> Parity(seed=<seed>, seq_len=8)
    init:                             # optional warm start (any architecture)
      checkpoint: /data/backbone.bin  # .pt/.bin state_dict, engine checkpoint,
                                      # or .safetensors
      convert: models/x.py:convert    # optional: fn(state_dict) -> state_dict
                                      # (rename a foreign backbone's keys)
      strict: false                   # true: every key must match exactly

If the model defines `training_loss(x, y) -> (loss, parts)`, the engine
uses it instead of `task.loss(model(x), y)` -- for models whose objective
is not a function of one forward output (e.g. LatentLM's MUX loss: a
latent loop, a discrete pass, several terms). `parts` (floats) become
metrics.csv columns: val_<k> from the eval pass, train_<k> averaged over
each epoch. Modes pretrain and ga support it (distill / rl need outputs).

Two OPTIONAL train keys the engine understands (defaults reproduce the
plain single-group behavior):

train.param_groups: split named parameters into optimizer groups.
    [{match: "feedback.*", weight_decay: 0.05, lr_mult: 0.3},
     {match: "residual.stream_embed", weight_decay: 0.01},
     {match: "*", weight_decay: 0.01}]            # catch-all REQUIRED
    `match` is a glob on the parameter NAME, first match wins. An
    unmatched pattern or an uncovered parameter is a config error (named
    loudly in `check`), never a silently skipped tensor. `lr_mult`
    scales the scheduled lr within that group (matched once, at optimizer
    construction -- no per-step scanning).

train.betas: optional [beta1, beta2] for adam / adamw (default: the
    torch defaults). The looping-latent runs use [0.9, 0.95].

train.label_smoothing: amount > 0 (default 0) applied to F.cross_entropy
calls made during pretrain/distill training. A model can veto per step
with a `label_smoothing_on` attribute (bool or zero-arg callable) --
e.g. keep phase 1 and eval clean while phase 2 smooths.

train.phases: a named step curriculum (pretrain mode ONLY; one optimizer
step and one metrics row per step):
    phases:
      - {name: ntp, steps: 400, lr: 3e-4}
      - {name: jepa, lr: 1e-4, blocks: [[4, 170], [8, 20]],
         fast_warm_steps: 30}
      - {name: distill, steps: 100, lr: 1e-4}
    A phase has flat `steps` (one block, k=0) or K `blocks` [[K, steps],
    ...]. The lr schedule (phase lr, warmup, lr_schedule, min_lr_frac)
    resets INSIDE every block -- a cosine decays within each K stage.
    Per-group `lr_mult` still applies. Before EVERY step the engine calls
    the model hook, if it defines one:
        model.set_loop_context(phase=..., k=..., block=j,
                               block_steps=nsteps, fast_warm=...)
    so the model sees the live loop depth / block position / per-block
    EMA fast-warm without the engine knowing what a loop is. Rows carry
    `phase` and `K` columns. `cli.py check` runs one dry forward+backward
    per declared block, so a curriculum stage that does not build fails
    before the run starts.

train.guards: abort conditions checked after EVERY logged row (v35's
    router-lock / grad-spike / clock streaks, made generic):
    [{metric: grad_norm, above: 120, window: 20, abort: "GRADIENT SPIKES"},
     {metric: H_latent, below: 0.02, streak: 20, abort: "ROUTER LOCKED"}]
    `metric` must be a logged column (a typo fails the run loudly).
    Exactly one of `above` / `below`. `streak` (default 1) counts
    CONSECUTIVE violating rows. `window: N` judges the rolling MEDIAN of
    the last N values and only once the window is full (v35's gn_med20).
    On trip the run aborts with a GuardTrip carrying the `abort` name,
    so FAILED greps find it.

If the model defines `warm_start_from(state_dict)`, init calls it (the
architecture's own copy policy); otherwise matching keys with matching
shapes are loaded. Either way a load report lands in train.log and
meta.json, and `cli.py check` prints it.

The model is any torch.nn.Module; it is called as `model(x)` with the
task's inputs. The task is any object with:

    val                          fixed validation batch (x, y)
    sample(n, step) -> (x, y)    deterministic in step
    loss(out, y)                 optional; default: cross-entropy over the
                                 last dim for integer y, MSE for float y
    metrics(out, y) -> dict      optional; extra metrics.csv columns
    distill_loss(s_out, t_out, y) optional; default: KL (int y) / MSE
    reward(x, actions, y)        optional, rl; default: (actions == y)

x and y may be tensors or (nested) tuples/lists/dicts of tensors.

Run directory contract (the run dir is the config file's parent, or an
explicit run_dir -- `cli.py run --run-dir` -- which receives a copy of
the resolved config; the agent polls it, sentinels are idempotent IPC):

    config.yaml            the config (explicit run_dir: resolved copy)
    metrics.csv            mode columns + task metrics, header first
    events.out.tfevents.*  TensorBoard scalars, flushed every row
                           (`cli.py board` serves them live)
    checkpoints/step_N.pt  + latest.pt (state_dict + config + step);
                           train.checkpoint_dir redirects these (e.g. an
                           external drive), and a latest.pt MIRROR always
                           lands here so resume survives an absent drive
    meta.json              provenance: argv, resolved config, versions
    src/                   snapshot of the plug-in source files
    PID                    "<pid>\\n<pid namespace>" of the trainer
    DONE                   clean exit (first line "exit=0")
    FAILED                 any exception or stop signal (traceback)
    CHUNKED                train.chunk_steps / LLUNG_CHUNK_STEPS budget spent:
                           a resume snapshot exists, NO verdict is written;
                           `cli.py resume` (or `launch`) continues the run

Resume (P2): `cli.py run --resume` / `cli.py resume` continue a CHUNKED,
FAILED or DEAD run from checkpoints/latest.pt: weights, optimizer, RNG
(torch/numpy/python), and the model's python-side state via its optional
`save_aux()` / `load_aux(state)` hooks (versioned; a version mismatch
warns and cold-starts that state). metrics.csv is APPENDED, never
truncated, and duplicate (phase, K, step) rows are skipped -- a crash
between a row and its checkpoint cannot double-log. A DONE run is never
resumed (launch starts a new run). chunk_steps counts steps per PROCESS;
each chunk snapshots and exits 2, and resuming continues at the saved
curriculum position (mid-block resumes are exact).

Everything is seeded from config["seed"]; a rerun of the same config in
the same run dir reproduces the run (sentinels from a previous attempt
are removed at start). An explicit run_dir is never reused: it must be
new or hold no run files (RunDirInUse), so a mistyped path cannot wipe
another run's verdict or metrics.
"""

from __future__ import annotations

import collections
import copy
import csv
import fnmatch
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import platform
import random
import shutil
import signal
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor  # noqa: E402  (torch-free; owns the monitor: config section)

CORE = Path(__file__).resolve().parent
EXPERIMENTS = CORE.parent
BUILTIN_TASKS = {
    "parity": f"{CORE / 'tasks.py'}:Parity",
    "lastbit": f"{CORE / 'tasks.py'}:LastBit",
    "tokens": f"{CORE / 'tasks.py'}:TokenStream",
}

# ------------------------------------------------------------------ config

DEFAULTS = {
    "seed": 0,
    "mode": "pretrain",
    "device": "auto",  # auto | cpu | cuda | cuda:N
    "model": {"factory": None},
    "task": {"factory": "parity"},
    "init": {"checkpoint": None, "convert": None, "strict": False},
    "train": {
        # pretrain / distill / rl ("epoch" = one eval + metrics row)
        "epochs": 10,
        "batches_per_epoch": 20,
        "batch_size": 64,
        "grad_accum": 1,  # micro-batches per optimizer step
        "optimizer": "adam",  # adam | adamw | sgd
        "lr": 1e-3,
        "lr_schedule": "constant",  # constant | cosine (after warmup)
        "warmup_steps": 0,  # linear warmup, in optimizer steps
        "min_lr_frac": 0.1,  # cosine floor, as a fraction of lr
        "weight_decay": 0.0,
        "grad_clip": 10.0,
        "amp": "none",  # none | bf16 (autocast)
        "eval_batch_size": 64,  # val is evaluated in chunks of this size
        # ga
        "pop_size": 50,
        "generations": 20,
        "sigma": 0.2,
        "sigma_decay": 0.98,
        "elite_frac": 0.1,
        "tournament": 3,
        # rl
        "steps": 100,
        "rollouts": 64,
        "entropy_beta": 0.01,
        # shared
        "label_smoothing": 0.0,  # F.cross_entropy smoothing in pretrain/distill;
                                 # models veto per step via `label_smoothing_on`
        "param_groups": None,  # [{match, weight_decay, lr_mult}] or None = one group
        "chunk_steps": 0,  # >0: snapshot + exit 2 after N steps (LLUNG_CHUNK_STEPS
                           # env wins); `cli.py resume` continues the run
        "guards": [],  # [{metric, above|below, streak, window, abort}] -> GuardTrip
        "checkpoint_every": 5,
        "keep_checkpoints": 0,  # keep only the newest N step_*.pt (0 = all)
        "checkpoint_dir": None,  # step_*.pt + latest.pt here instead of
                                # run/checkpoints (e.g. an external drive);
                                # a local latest.pt mirror is ALWAYS written
                                # to run/checkpoints/ so resume survives an
                                # absent drive; keep_checkpoints prunes the
                                # checkpoint_dir copies
    },
    "distill": {
        "teacher_checkpoint": None,  # path to a .pt written by this engine
        "teacher_model": None,  # model section; default: the checkpoint's own
        "alpha": 0.5,
        "temperature": 1.0,
    },
    # What core/monitor.py alerts on (cli.py status). Empty watch = legacy
    # (val_loss / gen_best); see monitor.py's docstring.
    "monitor": copy.deepcopy(monitor.DEFAULT_MONITOR),
    # HierarchicalActiveVisiTraining.md three-stage active-agent pipeline
    # (mode "hrl"). Trainers live in core/hrl/; these are their knobs. The
    # env/teacher/demo factories resolve like model/task plug-ins.
    "hrl": {
        "env": {"factory": None},        # EnvironmentAdapter (vectorized, auto-reset)
        "teacher": {"factory": None},    # TeacherAdapter (None: no labels/shaping)
        "demo": {"factory": None},       # DemoSource: offline oracle episodes for A
        "objectives": ["actor_bc", "gaze_bc", "closure"],
        "stages": ["a", "b", "c"],
        # True: advance only when a stage's gates pass (gates REQUIRED per
        # stage). False: run each stage's budget and advance regardless.
        "auto_advance": True,
        "stage_a": {
            "epochs": 10, "batch_sequences": 8, "lr": 1e-3, "weight_decay": 0.0,
            "grad_clip": 10.0, "teacher_gaze_mix": [1.0, 0.0], "gaze_weight": 1.0,
            "closure_weight": 1.0, "eval_every": 1, "eval_episodes": 20,
            "eval_live": True,       # False: offline Stage A, holdout metrics only
            "selection_metric": None,  # None: success (live) / holdout_acc
                                 # (offline); else any holdout key, e.g.
                                 # holdout_balanced_acc (constant policies
                                 # saturate raw acc -- MANIFOLD_FIXES #1)
            "actor_bc_class_weights": None,  # None | "balanced" | [num_actions]
                                 # per-class BC loss weights (MANIFOLD_FIXES #2)
            "sde_stochastic": None,  # None = deterministic; [1.0, 0.0]
                                 # anneals stochastic->det across the stage
                                 # (MANIFOLD_FIXES #3; agents need the
                                 # sde_routing capability or config errors)
            "sde_write_gate": None,  # None = learned routing only; [1.0, 0.0]
                                 # anneals forced WRITE on sensory cells (#3)
            "gates": {},                 # min_validation_success / min_holdout_acc /
                                 # min_holdout_balanced_acc / min_holdout_macro_f1 / ...
        },
        "stage_b": {
            "max_iterations": 10, "rollout_steps": 256, "shard_keep": 20,
            "oracle_action_probability": [0.5, 0.0], "lr": 5e-4, "weight_decay": 0.0,
            "epochs_per_iteration": 2, "batch_sequences": 4, "grad_clip": 10.0,
            "gaze_weight": 1.0, "closure_weight": 1.0,
            "actor_bc_class_weights": None,  # inherited semantics from stage_a
            "sde_stochastic": None,  # None = deterministic SDE operation
            "sde_write_gate": None,
            "eval_every": 1, "eval_episodes": 20, "gates": {},
        },
        "stage_c": {
            "updates": 50, "rollout_length": 128, "ppo_epochs": 4, "minibatches": 4,
            "clip_epsilon": 0.2, "gamma": 0.99, "gae_lambda": 0.95,
            "entropy_coef": 0.01, "value_coef": 0.5, "max_grad_norm": 0.5,
            "lr": 3e-4, "weight_decay": 0.0, "critic_warmup_updates": 5,
            "freeze_patterns": [],       # globs on parameter names, frozen for
            "freeze_sensing_steps": 0,   # the first N updates (0: never)
            "auxiliary_bc_weight": [0.1, 0.0], "gaze_bc_weight": [0.1, 0.0],
            "closure_weight": 1.0, "potential_coef": 0.0, "target_kl": None,
            "actor_bc_class_weights": None,  # aux BC inherits stage_a semantics
            "sde_stochastic": None,  # None = deterministic SDE operation
            "sde_write_gate": None,
            "eval_every": 5, "eval_episodes": 20, "gates": {},
        },
    },
}

MODE_COLUMNS = {
    "pretrain": ["epoch", "train_loss", "val_loss", "grad_norm", "lr", "peak_mem_mb"],
    "distill": ["epoch", "train_loss", "val_loss", "distill_loss", "grad_norm", "lr", "peak_mem_mb"],
    "ga": ["generation", "gen_best", "gen_mean", "gen_std", "sigma"],
    "rl": ["rollouts", "reward_mean", "reward_max", "reward_min", "policy_loss", "entropy"],
    # HierarchicalActiveVisiTraining.md: the A->B->C pipeline logs one row
    # per epoch/iteration/update; eval columns fill in on eval steps.
    "hrl": ["stage", "iteration", "train_loss", "actor_bc", "gaze_bc", "closure",
            "holdout_acc", "holdout_balanced_acc", "holdout_macro_f1",
            "holdout_majority_acc", "holdout_logit_var",
            "holdout_per_action_recall", "holdout_pred_freq", "sde_write_frac",
            "value_loss", "ppo_loss", "entropy", "kl", "clip_frac",
            "explained_var", "grad_norm", "lr", "val_return", "val_success",
            "val_ep_len", "val_gaze_err", "correction_rate"],
}
MODES = tuple(MODE_COLUMNS)

def _merge_into(base: dict, over: dict) -> dict:
    """Recursive dict merge: nested sections (train.*, hrl.stage_*) fill in
    per-key over the defaults instead of replacing the whole section, so a
    config may set hrl.stage_c.lr without spelling out every stage key."""
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_into(base[key], value)
        else:
            base[key] = value
    return base


def merge_config(raw: dict) -> dict:
    """Plain dict over DEFAULTS; unknown keys are kept (the agent adds its
    own knobs and reads them back in patches)."""
    return _merge_into(copy.deepcopy(DEFAULTS), raw or {})


def _phase_blocks(phase: dict) -> list[tuple[int, int]]:
    """The (k, nsteps) curriculum of one phase: explicit K blocks, or a
    single flat block k=0 over `steps`. Validates shape; the counts are
    consumed by run_phases and by `check`'s per-block dry runs."""
    if phase.get("blocks"):
        blocks = []
        for entry in phase["blocks"]:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"train.phases block must be [K, steps], got {entry!r}")
            blocks.append((int(entry[0]), int(entry[1])))
        return blocks
    if phase.get("steps") is None:
        raise ValueError(f"train.phases entry needs 'steps' or 'blocks': {phase!r}")
    return [(0, int(phase["steps"]))]


def load_config(path, mode: str | None = None, device: str | None = None) -> dict:
    cfg = merge_config(yaml.safe_load(Path(path).read_text()) or {})
    if mode:
        cfg["mode"] = mode
    if device:
        cfg["device"] = device
    if cfg["mode"] not in MODES:
        raise ValueError(f"unknown mode '{cfg['mode']}' (expected one of: {', '.join(MODES)})")
    if not cfg["model"].get("factory"):
        raise ValueError(
            "model.factory is not set -- point it at your architecture, "
            "e.g. 'models/mynet.py:Net' (see core/train.py 'Plug-in contract')"
        )
    if cfg["train"].get("phases"):
        if cfg["mode"] != "pretrain":
            raise ValueError(
                f"train.phases is only supported in mode 'pretrain' (got '{cfg['mode']}')"
            )
        for phase in cfg["train"]["phases"]:
            if not isinstance(phase, dict) or not phase.get("name"):
                raise ValueError(f"train.phases entries need a 'name': {phase!r}")
            _phase_blocks(phase)  # shape-validates blocks / steps now
            float(phase.get("lr", cfg["train"]["lr"]))
        _parse_guards(cfg["train"])  # structural validation now, loud at check time
    return cfg


def search_path(config_path) -> list[Path]:
    """Where relative plug-in files are looked up."""
    return [Path(config_path).resolve().parent, EXPERIMENTS]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> str:
    if name in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


# ----------------------------------------------------------------- plug-ins

def _resolve_file(name: str, search: Sequence[Path]) -> Path:
    p = Path(name).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p
    else:
        for d in search:
            for cand in (d / p, d / p.name):  # d/p.name: snapshots in run_dir/src
                if cand.is_file():
                    return cand.resolve()
    where = ", ".join(str(d) for d in search)
    raise FileNotFoundError(f"plug-in file '{name}' not found (searched: {where})")


def _modules_in(directory: Path) -> list[str]:
    """Names of imported modules whose file lives directly in `directory`
    (string compare: resolving every module path is slow)."""
    want = os.path.abspath(directory)
    return [
        name for name, mod in list(sys.modules.items())
        if isinstance(getattr(mod, "__file__", None), str)
        and os.path.dirname(os.path.abspath(mod.__file__)) == want
    ]


def _shared_modules() -> list[str]:
    """Modules imported from experiments/ outside core/ -- shared
    libraries such as codetok (experiments/ is on every plug-in's path)."""
    root, core = os.path.join(os.path.abspath(EXPERIMENTS), ""), os.path.join(os.path.abspath(CORE), "")
    return [
        name for name, mod in list(sys.modules.items())
        if isinstance(getattr(mod, "__file__", None), str)
        and os.path.abspath(mod.__file__).startswith(root)
        and not os.path.abspath(mod.__file__).startswith(core)
    ]


def local_sources(path: Path) -> list[Path]:
    """The plug-in file, every module it pulled in from its own directory
    (e.g. an adapter importing the architecture file), every shared
    module imported from experiments/, and the extra files those
    modules list in `__snapshot__` (e.g. codetok's tokenizer.json)."""
    found = {path.resolve()}
    for name in _modules_in(path.resolve().parent) + _shared_modules():
        mod = sys.modules.get(name)
        if mod is None:
            continue
        found.add(Path(mod.__file__).resolve())
        found.update(Path(f).resolve() for f in getattr(mod, "__snapshot__", ()) if Path(f).is_file())
    return sorted(found)


def snapshot_path(source: Path) -> Path:
    """Where a source lands under run_dir/src: its path relative to
    experiments/ (src/models/x.py, src/codetok/__init__.py), else flat."""
    try:
        return source.resolve().relative_to(EXPERIMENTS)
    except ValueError:
        return Path(source.name)


def _load_file(path: Path):
    """Execute a plug-in file as a fresh module -- never a cached one, so
    an edited model file is picked up even inside a long-lived repl. Its
    sibling modules and shared experiments/ modules are re-imported fresh
    too (except core's own). experiments/ itself is importable, so any
    plug-in can `import codetok`."""
    tag = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    name = f"llung_plugin_{path.stem}_{tag}"
    stale = _shared_modules()
    if path.parent.resolve() != CORE:
        stale += _modules_in(path.parent.resolve())
    for old in stale:
        sys.modules.pop(old, None)
    if str(EXPERIMENTS) not in sys.path:
        sys.path.append(str(EXPERIMENTS))
    if str(path.parent) not in sys.path:  # let it import its siblings
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_object(spec: str, search: Sequence[Path], builtins: dict | None = None):
    """'file.py:Name' | 'pkg.module:Name' | builtin name -> (object, source file)."""
    builtins = builtins or {}
    spec = builtins.get(spec, spec)
    where, sep, attr = str(spec).rpartition(":")
    if not (sep and where and attr):
        known = f"a built-in ({', '.join(builtins)}) or " if builtins else ""
        raise ValueError(f"unknown factory '{spec}': expected {known}'file.py:Name' or 'package.module:Name'")
    if where.endswith(".py"):
        source = _resolve_file(where, search)
        module = _load_file(source)
    else:
        module = importlib.import_module(where)
        source = Path(module.__file__) if getattr(module, "__file__", None) else None
    if not hasattr(module, attr):
        raise AttributeError(f"'{attr}' not found in {source or where}")
    return getattr(module, attr), source


def build(section: dict, search: Sequence[Path], builtins: dict | None = None, **extra):
    """Call a config section's factory with the rest of the section."""
    kwargs = dict(section)
    spec = kwargs.pop("factory", None)
    if not spec:
        raise ValueError(f"config section has no 'factory': {section}")
    factory, source = load_object(spec, search, builtins)
    return factory(**kwargs, **extra), source


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
        return type(obj)(*(to_device(v, device) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def describe(obj) -> str:
    """Shape summary for check(): 'float32[256, 8, 1]', nested."""
    if isinstance(obj, torch.Tensor):
        return f"{str(obj.dtype).removeprefix('torch.')}{list(obj.shape)}"
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{k}: {describe(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (list, tuple)):
        return "(" + ", ".join(describe(v) for v in obj) + ")"
    return type(obj).__name__


def batch_len(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.shape[0]
    if isinstance(obj, dict):
        return batch_len(next(iter(obj.values())))
    return batch_len(obj[0])


def batch_slice(obj, i: int, j: int):
    if isinstance(obj, torch.Tensor):
        return obj[i:j]
    if isinstance(obj, dict):
        return {k: batch_slice(v, i, j) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(batch_slice(v, i, j) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(batch_slice(v, i, j) for v in obj)
    return obj


def load_weights(path: Path) -> dict:
    """A state_dict from .safetensors, a raw .pt/.bin state_dict, or an
    engine checkpoint ({"model": state_dict, ...}). Engine checkpoints
    may carry python-side extras (rng/aux); a weights_only=True load of
    those can fail on an unexpected global, so fall back to a full load
    (run-dir checkpoints are trusted by construction)."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        print(f"init: {path} needs a full load (engine checkpoint extras); "
              "reloading with weights_only=False", flush=True)
        obj = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
    if not isinstance(obj, dict):
        raise TypeError(f"{path} holds a {type(obj).__name__}, not a state_dict")
    return obj


def apply_init(model: torch.nn.Module, init: dict, search: Sequence[Path], sources: list) -> str:
    """Warm start `model` from init.checkpoint; returns a load report."""
    path = Path(init["checkpoint"]).expanduser()
    path = path if path.is_absolute() else _resolve_file(str(path), search)
    if not path.is_file():
        raise FileNotFoundError(f"init.checkpoint {path} does not exist")
    sd = load_weights(path)
    if init.get("convert"):
        fn, src = load_object(init["convert"], search)
        sources.extend(local_sources(src) if src else [])
        sd = fn(sd)
    own = model.state_dict()
    matched = [k for k, v in sd.items() if k in own and own[k].shape == v.shape]
    mismatched = [f"{k} {list(sd[k].shape)}->{list(own[k].shape)}" for k in sd if k in own and own[k].shape != sd[k].shape]
    unexpected = [k for k in sd if k not in own]
    # sparse tensors (e.g. the NextLat simplicial buffers) have no data_ptr
    ptr_ok = [k for k in matched if not own[k].is_sparse]
    loaded_ptrs = {own[k].data_ptr() for k in ptr_ok}
    missing = [k for k in own if k not in sd and (own[k].is_sparse or own[k].data_ptr() not in loaded_ptrs)]  # tied = loaded
    if init.get("strict"):
        model.load_state_dict(sd, strict=True)
        how = "load_state_dict(strict)"
    elif hasattr(model, "warm_start_from"):
        model.warm_start_from(sd)
        how = "model.warm_start_from"
    else:
        model.load_state_dict({k: sd[k] for k in matched}, strict=False)
        how = "load_state_dict(matching keys)"
    n_loaded = sum(own[k].numel() for k in matched)
    n_total = sum(p.numel() for p in model.parameters())

    def few(keys):
        return f"{len(keys)}" + (f" ({', '.join(keys[:6])}{', ...' if len(keys) > 6 else ''})" if keys else "")

    return (
        f"init: {path} via {how}: {len(matched)} tensors / {n_loaded:,} values copied "
        f"(model has {n_total:,} params); missing {few(missing)}; "
        f"unexpected {few(unexpected)}; shape-mismatch {few(mismatched)}"
    )


def autocast(cfg: dict, device: str):
    amp = str(cfg["train"].get("amp", "none")).lower()
    if amp not in ("none", "bf16"):
        raise ValueError(f"unknown train.amp '{amp}' (none | bf16)")
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp == "bf16")


def lr_at(step: int, total: int, tr: dict) -> float:
    """Learning rate for optimizer step `step` (0-based) of `total`."""
    base, warmup = float(tr["lr"]), int(tr.get("warmup_steps", 0))
    if step < warmup:
        return base * (step + 1) / warmup
    schedule = str(tr.get("lr_schedule", "constant"))
    if schedule == "constant":
        return base
    if schedule == "cosine":
        floor = float(tr.get("min_lr_frac", 0.1))
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        # float(): np.cos would make this an np.float64, which then rides
        # in optimizer.param_groups into checkpoints -- and a numpy scalar
        # breaks weights_only=True warm-start loads (v36-p2 parity bug).
        return float(base * (floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress))))
    raise ValueError(f"unknown train.lr_schedule '{schedule}' (constant | cosine)")


def default_loss(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if torch.is_floating_point(y):
        return F.mse_loss(out, y)
    return F.cross_entropy(out.reshape(-1, out.size(-1)), y.reshape(-1))


# --------------------------------------------------------------- experiment

class Experiment:
    """A built (task, model) pair plus the loss/metric hooks. No I/O."""

    def __init__(self, cfg: dict, search: Sequence[Path], device: str):
        self.cfg, self.device = cfg, device
        if cfg["mode"] == "hrl":
            # The hrl pipeline builds its env/teacher/demo adapters itself
            # (core/hrl); the engine only owns the model.
            self.task, task_src = None, None
        else:
            self.task, task_src = build(cfg["task"], search, BUILTIN_TASKS, seed=int(cfg["seed"]))
        model, model_src = build(cfg["model"], search)
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"model.factory returned {type(model).__name__}, not a torch.nn.Module")
        self.sources = []
        for src in (model_src, task_src):
            if src is not None:
                self.sources.extend(s for s in local_sources(src) if s not in self.sources)
        self.init_report = None
        if (cfg.get("init") or {}).get("checkpoint"):
            self.init_report = apply_init(model, cfg["init"], search, self.sources)
            print(self.init_report, flush=True)
        self.model = model.to(device)
        self.val = None if self.task is None else to_device(self.task.val, device)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def batch(self, n: int, step: int):
        return to_device(self.task.sample(n, step), self.device)

    def loss(self, out, y) -> torch.Tensor:
        fn = getattr(self.task, "loss", None)
        return fn(out, y) if fn else default_loss(out, y)

    @property
    def custom_loss(self) -> bool:
        """The model computes its own objective (training_loss hook)."""
        return callable(getattr(self.model, "training_loss", None))

    def compute_loss(self, x, y) -> tuple[torch.Tensor, dict]:
        """(loss, parts) for one batch: the model's training_loss hook if it
        has one, else task loss on model(x) (parts: {})."""
        if self.custom_loss:
            loss, parts = self.model.training_loss(x, y)
            return loss, {k: float(v) for k, v in (parts or {}).items()}
        return self.loss(self.model(x), y), {}

    def distill_loss(self, s_out, t_out, y) -> torch.Tensor:
        fn = getattr(self.task, "distill_loss", None)
        if fn:
            return fn(s_out, t_out, y)
        if torch.is_floating_point(y):
            return F.mse_loss(s_out, t_out)
        temp = float(self.cfg["distill"]["temperature"])
        c = s_out.size(-1)
        return F.kl_div(
            F.log_softmax(s_out / temp, -1).reshape(-1, c),
            F.softmax(t_out / temp, -1).reshape(-1, c),
            reduction="batchmean",
        ) * temp * temp

    def reward(self, x, actions, y) -> torch.Tensor:
        fn = getattr(self.task, "reward", None)
        return (fn(x, actions, y) if fn else (actions == y)).float()

    @torch.no_grad()
    def evaluate(self) -> tuple[float, dict]:
        """Validation loss + task metrics on the fixed val batch, in chunks
        of train.eval_batch_size (metrics are chunk-size-weighted means).
        hrl mode has no task val batch; stages evaluate through
        hrl.evaluate on the environment adapter instead."""
        if self.cfg["mode"] == "hrl":
            return 0.0, {}
        was_training = self.model.training
        self.model.eval()
        x, y = self.val
        n = batch_len(x)
        chunk = max(1, int(self.cfg["train"].get("eval_batch_size", 64)))
        fn = getattr(self.task, "metrics", None)
        loss, sums = 0.0, {}
        for i in range(0, n, chunk):
            xs, ys = batch_slice(x, i, i + chunk), batch_slice(y, i, i + chunk)
            w = batch_len(xs) / n
            with autocast(self.cfg, self.device):
                if self.custom_loss:  # the model's objective; parts -> val_<k>
                    l, parts = self.compute_loss(xs, ys)
                    loss += float(l) * w
                    metrics = {f"val_{k}": v for k, v in parts.items()}
                else:
                    out = self.model(xs)
                    loss += float(self.loss(out, ys)) * w
                    metrics = fn(out, ys) if fn else {}
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v) * w
        self.model.train(was_training)
        return loss, {k: round(v, 6) for k, v in sums.items()}


def _base_optimizer(name: str, param_groups: list[dict], lr: float, wd: float,
                    betas: tuple | None = None) -> torch.optim.Optimizer:
    extra = {"betas": tuple(betas)} if betas else {}
    if name == "adam":
        return torch.optim.Adam(param_groups, lr=lr, weight_decay=wd, **extra)
    if name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd, **extra)
    if name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"unknown optimizer '{name}' (adam | adamw | sgd)")


def make_optimizer(named_params, tr: dict) -> torch.optim.Optimizer:
    """Build the optimizer from `train` config.

    Without `train.param_groups`: one group over every parameter, exactly
    as before. With it: each entry `{match: <glob on the parameter NAME>,
    weight_decay, lr_mult}` forms a group (first match wins; a catch-all
    '*' rule is required so no parameter is skipped). A pattern that
    matches nothing, or a parameter no pattern covers, raises here -- the
    run fails in `cli.py check`, not silently in training. Matching runs
    ONCE at construction, so a 50M-param model pays no per-step cost.
    `lr_mult` rides on the group; the training loop multiplies the
    scheduled lr by it (`lr_at(...) * group['lr_mult']`)."""
    entries = list(named_params)
    name = str(tr["optimizer"]).lower()
    lr, wd = float(tr["lr"]), float(tr["weight_decay"])
    betas = tr.get("betas")
    if betas is not None:
        betas = (float(betas[0]), float(betas[1]))
    rules = tr.get("param_groups") or []
    if not rules:
        return _base_optimizer(name, [{"params": [p for _, p in entries]}], lr, wd, betas)
    compiled = []
    for rule in rules:
        pat = rule.get("match") if isinstance(rule, dict) else None
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"train.param_groups entry needs a 'match' glob: {rule!r}")
        compiled.append((pat, float(rule.get("weight_decay", wd)), float(rule.get("lr_mult", 1.0))))
    buckets: list[list] = [[] for _ in compiled]
    for pname, p in entries:
        for i, (pat, _, _) in enumerate(compiled):
            if fnmatch.fnmatchcase(pname, pat):
                buckets[i].append(p)
                break
        else:
            raise ValueError(
                f"train.param_groups: no 'match' rule covers parameter '{pname}' "
                "(add a catch-all {'match': '*'} rule)"
            )
    groups = []
    for (pat, gwd, mult), bucket in zip(compiled, buckets):
        if not bucket:
            raise ValueError(f"train.param_groups: pattern '{pat}' matched no parameters")
        groups.append({"params": bucket, "weight_decay": gwd, "lr": lr, "lr_mult": mult})
    return _base_optimizer(name, groups, lr, wd, betas)


class _LabelSmoothing:
    """Gated `F.cross_entropy` label-smoothing patch (v35's LS_CURRENT
    global, made generic). Installed only for the duration of a training
    loop and restored on exit. `on` is re-evaluated every optimizer step
    via `label_smoothing_active`, so a model can smooth only some phases
    (e.g. phase 2 of a curriculum) while phase 1 and eval stay clean."""

    def __init__(self, amount: float):
        self.amount = float(amount)
        self.on = False
        self._orig = None

    def __enter__(self):
        if self.amount <= 0:
            return self
        self._orig = F.cross_entropy
        gate = self

        def patched(*args, **kw):
            if gate.on and "label_smoothing" not in kw:
                kw["label_smoothing"] = gate.amount
            return gate._orig(*args, **kw)

        F.cross_entropy = patched
        return self

    def __exit__(self, *exc):
        if self._orig is not None:
            F.cross_entropy = self._orig
            self._orig = None
        return False


def label_smoothing_active(model, tr: dict) -> bool:
    """Whether smoothing applies to THIS step. A model plug-in may carry a
    `label_smoothing_on` attribute (bool, or zero-arg callable consulted
    per step); absent means always on when configured."""
    if float(tr.get("label_smoothing", 0.0)) <= 0:
        return False
    hook = getattr(model, "label_smoothing_on", None)
    if callable(hook):
        return bool(hook())
    if hook is not None:
        return bool(hook)
    return True


# ------------------------------------------------------------------- runner

AUX_VERSION = 1  # bump when save_aux/load_aux payloads change shape


def save_aux(model) -> dict | None:
    """The model's PYTHON-side state (whitener EMAs, queues, counters --
    anything not in state_dict), via its optional save_aux() hook.
    Versioned: load warns + cold-starts on mismatch instead of crashing."""
    hook = getattr(model, "save_aux", None)
    if not callable(hook):
        return None
    return {"version": AUX_VERSION, "state": hook()}


def load_aux(model, aux: dict | None) -> None:
    if not aux:
        return
    if int(aux.get("version", -1)) != AUX_VERSION:
        print(f"resume: aux state version {aux.get('version')} != {AUX_VERSION} "
              "-- cold-starting model-side state", flush=True)
        return
    model.load_aux(aux["state"])


def _numpy_rng_state() -> dict:
    """Portable numpy RNG state: raw get_state() holds a ndarray plus
    numpy SCALARS in the tail (cached_gaussian is np.float64), which
    weights_only=True loads refuse -- bytes + Python primitives load
    anywhere."""
    name, keys, pos, *rest = np.random.get_state()
    rest = [int(x) if isinstance(x, (int, np.integer)) else float(x) for x in rest]
    return {"name": name, "keys": keys.tobytes(), "pos": int(pos), "rest": rest}


def _numpy_rng_restore(d: dict) -> None:
    np.random.set_state((d["name"], np.frombuffer(d["keys"], dtype=np.uint32).copy(),
                         int(d["pos"]), *d["rest"]))


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(),
             "numpy": _numpy_rng_state(),
             "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict | None) -> None:
    """Bit-exact continuation needs the RNG where the checkpoint left it
    (dropout). Global, restored AFTER task/model construction (which must
    replay its own init draws under the run seed)."""
    if not state:
        print("resume: checkpoint holds no RNG state -- continuing unseeded", flush=True)
        return
    torch.set_rng_state(state["torch"])
    _numpy_rng_restore(state["numpy"])
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class GuardTrip(RuntimeError):
    """A train.guards abort condition fired. The message starts with the
    guard's `abort` name, so FAILED greps find it (v35's 'ROUTER LOCKED:
    ...' style)."""


def _parse_guards(tr: dict) -> list[dict]:
    """Structural validation of train.guards (load_config time): each
    guard needs a metric, exactly one of above/below, integer streak /
    window >= 1. The metric-exists check needs the run's columns, so it
    lives in _Guards (run start) and in `check()` (dry run)."""
    out = []
    for i, g in enumerate(tr.get("guards") or []):
        where = f"train.guards[{i}]"
        if not isinstance(g, dict) or not isinstance(g.get("metric"), str):
            raise ValueError(f"{where}: needs a 'metric' name, got {g!r}")
        above, below = g.get("above"), g.get("below")
        if (above is None) == (below is None):
            raise ValueError(f"{where} ({g['metric']}): exactly one of 'above' / 'below'")
        streak, window = int(g.get("streak", 1)), g.get("window")
        if streak < 1:
            raise ValueError(f"{where} ({g['metric']}): streak must be >= 1, got {streak}")
        if window is not None and int(window) < 1:
            raise ValueError(f"{where} ({g['metric']}): window must be >= 1, got {window}")
        out.append({"metric": g["metric"],
                    "above": None if above is None else float(above),
                    "below": None if below is None else float(below),
                    "streak": streak,
                    "window": None if window is None else int(window),
                    "abort": str(g.get("abort") or g["metric"].upper())})
    return out


class _Guards:
    """The live guard state for one run: per-guard value history (for
    window medians) and consecutive-violation streaks. `check` is called
    by the modes after every logged row; a trip raises GuardTrip."""

    def __init__(self, tr: dict, fields: list[str]):
        self.guards = _parse_guards(tr)
        for g in self.guards:
            if g["metric"] not in fields:
                raise ValueError(
                    f"train.guards watches '{g['metric']}', which this run does not log "
                    f"(columns: {', '.join(f for f in fields if f not in ('step', 'wall'))})"
                )
        self._hist = [collections.deque(maxlen=g["window"] or 1) for g in self.guards]
        self._streak = [0] * len(self.guards)

    def check(self, row: dict) -> None:
        for i, g in enumerate(self.guards):
            try:
                v = float(row[g["metric"]])
            except (KeyError, TypeError, ValueError):
                continue  # a row without the metric cannot violate
            hist = self._hist[i]
            hist.append(v)
            if g["window"]:
                if len(hist) < g["window"]:
                    continue  # v35 semantics: judge only a FULL window
                value = float(np.median(hist))
            else:
                value = v
            bad = value > g["above"] if g["above"] is not None else value < g["below"]
            self._streak[i] = self._streak[i] + 1 if bad else 0
            if self._streak[i] >= g["streak"]:
                cmp = f">{g['above']:g}" if g["above"] is not None else f"<{g['below']:g}"
                raise GuardTrip(
                    f"{g['abort']}: {g['metric']} {value:.6g} {cmp} "
                    f"for {self._streak[i]} consecutive rows"
                )

    def state(self) -> dict:
        """Streak + window history for checkpoints: a chunked run must not
        lose a 19-step violation count at a chunk boundary."""
        return {"streak": list(self._streak),
                "hist": [list(h) for h in self._hist]}

    def restore(self, state: dict | None) -> None:
        if not state:
            return
        for i, streak in enumerate(state.get("streak", [])):
            if i < len(self._streak):
                self._streak[i] = int(streak)
        for i, hist in enumerate(state.get("hist", [])):
            if i < len(self._hist):
                self._hist[i].clear()
                self._hist[i].extend(hist)


class ChunkStop(Exception):
    """train.chunk_steps budget spent: snapshot + exit 2, NO sentinel."""


class ResumeError(ValueError):
    """A resume request that cannot be honored (nothing to resume, DONE,
    live pid, changed columns...)."""


class Runner:
    """metrics.csv + TensorBoard + checkpoints, one row per step.

    append=(header, rows) switches to RESUME mode: metrics.csv is opened
    for appending, the existing header must match the columns this config
    would write (a mid-run config change is a ResumeError), and rows whose
    (phase, K, step) key was already logged are skipped -- a crash between
    a row and its checkpoint cannot double-log.

    chunk_limit > 0 arms the chunk-stop budget (train.chunk_steps): the
    NEXT mode to call chunk_stop() past the limit snapshots (weights +
    optimizer + aux + RNG) and raises ChunkStop; execute() then writes the
    CHUNKED marker and exits 2 without a verdict."""

    def __init__(self, mode: str, exp: Experiment, run_dir: Path,
                 append: tuple[list[str] | None, list[dict]] | None = None):
        self.mode, self.exp, self.run_dir = mode, exp, run_dir
        self.cfg, self.model, self.device = exp.cfg, exp.model, exp.device
        self.step = 0
        self.t0 = time.time()
        self.resume_ckpt: dict | None = None
        self.chunk_limit = 0
        # One val forward up front: it fixes the metric columns AND fails
        # fast (-> FAILED) when model and task don't fit together.
        _, metrics = exp.evaluate()
        self.fields = metric_fields(mode, exp, metrics, train_part_names(exp))
        if append is None:
            self._seen: set = set()
            self._f = (run_dir / "metrics.csv").open("w", newline="")
        else:
            header, rows = append
            if header is not None and list(header) != self.fields:
                raise ResumeError(
                    "metrics columns changed between chunks: file has "
                    f"{list(header)}, this config writes {self.fields} -- "
                    "refusing to append mismatched rows"
                )
            self._seen = {(r.get("phase"), r.get("K"), r["step"]) for r in rows}
            self._f = (run_dir / "metrics.csv").open("a", newline="")
        self.csv = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction="ignore")
        if append is None:
            self.csv.writeheader()
        self.guards = _Guards(self.cfg["train"], self.fields)
        self.tb = SummaryWriter(log_dir=str(run_dir))
        ckpt = self.cfg["train"].get("checkpoint_dir")
        self.ckpt_dir = Path(ckpt).expanduser() if ckpt else run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Local mirror dir for latest.pt: resume reads THIS path, so a
        # run whose checkpoint_dir lives on an external drive still
        # resumes with the drive absent. When checkpoint_dir is unset
        # the mirror path equals ckpt_dir and the mirror write is
        # skipped (same file).
        self.local_ckpt_dir = run_dir / "checkpoints"
        self.local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    def log(self, row: dict) -> None:
        row = {"step": self.step, "wall": round(time.time() - self.t0, 3), **row}
        key = (row.get("phase"), row.get("K"), row["step"])
        if key in self._seen:
            print(f"resume: skipping duplicate metrics row {key}", flush=True)
            return
        self._seen.add(key)
        self.csv.writerow(row)
        self._f.flush()  # the agent tails this file; every row must land
        for key2, value in row.items():
            if key2 not in ("step", "wall") and isinstance(value, (int, float)):
                self.tb.add_scalar(key2, value, self.step)
        self.tb.flush()  # live TensorBoard: don't wait for flush_secs (120 s)
        self.guards.check(row)  # train.guards abort AFTER the row lands

    def checkpoint(self, extra: dict | None = None, opt: torch.optim.Optimizer | None = None) -> None:
        state = {
            "mode": self.mode,
            "step": self.step,
            "config": self.cfg,
            "model": self.model.state_dict(),
            "rng": _rng_state(),
            "aux": save_aux(self.model),
            "guards": self.guards.state(),
            **({"optimizer": opt.state_dict()} if opt is not None else {}),
            **(extra or {}),
        }
        # Write-then-rename: a crash mid-save must not corrupt the
        # resume point (os.replace is atomic on POSIX).
        for dest in (self.ckpt_dir / f"step_{self.step}.pt",
                     self.ckpt_dir / "latest.pt"):
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            torch.save(state, tmp)
            os.replace(tmp, dest)
        # Local latest.pt mirror (skipped when it IS the primary).
        if self.local_ckpt_dir != self.ckpt_dir:
            mirror = self.local_ckpt_dir / "latest.pt"
            tmp = mirror.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            os.replace(tmp, mirror)
        keep = int(self.cfg["train"].get("keep_checkpoints", 0))
        if keep > 0:
            steps = sorted(self.ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            for old in steps[:-keep]:
                old.unlink(missing_ok=True)

    def chunk_stop(self, opt: torch.optim.Optimizer, extra: dict | None = None) -> None:
        """Raise ChunkStop when the chunk budget is spent (modes call this
        after logging each step; the snapshot lives in checkpoints/).
        `extra` rides into the checkpoint (hrl stage-controller state)."""
        if self.chunk_limit and self.step >= self.chunk_limit:
            self.checkpoint(opt=opt, extra=extra)
            print(f"chunk stop at step {self.step} (budget {self.chunk_limit}); "
                  "resume to continue", flush=True)
            raise ChunkStop(self.step)

    def close(self) -> None:
        self.tb.close()
        self._f.close()


def metric_fields(mode: str, exp: "Experiment", metrics: dict, train_parts: list[str] | None = None) -> list[str]:
    """The metrics.csv header a run will have: mode columns, eval metrics,
    train_<k> for the parts training_loss returns IN TRAINING (eval-only
    parts such as accuracy sweeps get no empty train_ column), wall.
    Phase-curriculum runs (train.phases) replace the epoch header with a
    step header carrying phase and K."""
    if mode == "pretrain" and exp.cfg["train"].get("phases"):
        cols = ["step", "phase", "K", "train_loss", "val_loss", "grad_norm",
                "lr", "peak_mem_mb"]
    else:
        cols = MODE_COLUMNS[mode]
    if not exp.custom_loss:
        train_cols = []
    elif train_parts is not None:
        train_cols = [f"train_{k}" for k in train_parts]
    else:
        train_cols = [f"train_{k[4:]}" for k in metrics if k.startswith("val_")]
    return ["step", *cols, *(k for k in metrics if k not in cols), *train_cols, "wall"]


def train_part_names(exp: "Experiment") -> list[str] | None:
    """The parts a training_loss model reports in training mode: one dry
    call without grad on a tiny batch (deterministic; no optimizer step)."""
    if not exp.custom_loss:
        return None
    was = exp.model.training
    exp.model.train()
    try:
        x, y = exp.batch(min(int(exp.cfg["train"]["batch_size"]), 2), 10**9)
        with torch.no_grad(), autocast(exp.cfg, exp.device):
            _, parts = exp.compute_loss(x, y)
    finally:
        exp.model.train(was)
    return list(parts)


def _due(step: int, total: int, every: int) -> bool:
    return step % max(every, 1) == 0 or step == total


# --------------------------------------------------------------------- modes

def run_ga(r: Runner) -> None:
    """One generation = evaluate N parameter vectors on the val batch.
    Genomes start as gaussian perturbations of the model's OWN init, so
    whatever init scheme the architecture uses is respected."""
    tr, exp = r.cfg["train"], r.exp
    params = list(r.model.parameters())
    base = parameters_to_vector(params).detach().cpu()
    g = torch.Generator().manual_seed(int(r.cfg["seed"]) + 3)
    pop_size, sigma = int(tr["pop_size"]), float(tr["sigma"])
    pop = [base.clone()] + [base + sigma * torch.randn(base.shape, generator=g) for _ in range(pop_size - 1)]
    elite_n = max(1, int(pop_size * float(tr["elite_frac"])))
    x, y = exp.val
    generations = int(tr["generations"])
    r.model.eval()

    @torch.no_grad()
    def fitness(vec: torch.Tensor) -> float:  # lower is better
        vector_to_parameters(vec.to(r.device), params)
        return float(exp.compute_loss(x, y)[0])

    for generation in range(1, generations + 1):
        r.step = generation
        losses = torch.tensor([fitness(v) for v in pop])
        order = losses.argsort()
        elites = [pop[int(i)] for i in order[:elite_n]]
        vector_to_parameters(elites[0].to(r.device), params)
        _, metrics = exp.evaluate()
        r.log(
            {
                "generation": generation,
                "gen_best": round(float(losses[order[0]]), 6),
                "gen_mean": round(float(losses.mean()), 6),
                "gen_std": round(float(losses.std()) if len(pop) > 1 else 0.0, 6),
                "sigma": round(sigma, 6),
                **metrics,
            }
        )
        if _due(generation, generations, int(tr["checkpoint_every"])):
            r.checkpoint({"genome": elites[0].clone()})
        # tournament selection (on cached fitness) -> uniform crossover
        # -> gaussian mutation; elites survive unchanged.
        t = max(1, min(int(tr["tournament"]), len(pop)))

        def pick() -> torch.Tensor:
            idx = torch.randperm(len(pop), generator=g)[:t]
            return pop[int(idx[losses[idx].argmin()])]

        parents = [pick() for _ in range(pop_size - elite_n)]
        children = []
        for i in range(0, len(parents) - 1, 2):
            a, b = parents[i], parents[i + 1]
            mask = torch.rand(a.shape, generator=g) < 0.5
            children.append(torch.where(mask, a, b) + torch.randn(a.shape, generator=g) * sigma)
            children.append(torch.where(mask, b, a) + torch.randn(a.shape, generator=g) * sigma)
        if len(children) < len(parents):  # odd count: mutate the leftover parent
            children.append(parents[-1] + torch.randn(base.shape, generator=g) * sigma)
        pop = elites + children
        sigma *= float(tr["sigma_decay"])
    vector_to_parameters(elites[0].to(r.device), params)


def run_pretrain(r: Runner, teacher: torch.nn.Module | None = None) -> None:
    tr, exp = r.cfg["train"], r.exp
    alpha = float(r.cfg["distill"]["alpha"]) if teacher is not None else 0.0
    opt = make_optimizer(r.model.named_parameters(), tr)
    epochs, per_epoch, bs = int(tr["epochs"]), int(tr["batches_per_epoch"]), int(tr["batch_size"])
    accum = max(1, int(tr.get("grad_accum", 1)))
    total_steps, opt_step = epochs * per_epoch, 0
    start_epoch = 1
    if r.resume_ckpt is not None:
        ck = r.resume_ckpt
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        else:
            print("resume: checkpoint has no optimizer state -- fresh optimizer", flush=True)
        start_epoch = int(ck["step"]) + 1
        opt_step = (start_epoch - 1) * per_epoch
        print(f"resume: continuing at epoch {start_epoch}/{epochs}", flush=True)
    if start_epoch > epochs:
        raise ResumeError(f"checkpoint is at epoch {start_epoch - 1} of {epochs} -- nothing to resume")
    if teacher is not None and exp.custom_loss:
        raise ValueError("distill needs model outputs; this model computes its own loss (training_loss)")
    cuda = torch.device(r.device).type == "cuda"
    smoothing = _LabelSmoothing(float(tr.get("label_smoothing", 0.0)))
    with smoothing:
        for epoch in range(1, epochs + 1):
            r.step = epoch
            r.model.train()
            smoothing.on = label_smoothing_active(r.model, tr)
            total = distill_total = grad_norm = 0.0
            part_sums: dict[str, float] = {}
            if cuda:
                torch.cuda.reset_peak_memory_stats(r.device)
            for _ in range(per_epoch):
                for group in opt.param_groups:
                    group["lr"] = lr_at(opt_step, total_steps, tr) * float(group.get("lr_mult", 1.0))
                opt.zero_grad(set_to_none=True)
                for micro in range(accum):
                    x, y = exp.batch(bs, opt_step * accum + micro)
                    with autocast(r.cfg, r.device):
                        if exp.custom_loss:
                            loss, parts = exp.compute_loss(x, y)
                            for k, v in parts.items():
                                part_sums[k] = part_sums.get(k, 0.0) + v / (accum * per_epoch)
                        else:
                            out = r.model(x)
                            loss = exp.loss(out, y)
                        if teacher is not None:
                            with torch.no_grad():
                                t_out = teacher(x)
                            d_loss = exp.distill_loss(out, t_out, y)
                            distill_total += float(d_loss.detach()) / accum
                            loss = (1 - alpha) * loss + alpha * d_loss
                    (loss / accum).backward()
                    total += float(loss.detach()) / accum
                grad_norm = float(torch.nn.utils.clip_grad_norm_(r.model.parameters(), float(tr["grad_clip"])))
                opt.step()
                opt_step += 1
            val_loss, metrics = exp.evaluate()
            row = {
                "epoch": epoch,
                "train_loss": round(total / max(per_epoch, 1), 6),
                "val_loss": round(val_loss, 6),
                "grad_norm": round(grad_norm, 6),
                "lr": float(f"{opt.param_groups[0]['lr']:.6g}"),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated(r.device) / 2**20, 1) if cuda else 0.0,
                **metrics,
                **{f"train_{k}": round(v, 6) for k, v in part_sums.items()},
            }
            if teacher is not None:
                row["distill_loss"] = round(distill_total / max(per_epoch, 1), 6)
            r.log(row)
            if _due(epoch, epochs, int(tr["checkpoint_every"])):
                r.checkpoint(opt=opt)
            if epoch < epochs:  # never chunk-stop on the final step
                r.chunk_stop(opt)


def run_phases(r: Runner) -> None:
    """Named step curriculum over `train.phases` (P1): every phase is a
    list of (k, nsteps) blocks -- flat phases are one block at k=0. One
    optimizer step AND one metrics row per step. The lr schedule resets
    INSIDE every block (a cosine decays within each K stage, v35's
    P2_LR_PER_BLOCK made generic). Before every step the model hook
    `set_loop_context(phase, k, block, block_steps, fast_warm)` is called
    when defined; the engine never interprets the values."""
    tr, exp = r.cfg["train"], r.exp
    opt = make_optimizer(r.model.named_parameters(), tr)
    bs, accum = int(tr["batch_size"]), max(1, int(tr.get("grad_accum", 1)))
    cuda = torch.device(r.device).type == "cuda"
    blocks = [(phase, k, n) for phase in tr["phases"] for k, n in _phase_blocks(phase)]
    total = sum(n for _, _, n in blocks)
    hook = getattr(r.model, "set_loop_context", None)
    if not callable(hook):
        hook = None
    step = 0
    if r.resume_ckpt is not None:
        ck = r.resume_ckpt
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        else:
            print("resume: checkpoint has no optimizer state -- fresh optimizer", flush=True)
        step = int(ck["step"])
        print(f"resume: continuing at step {step}/{total}", flush=True)
    if step >= total:
        raise ResumeError(f"checkpoint is at step {step} of {total} -- nothing to resume")
    # Fast-forward the curriculum: `skip` counts steps already done, walking
    # blocks in order; the surviving offset restarts mid-block exactly.
    skip = step
    smoothing = _LabelSmoothing(float(tr.get("label_smoothing", 0.0)))
    with smoothing:
        for phase, k, nsteps in blocks:
            name = str(phase.get("name", "phase"))
            sched = {
                "lr": float(phase.get("lr", tr["lr"])),
                "warmup_steps": int(phase.get("warmup_steps", tr.get("warmup_steps", 0))),
                "lr_schedule": phase.get("lr_schedule", tr.get("lr_schedule", "constant")),
                "min_lr_frac": tr.get("min_lr_frac", 0.1),
            }
            fast_n = int(phase.get("fast_warm_steps", 0))
            start_j = 0
            if skip >= nsteps:
                skip -= nsteps
                continue
            start_j = skip
            skip = 0
            for j in range(start_j, nsteps):
                step += 1
                r.step = step
                r.model.train()
                if hook is not None:
                    hook(phase=name, k=k, block=j, block_steps=nsteps,
                         fast_warm=j < fast_n)
                # AFTER the context hook: a model's label_smoothing_on veto
                # must see THIS step's phase, not the previous one.
                smoothing.on = label_smoothing_active(r.model, tr)
                for group in opt.param_groups:
                    group["lr"] = lr_at(j, nsteps, sched) * float(group.get("lr_mult", 1.0))
                opt.zero_grad(set_to_none=True)
                total_loss = grad_norm = 0.0
                part_sums: dict[str, float] = {}
                if cuda:
                    torch.cuda.reset_peak_memory_stats(r.device)
                for micro in range(accum):
                    x, y = exp.batch(bs, step * accum + micro)
                    with autocast(r.cfg, r.device):
                        loss, parts = exp.compute_loss(x, y)
                        for key, v in parts.items():
                            part_sums[key] = part_sums.get(key, 0.0) + v / accum
                    (loss / accum).backward()
                    total_loss += float(loss.detach()) / accum
                grad_norm = float(torch.nn.utils.clip_grad_norm_(r.model.parameters(), float(tr["grad_clip"])))
                opt.step()
                val_loss, metrics = exp.evaluate()
                r.log(
                    {
                        "phase": name,
                        "K": k,
                        "train_loss": round(total_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "grad_norm": round(grad_norm, 6),
                        "lr": float(f"{opt.param_groups[0]['lr']:.6g}"),
                        "peak_mem_mb": round(torch.cuda.max_memory_allocated(r.device) / 2**20, 1) if cuda else 0.0,
                        **metrics,
                        **{f"train_{key}": round(v, 6) for key, v in part_sums.items()},
                    }
                )
                if _due(step, total, int(tr["checkpoint_every"])):
                    r.checkpoint(opt=opt)
                if step < total:  # never chunk-stop on the final step
                    r.chunk_stop(opt)


def run_rl(r: Runner) -> None:
    """Contextual bandit: the model's output logits (last dim) define a
    categorical policy per input; task.reward scores the sampled actions.
    REINFORCE with a running-mean baseline; one step = one update from
    `rollouts` inputs."""
    tr, exp = r.cfg["train"], r.exp
    if exp.custom_loss:
        raise ValueError("rl needs policy logits from model(x); this model computes its own loss (training_loss)")
    beta, steps = float(tr["entropy_beta"]), int(tr["steps"])
    opt = make_optimizer(r.model.named_parameters(), tr)
    baseline = 0.0
    r.model.train()
    for step in range(1, steps + 1):
        r.step = step
        x, y = exp.batch(int(tr["rollouts"]), 10_000_000 + step)
        dist = torch.distributions.Categorical(logits=r.model(x))
        actions = dist.sample()
        rewards = exp.reward(x, actions, y).detach()
        entropy = dist.entropy().mean()
        baseline = 0.9 * baseline + 0.1 * float(rewards.mean())
        loss = -(dist.log_prob(actions) * (rewards - baseline)).mean() - beta * entropy
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(r.model.parameters(), float(tr["grad_clip"]))
        opt.step()
        _, metrics = exp.evaluate()
        r.log(
            {
                "rollouts": int(tr["rollouts"]),
                "reward_mean": round(float(rewards.mean()), 6),
                "reward_max": round(float(rewards.max()), 6),
                "reward_min": round(float(rewards.min()), 6),
                "policy_loss": round(float(loss.detach()), 6),
                "entropy": round(float(entropy.detach()), 6),
                **metrics,
            }
        )
        if _due(step, steps, int(tr["checkpoint_every"])):
            r.checkpoint()


def load_teacher(cfg: dict, search: Sequence[Path], device: str) -> torch.nn.Module:
    """The teacher's architecture comes from its checkpoint's stored
    config, built from the source snapshot in the teacher's run dir
    (so later edits to the model file don't change the teacher)."""
    d = cfg["distill"]
    if not d.get("teacher_checkpoint"):
        raise ValueError("distill mode needs distill.teacher_checkpoint (a .pt from an earlier run)")
    path = Path(d["teacher_checkpoint"]).expanduser()
    if not path.is_absolute():
        path = search[0] / path
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model_cfg = d.get("teacher_model") or (ckpt.get("config", {}).get("model") if isinstance(ckpt, dict) else None)
    if not model_cfg:
        raise ValueError(f"{path} carries no config; set distill.teacher_model to its model section")
    teacher_run = path.resolve().parent.parent
    teacher, _ = build(model_cfg, [teacher_run / "src", teacher_run, *search])
    teacher.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def run_hrl(r: Runner) -> None:
    """The three-stage active-agent pipeline (HierarchicalActiveVisiTraining.md).
    Builds the env/teacher/demo adapters from the hrl config section and
    hands control to hrl.controller; every stage logs through the same
    Runner (metrics.csv rows, checkpoints, guards, chunk budget)."""
    import hrl.controller

    search = search_path(r.run_dir / "config.yaml")
    hcfg = r.cfg["hrl"]
    env, _ = build(hcfg["env"], search)
    teacher = None
    if (hcfg.get("teacher") or {}).get("factory"):
        teacher, _ = build(hcfg["teacher"], search)
    demo = None
    if (hcfg.get("demo") or {}).get("factory"):
        demo, _ = build(hcfg["demo"], search)
    state = (r.resume_ckpt or {}).get("hrl")
    try:
        hrl.controller.run_pipeline(hcfg, r.model, env, demo, teacher, r, state=state)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()


# ---------------------------------------------------------- entry points

class Stopped(Exception):
    """Raised by the SIGTERM handler so a stopped run still gets FAILED."""


def _on_sigterm(signum, _frame):
    raise Stopped(f"stopped by signal {signum} (cli.py stop?)")


def pid_namespace() -> str:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def write_sentinel(run_dir: Path, name: str, text: str) -> None:
    (run_dir / name).write_text(text)


class RunDirInUse(ValueError):
    """An explicit run_dir already holds (part of) a run."""


# Anything the engine (or cli.py launch) writes into a run dir.
RUN_FILES = ("config.yaml", "metrics.csv", "meta.json", "train.log",
             "PID", "DONE", "FAILED", "CHUNKED", "checkpoints", "src")


def claim_run_dir(run_dir: Path) -> None:
    """Take an explicit run dir for a NEW run, or raise RunDirInUse
    without touching anything. The PID file is created exclusively, so
    two trainers racing for one directory cannot both win."""
    if run_dir.exists() and not run_dir.is_dir():
        raise RunDirInUse(f"run dir {run_dir} exists and is not a directory")
    if run_dir.is_dir():
        found = [n for n in RUN_FILES if (run_dir / n).exists()]
        found += sorted(p.name for p in run_dir.glob("events.out.tfevents.*"))
        if found:
            raise RunDirInUse(
                f"run dir {run_dir} already holds a run ({', '.join(found[:5])}); "
                "use a new --run-dir (resuming a run is not supported)"
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(run_dir / "PID", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise RunDirInUse(f"run dir {run_dir} was claimed by another trainer") from None
    os.close(fd)


def provenance(run_dir: Path, config_path: Path, exp: Experiment) -> None:
    src = run_dir / "src"
    src.mkdir(exist_ok=True)
    for s in exp.sources:
        dest = src / snapshot_path(s)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, dest)
    meta = {
        "mode": exp.cfg["mode"],
        "argv": sys.argv,
        "config": str(config_path),
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": exp.device,
        "n_params": exp.n_params,
        "init": exp.init_report,
        "sources": [str(s) for s in exp.sources],
        "resolved_config": exp.cfg,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def execute(config, mode: str | None = None, device: str | None = None,
            run_dir: str | Path | None = None, resume: bool = False) -> int:
    """Run one experiment in the foreground; returns the exit code.
    EVERYTHING after the stale sentinels are cleared is inside the try,
    so a failed (or stopped) run always leaves FAILED behind.

    run_dir (default: the config's directory) redirects every output.
    Plug-ins still resolve against the ORIGINAL config's directory, so
    a read-only config (a container's /opt) can write to /runs/<id>.
    An explicit run_dir must be new (RunDirInUse, raised before any
    write) and receives the resolved config as config.yaml.

    resume=True continues a CHUNKED / FAILED / DEAD run from
    checkpoints/latest.pt (weights, optimizer, RNG, aux state); the
    metrics.csv is appended and duplicate rows skipped. A DONE run is
    refused (launch starts a new run). Returns 2 when the chunk budget
    (train.chunk_steps / LLUNG_CHUNK_STEPS) is spent: the snapshot is in
    checkpoints/ and the CHUNKED marker is written, NO verdict."""
    config_path = Path(config).resolve()
    external = run_dir is not None and Path(run_dir).resolve() != config_path.parent
    run_dir = Path(run_dir).resolve() if external else config_path.parent
    ckpt_file = run_dir / "checkpoints" / "latest.pt"
    ckpt = None
    if resume:
        if (run_dir / "DONE").exists():
            raise ResumeError(f"{run_dir.name} is DONE -- launch starts a new run")
        pid, _ = monitor.read_pid(run_dir)
        if pid is not None and pid != os.getpid() and monitor.pid_alive(pid):
            raise ResumeError(f"{run_dir.name} is RUNNING (pid {pid}) -- stop it first")
        if not ckpt_file.is_file():
            raise ResumeError(f"no checkpoint at {ckpt_file} -- nothing to resume")
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        # an explicit resume retries: clear the stale verdict/marker, keep metrics
        for stale in ("FAILED", "CHUNKED"):
            (run_dir / stale).unlink(missing_ok=True)
    else:
        if external:
            claim_run_dir(run_dir)
        for stale in ("DONE", "FAILED", "CHUNKED"):  # a rerun must not inherit a verdict
            (run_dir / stale).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("DONE", "FAILED"):  # a rerun must not inherit a verdict
        (run_dir / stale).unlink(missing_ok=True)
    (run_dir / "PID").write_text(f"{os.getpid()}\n{pid_namespace()}\n")

    old_handler = None
    if threading.current_thread() is threading.main_thread():
        old_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    r = None
    try:
        cfg = load_config(config_path, mode, device)
        if resume and cfg["mode"] in ("ga", "rl"):
            raise ResumeError(f"resume is only supported in pretrain mode (got '{cfg['mode']}')")
        if external and not resume:  # self-describing for status / ls / reruns
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        seed_everything(int(cfg["seed"]))
        exp = Experiment(cfg, search_path(config_path), pick_device(cfg["device"]))
        if resume and ckpt is not None:
            exp.model.load_state_dict(ckpt["model"])
            load_aux(exp.model, ckpt.get("aux"))
            _restore_rng(ckpt.get("rng"))
            print(f"resume: restored weights + aux from step {ckpt.get('step')}", flush=True)
        provenance(run_dir, config_path, exp)
        append = None
        if resume:
            metrics_file = run_dir / "metrics.csv"
            if metrics_file.is_file():
                with metrics_file.open(newline="") as f:
                    reader = csv.DictReader(f)
                    append = (reader.fieldnames, list(reader))
        r = Runner(cfg["mode"], exp, run_dir, append=append)
        r.resume_ckpt = ckpt
        if ckpt is not None:
            r.guards.restore(ckpt.get("guards"))
        chunk = int(os.environ.get("LLUNG_CHUNK_STEPS")
                    or cfg["train"].get("chunk_steps") or 0)
        start_at = int(ckpt["step"]) if (resume and ckpt is not None) else 0
        r.chunk_limit = start_at + chunk if chunk > 0 else 0
        if r.chunk_limit:
            print(f"chunk budget: stop after step {r.chunk_limit} "
                  f"({chunk} steps this process)", flush=True)
        if cfg["mode"] == "ga":
            run_ga(r)
        elif cfg["mode"] == "rl":
            run_rl(r)
        elif cfg["mode"] == "hrl":
            run_hrl(r)
        elif cfg["train"].get("phases"):
            run_phases(r)
        else:
            teacher = None
            if cfg["mode"] == "distill":
                teacher = load_teacher(cfg, search_path(config_path), exp.device)
            run_pretrain(r, teacher)
        r.checkpoint()
        write_sentinel(
            run_dir, "DONE",
            f"exit=0\nmode={cfg['mode']}\nsteps={r.step}\ndevice={exp.device}\n",
        )
        return 0
    except ResumeError:
        raise  # a user error (bad resume request), not a run failure: no FAILED sentinel
    except ChunkStop as e:
        write_sentinel(run_dir, "CHUNKED",
                       f"step={e.args[0] if e.args else (r.step if r is not None else '?')}\n")
        return 2
    except BaseException:  # incl. Stopped / KeyboardInterrupt
        write_sentinel(run_dir, "FAILED", traceback.format_exc())
        if external and not (run_dir / "config.yaml").exists():
            try:  # an invalid config: keep it verbatim next to its FAILED
                shutil.copy2(config_path, run_dir / "config.yaml")
            except OSError:
                pass
        traceback.print_exc()
        return 1
    finally:
        if r is not None:
            r.close()
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)


def _check_hrl(cfg: dict, config_path: Path, exp: Experiment) -> str:
    """Dry run for mode hrl: build the env/teacher/demo adapters, run one
    demonstration batch through forward_sequence (+ backward), and verify
    the controller's gate config. Writes nothing. Live sims may set
    `skip_in_check` on the adapter to avoid spawning renderers here."""
    import hrl.adapters
    import hrl.batch
    import hrl.objectives
    from hrl.stages import KNOWN_GATES

    search = search_path(config_path)
    hcfg = cfg["hrl"]
    lines, warnings = [], []
    env, _ = build(hcfg["env"], search)
    try:
        caps = hrl.adapters.capabilities_of(exp.model)
        lines.append(f"env:     {hcfg['env']['factory']}  (num_envs {env.num_envs}, "
                     f"max_episode_steps {env.max_episode_steps}, version {getattr(env, 'version', '?')})")
        demo = teacher = None
        if (hcfg.get("teacher") or {}).get("factory"):
            teacher, _ = build(hcfg["teacher"], search)
            lines.append(f"teacher: {hcfg['teacher']['factory']}  (version {getattr(teacher, 'version', '?')})")
        if (hcfg.get("demo") or {}).get("factory"):
            demo, _ = build(hcfg["demo"], search)

        exp.model.train()
        if demo is not None:
            seq = next(iter(demo.sample_sequences(min(int(hcfg['stage_a']['batch_sequences']), 2), step=0)))
            seq = seq.to(exp.device)
            out = exp.model.forward_sequence(
                seq.observations, seq.goals, actions=seq.actions,
                initial_state=seq.initial_state, reset_mask=seq.reset_mask,
                teacher_gaze=seq.teacher_gaze, teacher_mix=1.0, stochastic_gaze=False)
            registry = hrl.objectives.default_registry()
            terms = registry.terms_for(hcfg.get("objectives") or ["actor_bc"], caps, {}, "check")
            loss, parts = hrl.objectives.weighted_total(
                terms, progress=0.0, batch=seq, model_outputs=out, agent=exp.model, stage="a")
            loss.backward()
            exp.model.zero_grad(set_to_none=True)
            rendered = "   ".join(f"{k} {v:.4g}" for k, v in parts.items())
            lines.append(f"demo batch: T={seq.T} B={seq.B}   imitation: {rendered}")
            if seq.teacher_actions is None:
                warnings.append("demo source provides no teacher_actions -- Stage A has nothing to clone")
            # Replay-agreement probe: evaluate_actions must reproduce a fresh
            # act()'s log-prob on the same observations (plan 3.2 invariant 4).
            with torch.no_grad():
                probe = exp.model.act(seq.observations[0], None if seq.goals is None else seq.goals[0],
                                      deterministic_gaze=True)
                re_eval = exp.model.evaluate_actions(
                    seq.observations[:1], None if seq.goals is None else seq.goals[:1],
                    probe["action"].unsqueeze(0),
                    initial_state=seq.initial_state,
                    reset_mask=seq.reset_mask[:1], stochastic_gaze=False)
                agree = torch.allclose(re_eval["action_log_prob"][0], probe["action_log_prob"],
                                       atol=1e-5)
            lines.append(f"replay log-prob agreement: {'ok' if agree else 'MISMATCH'}")
            if not agree:
                warnings.append("evaluate_actions() does not reproduce act() log-probs -- "
                                "PPO ratios will be wrong")
        elif not getattr(env, "skip_in_check", False):
            ts = env.reset()
            state = exp.model.initial_state(env.num_envs, device=exp.device) \
                if caps["recurrent_state"] else hrl.adapters.NULL_STATE
            with torch.no_grad():
                out = exp.model.act(ts.observation.to(exp.device),
                                    None if ts.goal is None else ts.goal.to(exp.device),
                                    state=state, reset_mask=torch.ones(env.num_envs, dtype=torch.bool))
            lines.append(f"live env step: observation {describe(ts.observation)} -> "
                         f"action {tuple(out['action'].shape)} logits {tuple(out['action_logits'].shape)}")
        if teacher is None:
            warnings.append("no teacher: Stages A/B need hrl.demo or hrl.teacher; "
                            "Stage C loses potential shaping and aux BC labels")
        for name in (hcfg.get("stages") or ["a", "b", "c"]):
            gates = (hcfg.get(f"stage_{name}") or {}).get("gates") or {}
            unknown = set(gates) - KNOWN_GATES
            if unknown:
                warnings.append(f"stage_{name}: unknown gate(s) {sorted(unknown)}")
            lines.append(f"stage_{name} gates: {gates or '(none -- auto_advance must be false)'}")
        lines.append("capabilities: " + ", ".join(k for k, v in caps.items() if v))
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    lines += [f"WARNING: {w}" for w in warnings] or ["ok"]
    return "\n".join(lines)


def check(config, mode: str | None = None, device: str | None = None) -> str:
    """Dry run: build task + model, one val forward (+ one backward for
    gradient modes). Writes nothing. Raises on any contract violation;
    returns a short report on success."""
    config_path = Path(config).resolve()
    cfg = load_config(config_path, mode, device)
    seed_everything(int(cfg["seed"]))
    exp = Experiment(cfg, search_path(config_path), pick_device(cfg["device"]))
    if cfg["mode"] == "hrl":
        return _check_hrl(cfg, config_path, exp)
    x, y = exp.val
    t0 = time.perf_counter()
    val_loss, metrics = exp.evaluate()
    ms = (time.perf_counter() - t0) * 1000
    out = None
    if not exp.custom_loss:  # loss-hook models need not have a plain forward
        with torch.no_grad(), autocast(cfg, exp.device):
            out = exp.model.eval()(batch_slice(x, 0, int(cfg["train"]["eval_batch_size"])))
    trainable = sum(p.numel() for p in exp.model.parameters() if p.requires_grad)
    lines = [
        f"config:  {config_path}",
        f"mode:    {cfg['mode']}   device: {exp.device}",
        f"model:   {cfg['model']['factory']}  ({exp.n_params:,} params, {trainable:,} trainable)",
        f"task:    {cfg['task']['factory']}",
        *([exp.init_report] if exp.init_report else []),
        f"val x:   {describe(x)}",
        f"val y:   {describe(y)}",
        f"output:  {describe(out)}" if out is not None else "output:  (the model's training_loss hook computes the loss)",
        f"val_loss {val_loss:.6f}   full val eval {ms:.1f} ms"
        + "".join(f"   {k} {v}" for k, v in metrics.items()),
    ]
    warnings = []
    if not np.isfinite(val_loss):
        warnings.append("val_loss is not finite")
    if cfg["mode"] in ("pretrain", "distill", "rl"):
        exp.model.train()
        # Phase-curriculum configs get one dry forward+backward PER BLOCK
        # (fail fast at every curriculum stage, not just the first).
        if cfg["mode"] == "pretrain" and cfg["train"].get("phases"):
            stages = [(str(p.get("name", "phase")), k)
                      for p in cfg["train"]["phases"] for k, _ in _phase_blocks(p)]
        else:
            stages = [(None, 0)]
        ctx_hook = getattr(exp.model, "set_loop_context", None)
        stage_parts: list[tuple[str | None, int, dict]] = []
        dead = []
        for stage_name, stage_k in stages:
            if stage_name is not None and callable(ctx_hook):
                ctx_hook(phase=stage_name, k=stage_k, block=0, block_steps=1, fast_warm=False)
            xb, yb = exp.batch(min(int(cfg["train"]["batch_size"]), 8), 0)
            exp.model.zero_grad()
            with autocast(cfg, exp.device):
                loss, parts = exp.compute_loss(xb, yb)
            loss.backward()
            stage_parts.append((stage_name, stage_k, parts))
            dead = [n for n, p in exp.model.named_parameters() if p.requires_grad and p.grad is None]
            exp.model.zero_grad()
        for stage_name, stage_k, parts in stage_parts:
            if not parts:
                continue
            rendered = "   ".join(f"{k} {v:.4g}" for k, v in parts.items())
            label = "train step:" if stage_name is None else f"train step [{stage_name} k={stage_k}]:"
            lines.append(f"{label} {rendered}")
        if dead:
            warnings.append(f"{len(dead)} parameter tensors get no gradient: {', '.join(dead[:5])}")
        exp.model.zero_grad()
    if cfg["mode"] == "ga" and exp.n_params > 100_000:
        warnings.append(f"ga over {exp.n_params:,} params will be slow/ineffective")
    if cfg["mode"] in ("rl", "distill") and torch.is_floating_point(y) and not (
        hasattr(exp.task, "reward" if cfg["mode"] == "rl" else "distill_loss")
    ):
        warnings.append(f"{cfg['mode']} default assumes integer class targets; task y is float")
    # monitor: every watched / shown metric must be a column this run logs
    mon, problems = monitor.parse_monitor(cfg.get("monitor"))
    warnings.extend(f"monitor config: {e}" for e in problems)
    fields = metric_fields(cfg["mode"], exp, metrics, train_part_names(exp))
    try:
        for g in _parse_guards(cfg["train"]):
            if g["metric"] not in fields:
                warnings.append(f"train.guards watches '{g['metric']}', which this run does not log")
    except ValueError as e:
        warnings.append(f"train.guards: {e}")
    for w in mon["watch"]:
        if w["metric"] not in fields:
            warnings.append(f"monitor watches '{w['metric']}', which this run does not log "
                            f"(columns: {', '.join(f for f in fields if f not in ('step', 'wall'))})")
    for c in mon["show"]:
        if c not in fields:
            warnings.append(f"monitor.show lists '{c}', which this run does not log")
    lines.append("monitor: " + (", ".join(f"{w['metric']} ({w['goal']})" for w in mon["watch"])
                                or "legacy (val_loss / gen_best)"))
    meta = getattr(exp.task, "meta", None) or {}
    if meta.get("tokenizer"):
        sha = str(meta.get("tokenizer_sha256") or "?")[:12]
        lines.insert(4, f"data:    tokenizer {meta['tokenizer']} (sha256 {sha}), vocab {meta.get('vocab_size', '?')}")
    task_vocab = getattr(exp.task, "vocab_size", None)
    if task_vocab and isinstance(out, torch.Tensor) and out.dim() > 1 and out.shape[-1] < int(task_vocab):
        warnings.append(f"model outputs {out.shape[-1]} logits but the task's vocab is {task_vocab}: ids >= {out.shape[-1]} would crash the loss")
    lines += [f"WARNING: {w}" for w in warnings] or ["ok"]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit("train.py is the engine; use the CLI:  python core/cli.py --help")
