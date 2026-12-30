#!/usr/bin/env python3
"""core/cli.py -- the experiment harness CLI (typer).

One entry point for humans and agents:

    python core/cli.py new exp07 --model models/mynet.py:Net --set model.hidden=64
    python core/cli.py check exp07          # build + one forward/backward, no writes
    python core/cli.py launch exp07         # detached; returns immediately
    python core/cli.py status exp07         # last metrics rows + alerts
    python core/cli.py ls                   # every run and its state
    python core/cli.py stop exp07           # SIGTERM -> FAILED "stopped"
    python core/cli.py board                # TensorBoard over every run

    # read-only config in, new run dir out (containers), live TensorBoard:
    python core/cli.py run /opt/llung/config.yaml --run-dir /runs/x --board

A RUN is a run id (resolved under the runs directory -- the same one
the app uses, see runs_dir()), a run directory, or a config.yaml path. The run
directory is the config's parent, except for `run --run-dir`. The engine
(and the plug-in contract for models and tasks) is core/train.py.

TensorBoard binds 127.0.0.1:6006 by default (LLUNG_BOARD_HOST /
LLUNG_BOARD_PORT override it; containers set 0.0.0.0). It has no
authentication: reach a remote one through an SSH tunnel,
`ssh -N -L 6006:127.0.0.1:6006 gpu-host`, never an open port.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
import yaml

CORE = Path(__file__).resolve().parent
sys.path.insert(0, str(CORE))

import monitor  # noqa: E402  (torch-free; `train` is imported lazily)

app = typer.Typer(
    help="Experiment harness: scaffold, check, launch and monitor training runs.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class Mode(str, Enum):
    pretrain = "pretrain"
    distill = "distill"
    ga = "ga"
    rl = "rl"
    vpo = "vpo"
    hrl = "hrl"  # three-stage active-agent pipeline (core/hrl, HierarchicalActiveVisiTraining.md)


RunArg = Annotated[str, typer.Argument(help="Run id, run directory, or config.yaml path.")]
ModeOpt = Annotated[Mode | None, typer.Option(help="Override the config's mode.")]
DeviceOpt = Annotated[str | None, typer.Option(help="Override the config's device (auto | cpu | cuda[:N]).")]
BoardHostOpt = Annotated[str, typer.Option(
    "--host", envvar="LLUNG_BOARD_HOST",
    help="TensorBoard bind address (127.0.0.1: this machine only; containers: 0.0.0.0).")]
BoardPortOpt = Annotated[int, typer.Option(
    "--port", envvar="LLUNG_BOARD_PORT", help="TensorBoard port (0: pick a free one).")]

BOARD_HOST, BOARD_PORT, BOARD_RELOAD = "127.0.0.1", 6006, 15


def runs_dir() -> Path:
    """Same resolution as the app (crates/agent/src/places.rs), so host
    and agent see the same runs: $LLUNG_RUNS_DIR (always set inside the
    sandboxes) > places.json "runs" (saved by `/runs` in the tui) >
    $LLUNG_DATA_DIR/runs > $XDG_DATA_HOME/llung/runs > ~/.local/share/llung/runs."""
    env = os.environ.get("LLUNG_RUNS_DIR")
    if env:
        return Path(env).expanduser()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        saved = json.loads((config / "llung" / "places.json").read_text()).get("runs")
        if saved:
            return Path(saved).expanduser()
    except (OSError, ValueError):
        pass
    data = os.environ.get("LLUNG_DATA_DIR")
    if data:
        return Path(data).expanduser() / "runs"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "llung" / "runs"


def run_path(run: str) -> Path:
    """Run id | run dir | config path -> run dir."""
    p = Path(run).expanduser()
    if p.suffix in (".yaml", ".yml"):
        return p.resolve().parent
    if p.is_absolute() or os.sep in run or p.exists():
        return p.resolve()
    return runs_dir() / run


def config_path(run: str) -> Path:
    p = Path(run).expanduser()
    cfg = p.resolve() if p.suffix in (".yaml", ".yml") else run_path(run) / "config.yaml"
    if not cfg.is_file():
        fail(f"no config at {cfg} (create one with: cli.py new {run} --model file.py:Factory)")
    return cfg


def fail(msg: str, code: int = 1):
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code)


def _absolutize(spec: str) -> str:
    """Store a factory file given relative to the cwd as an absolute
    path, so it still resolves from the run dir."""
    where, sep, attr = spec.rpartition(":")
    if sep and where.endswith(".py") and not Path(where).is_absolute() and Path(where).is_file():
        return f"{Path(where).resolve()}:{attr}"
    return spec


def _set(cfg: dict, assignment: str) -> None:
    key, eq, raw = assignment.partition("=")
    if not eq or not key:
        fail(f"--set expects key=value (e.g. train.lr=3e-4), got '{assignment}'")
    *parents, leaf = key.split(".")
    node = cfg
    for part in parents:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            fail(f"--set {key}: '{part}' is not a section")
    value = yaml.safe_load(raw)
    if isinstance(value, str):  # YAML 1.1 reads "3e-4" as a string
        try:
            value = float(value)
        except ValueError:
            pass
    node[leaf] = value


@app.command()
def new(
    run: RunArg,
    model: Annotated[str, typer.Option(help="Model factory: 'file.py:Name' or 'pkg.module:Name'.")],
    task: Annotated[str, typer.Option(help="Task factory: built-in (parity, lastbit, tokens) or 'file.py:Name'.")] = "parity",
    mode: Annotated[Mode, typer.Option(help="Training mode.")] = Mode.pretrain,
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", "-s", help="Override a config value: section.key=value (YAML-parsed). Repeatable."),
    ] = None,
    force: Annotated[bool, typer.Option(help="Overwrite an existing config.")] = False,
):
    """Write RUN/config.yaml with every default spelled out (edit it after)."""
    import train

    run_dir = run_path(run)
    cfg_file = run_dir / "config.yaml"
    if monitor.run_state(run_dir) in ("RUNNING", "RUNNING?") and cfg_file.exists():
        fail(f"{run_dir.name} is running -- never edit a running run; pick a new run id")
    if cfg_file.exists() and not force:
        fail(f"{cfg_file} exists (use --force, or a new run id)")
    cfg = train.merge_config({"mode": mode.value, "model": {"factory": _absolutize(model)},
                              "task": {"factory": _absolutize(task)}})
    for assignment in set_ or []:
        _set(cfg, assignment)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    # Plan C7: record where this run was asked for, so `launch` can ask
    # the host to watch it. Both vars are exported into sandboxed repl
    # sessions by the orchestrator; absent outside them (-> null).
    meta = {
        "run": run_dir.name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "topic": os.environ.get("LLUNG_TOPIC"),
        "agent": os.environ.get("LLUNG_AGENT"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    typer.echo(f"wrote {cfg_file}\nnext: cli.py check {run}   then: cli.py launch {run}")


@app.command()
def check(run: RunArg, mode: ModeOpt = None, device: DeviceOpt = None):
    """Build task + model and run one forward (and backward) pass. Writes nothing."""
    import traceback

    import train

    try:
        typer.echo(train.check(config_path(run), mode and mode.value, device))
    except typer.Exit:
        raise
    except Exception:
        typer.echo(traceback.format_exc().rstrip(), err=True)
        fail("check failed -- the model/task contract is in core/train.py's docstring")


def board_argv(logdir: Path, host: str, port: int, reload: int = BOARD_RELOAD) -> list[str]:
    """TensorBoard over `logdir` with this interpreter (whose env ships it)."""
    return [sys.executable, "-m", "tensorboard.main", "--logdir", str(logdir),
            "--host", host, "--port", str(port), "--reload_interval", str(reload)]


def _env_board() -> tuple[str, int]:
    host = os.environ.get("LLUNG_BOARD_HOST") or BOARD_HOST
    try:
        port = int(os.environ.get("LLUNG_BOARD_PORT") or BOARD_PORT)
    except ValueError:
        fail(f"LLUNG_BOARD_PORT must be a port number, got '{os.environ['LLUNG_BOARD_PORT']}'")
    return host, port


@app.command()
def run(
    run: RunArg,
    mode: ModeOpt = None,
    device: DeviceOpt = None,
    run_dir: Annotated[Path | None, typer.Option(
        "--run-dir",
        help="Write the run here, not next to the config. Must be new (or hold no run files); "
             "receives the resolved config. Plug-ins still resolve from the config's directory.")] = None,
    board: Annotated[bool, typer.Option(
        "--board", envvar="LLUNG_BOARD",
        help="Serve TensorBoard over the run's parent directory while training "
             "(LLUNG_BOARD_HOST / LLUNG_BOARD_PORT; stops with the run).")] = False,
    resume: Annotated[bool, typer.Option(
        "--resume",
        help="Continue a CHUNKED / FAILED / DEAD run from checkpoints/latest.pt "
             "(appends metrics, restores optimizer + RNG + aux state).")] = False,
):
    """Run in the foreground (blocks until the run ends)."""
    import train

    cfg = config_path(run)
    tb = None
    if board:
        logdir = (run_dir.expanduser().resolve() if run_dir else cfg.parent).parent
        host, port = _env_board()
        logdir.mkdir(parents=True, exist_ok=True)
        tb = subprocess.Popen(board_argv(logdir, host, port), stdin=subprocess.DEVNULL)
        typer.echo(f"tensorboard: {logdir} on {host}:{port} (pid {tb.pid})", err=True)
    try:
        code = train.execute(cfg, mode and mode.value, device, run_dir=run_dir, resume=resume)
    except (train.RunDirInUse, train.ResumeError) as e:
        fail(str(e))
    finally:
        if tb is not None:
            tb.terminate()
            try:
                tb.wait(10)
            except subprocess.TimeoutExpired:
                tb.kill()
                tb.wait()
    raise typer.Exit(code)


@app.command()
def board(
    directory: Annotated[Path | None, typer.Argument(
        help="Runs directory or a single run (default: the app's runs directory).")] = None,
    host: BoardHostOpt = BOARD_HOST,
    port: BoardPortOpt = BOARD_PORT,
    reload: Annotated[int, typer.Option(help="Seconds between event-file rescans.")] = BOARD_RELOAD,
):
    """Serve TensorBoard over the runs' event files (foreground; becomes TensorBoard)."""
    root = (directory or runs_dir()).expanduser().resolve()
    if not root.is_dir():
        fail(f"no runs directory at {root}")
    typer.echo(f"tensorboard: {root} on {host}:{port}", err=True)
    sys.stdout.flush()
    sys.stderr.flush()
    argv = board_argv(root, host, port, reload)
    os.execv(argv[0], argv)  # same pid: signals (docker stop) reach TensorBoard


@app.command()
def launch(run: RunArg, mode: ModeOpt = None, device: DeviceOpt = None):
    """Start a run DETACHED (own process group, output -> train.log) and return at once.

    A CHUNKED run (train.chunk_steps budget spent) is RESUMED from its
    checkpoint instead of restarted; everything else starts fresh."""
    cfg = config_path(run)
    run_dir = cfg.parent
    state = monitor.run_state(run_dir)
    if state in ("RUNNING", "RUNNING?"):
        fail(f"{run_dir.name} is already {state}; stop it first or use a new run id")
    _spawn(run_dir, cfg, mode, device, resume=state == "CHUNKED")


@app.command()
def resume(run: RunArg, mode: ModeOpt = None, device: DeviceOpt = None):
    """Resume a CHUNKED / FAILED / DEAD run from checkpoints/latest.pt (detached)."""
    cfg = config_path(run)
    run_dir = cfg.parent
    state = monitor.run_state(run_dir)
    if state in ("RUNNING", "RUNNING?"):
        fail(f"{run_dir.name} is already {state}; stop it first")
    if state == "DONE":
        fail(f"{run_dir.name} is DONE -- nothing to resume (launch starts a new run)")
    if not (run_dir / "checkpoints" / "latest.pt").is_file():
        fail(f"no checkpoint at {run_dir}/checkpoints/latest.pt -- nothing to resume")
    _spawn(run_dir, cfg, mode, device, resume=True)


def _spawn(run_dir: Path, cfg: Path, mode: Mode | None, device: str | None,
           resume: bool = False) -> None:
    """Shared detached spawn behind `launch` and `resume`."""
    argv = [sys.executable, str(Path(__file__).resolve()), "run", str(cfg), "--resume"] if resume \
        else [sys.executable, str(Path(__file__).resolve()), "run", str(cfg)]
    if mode:
        argv += ["--mode", mode.value]
    if device:
        argv += ["--device", device]
    if not resume:  # a fresh start must not inherit any verdict (or marker)
        for stale in ("DONE", "FAILED", "CHUNKED"):  # don't let `status` race the child
            (run_dir / stale).unlink(missing_ok=True)
    with (run_dir / "train.log").open("w") as log:
        p = subprocess.Popen(argv, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    (run_dir / "PID").write_text(f"{p.pid}\n{monitor._pid_namespace()}\n")
    _request_run_watch(run_dir)
    typer.echo(f"{'resumed' if resume else 'launched'} {run_dir.name} (pid {p.pid}) -> {run_dir}\n"
               f"poll with: cli.py status {run_dir}")


def _request_run_watch(run_dir: Path) -> None:
    """Plan C7: ask the host to auto-register a notify-watch on this
    run's DONE/FAILED sentinels, so the agent doesn't have to remember
    to call `watch`. The runs dir is the one place a sandbox can durably
    write that the host polls (`.llung-watch-requests.jsonl`, consumed
    every ~15 s by the orchestrator). Topic/agent come from meta.json
    (written by `new` inside the same sandbox session), falling back to
    the environment. Best effort: a failure here must not fail the launch."""
    try:
        meta = {}
        try:
            meta = json.loads((run_dir / "meta.json").read_text())
        except (OSError, ValueError):
            pass
        req = {
            "run": run_dir.name,
            "dir": str(run_dir),
            "topic": meta.get("topic") or os.environ.get("LLUNG_TOPIC") or "",
            "agent": meta.get("agent") or os.environ.get("LLUNG_AGENT") or "",
            "wake": os.environ.get("LLUNG_WAKE_ON_RUN_END") == "1",
        }
        req_file = runs_dir() / ".llung-watch-requests.jsonl"
        req_file.parent.mkdir(parents=True, exist_ok=True)
        with req_file.open("a") as f:
            f.write(json.dumps(req) + "\n")
    except OSError as e:
        typer.echo(f"note: could not request a host watch ({e})", err=True)


@app.command()
def status(
    run: RunArg,
    tail: Annotated[int, typer.Option(help="Metrics rows to show.")] = 20,
):
    """Run state, alerts, and the last metrics rows."""
    run_dir = run_path(run)
    if not run_dir.is_dir():
        fail(f"no run at {run_dir}")
    typer.echo(monitor.summarize(run_dir, tail))
    if monitor.run_state(run_dir) == "CHUNKED":
        done = len(monitor._rows(run_dir))
        typer.echo(f"chunked: {done} steps logged; continue with: cli.py resume {run_dir}")


@app.command("ls")
def list_runs(
    directory: Annotated[Path | None, typer.Argument(help="Runs directory (default: the app's runs directory).")] = None,
):
    """List runs with their state, mode, progress and last write."""
    root = directory or runs_dir()
    runs = sorted(
        (d for d in root.glob("*") if (d / "config.yaml").exists() or (d / "metrics.csv").exists()),
        key=lambda d: (d / "config.yaml").stat().st_mtime if (d / "config.yaml").exists() else 0,
    ) if root.is_dir() else []
    if not runs:
        typer.echo(f"no runs in {root}")
        return
    table = [("run", "state", "mode", "model", "rows", "last write")]
    for d in runs:
        try:
            cfg = yaml.safe_load((d / "config.yaml").read_text()) or {}
        except (OSError, yaml.YAMLError):
            cfg = {}
        model = str((cfg.get("model") or {}).get("factory") or "-").rsplit("/", 1)[-1]
        rows = len(monitor._rows(d))
        table.append((d.name, monitor.run_state(d), str(cfg.get("mode", "-")), model,
                      str(rows), monitor.ago(monitor.last_write(d))))
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    typer.echo(f"runs: {root}")
    for row in table:
        typer.echo("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())


@app.command()
def stop(
    run: RunArg,
    timeout: Annotated[float, typer.Option(help="Seconds to wait before SIGKILL.")] = 10.0,
):
    """SIGTERM a running run (it writes FAILED 'stopped'); SIGKILL after --timeout."""
    run_dir = run_path(run)
    state = monitor.run_state(run_dir)
    pid, _ = monitor.read_pid(run_dir)
    if state == "RUNNING?":
        fail(f"{run_dir.name}'s pid lives in another sandbox session -- stop it from that session")
    if state != "RUNNING" or pid is None:
        fail(f"{run_dir.name} is not running (state {state})")

    def send(sig):
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, sig)
            else:
                os.kill(pid, sig)
        except ProcessLookupError:
            pass

    send(signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline and monitor.pid_alive(pid):
        time.sleep(0.1)
    if monitor.pid_alive(pid):
        send(signal.SIGKILL)
        time.sleep(0.2)
    if not (run_dir / "DONE").exists() and not (run_dir / "FAILED").exists():
        (run_dir / "FAILED").write_text(f"killed by cli.py stop (SIGKILL after {timeout:g}s)\n")
    typer.echo(f"stopped {run_dir.name}: {monitor.run_state(run_dir)}")


if __name__ == "__main__":
    app()
