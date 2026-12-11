"""core/cli.py: the typer front end, incl. a real detached launch."""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import pytest
import yaml
from typer.testing import CliRunner

import cli
from conftest import TESTS, write_config

TOY = f"{TESTS / 'toy_models.py'}:MLP"
runner = CliRunner()


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("LLUNG_RUNS_DIR", str(tmp_path))
    return tmp_path


def invoke(*args):
    return runner.invoke(cli.app, list(args))


def wait_for_sentinel(run, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if (run / "DONE").exists() or (run / "FAILED").exists():
            return
        time.sleep(0.2)
    raise AssertionError(f"no sentinel in {run}: {(run / 'train.log').read_text()}")


def test_new_writes_full_config_with_overrides(runs):
    res = invoke("new", "exp01", "--model", TOY, "--mode", "ga",
                 "--set", "model.hidden=16", "-s", "train.lr=3e-4", "-s", "device=cpu")
    assert res.exit_code == 0, res.output
    cfg = yaml.safe_load((runs / "exp01" / "config.yaml").read_text())
    assert cfg["mode"] == "ga" and cfg["model"] == {"factory": TOY, "hidden": 16}
    assert cfg["train"]["lr"] == 3e-4 and cfg["train"]["pop_size"] == 50  # defaults spelled out
    again = invoke("new", "exp01", "--model", TOY)
    assert again.exit_code == 1 and "exists" in again.output


def test_check_and_foreground_run_and_status(runs):
    write_config(runs / "exp02", {})
    res = invoke("check", "exp02")
    assert res.exit_code == 0 and "output:  float32[32, 2]" in res.output, res.output
    res = invoke("run", "exp02", "--mode", "ga")
    assert res.exit_code == 0, res.output
    res = invoke("status", "exp02", "--tail", "2")
    assert "run finished: DONE" in res.output and "gen_best" in res.output
    res = invoke("ls")
    assert "exp02" in res.output and "DONE" in res.output


def test_check_failure_prints_traceback(runs):
    write_config(runs / "bad", {"model": {"seq_len": 3}})
    res = invoke("check", "bad")
    assert res.exit_code == 1 and "check failed" in res.output and "Traceback" in res.output


def test_missing_config_is_a_clear_error(runs):
    res = invoke("launch", "nope")
    assert res.exit_code == 1 and "no config" in res.output


def test_launch_detaches_and_finishes(runs):
    write_config(runs / "exp03", {})
    res = invoke("launch", "exp03")
    assert res.exit_code == 0, res.output
    assert "launched exp03" in res.output
    wait_for_sentinel(runs / "exp03")
    assert (runs / "exp03" / "DONE").exists(), (runs / "exp03" / "FAILED").read_text()


def test_stop_writes_failed(runs):
    write_config(runs / "long", {"train": {"epochs": 100_000, "checkpoint_every": 100_000}})
    assert invoke("launch", "long").exit_code == 0
    deadline = time.time() + 60  # wait until the trainer is in its loop
    while not (runs / "long" / "metrics.csv").exists() and time.time() < deadline:
        time.sleep(0.2)
    assert cli.monitor.run_state(runs / "long") == "RUNNING"
    res = invoke("stop", "long")
    assert res.exit_code == 0, res.output
    failed = (runs / "long" / "FAILED").read_text()
    assert "Stopped" in failed or "killed" in failed
    assert invoke("stop", "long").exit_code == 1  # not running any more


def test_dead_run_is_detected(runs):
    run = runs / "ghost"
    write_config(run, {})
    (run / "metrics.csv").write_text("step,val_loss\n1,0.5\n")
    (run / "PID").write_text(f"999999999\n{cli.monitor._pid_namespace()}\n")
    assert cli.monitor.run_state(run) == "DEAD"
    assert "status: DEAD" in invoke("status", "ghost").output
    (run / "PID").write_text("999999999\npid:[1]\n")  # another sandbox session
    assert cli.monitor.run_state(run) == "RUNNING?"


# ---------------------------------------------- --run-dir + TensorBoard

CLI = str(TESTS.parent / "cli.py")


def test_run_dir_option_and_status_ls(runs, tmp_path_factory):
    src = tmp_path_factory.mktemp("ro")
    cfg = write_config(src, {})
    res = invoke("run", str(cfg), "--run-dir", str(runs / "ext01"), "--mode", "ga", "--device", "cpu")
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in src.iterdir()) == ["config.yaml"]
    assert "run finished: DONE" in invoke("status", "ext01").output
    listing = invoke("ls").output
    assert "ext01" in listing and "ga" in listing
    again = invoke("run", str(cfg), "--run-dir", str(runs / "ext01"))
    assert again.exit_code == 1 and "already holds a run" in again.output
    assert (runs / "ext01" / "DONE").read_text().startswith("exit=0")


def test_board_argv_and_env(monkeypatch):
    argv = cli.board_argv(cli.Path("/runs"), "0.0.0.0", 6006)
    assert argv[1:3] == ["-m", "tensorboard.main"]
    assert argv[argv.index("--logdir") + 1] == "/runs" and argv[argv.index("--host") + 1] == "0.0.0.0"
    monkeypatch.setenv("LLUNG_BOARD_HOST", "0.0.0.0")
    monkeypatch.setenv("LLUNG_BOARD_PORT", "7007")
    assert cli._env_board() == ("0.0.0.0", 7007)


class _Lines:
    """Drain a pipe in the background; find TensorBoard's URL in it."""

    def __init__(self, pipe):
        self.text = ""
        self._t = threading.Thread(target=self._pump, args=(pipe,), daemon=True)
        self._t.start()

    def _pump(self, pipe):
        for line in iter(pipe.readline, ""):
            self.text += line

    def url(self, seconds=60):
        deadline = time.time() + seconds
        while time.time() < deadline:
            m = re.search(r"TensorBoard \S+ at (http://\S+?)/? ", self.text)
            if m:
                return m.group(1).rstrip("/")
            time.sleep(0.2)
        raise AssertionError(f"no TensorBoard URL in:\n{self.text}")


def _tb_runs(url, want, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            runs = json.loads(urllib.request.urlopen(f"{url}/data/runs", timeout=5).read())
            if want in runs:
                return runs
        except OSError:
            pass
        time.sleep(0.5)
    raise AssertionError(f"TensorBoard at {url} never listed {want}")


def test_board_serves_finished_runs(runs):
    write_config(runs / "tb01", {})
    assert invoke("run", "tb01", "--mode", "ga").exit_code == 0
    p = subprocess.Popen([sys.executable, CLI, "board", str(runs), "--port", "0"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        lines = _Lines(p.stdout)
        _tb_runs(lines.url(), "tb01")
    finally:
        p.terminate()
        p.wait(10)


def test_run_board_is_live_and_sigterm_writes_failed(runs, tmp_path_factory):
    """The container path: read-only config, --run-dir, --board; TensorBoard
    shows the run while it trains; SIGTERM (docker stop) -> FAILED in the
    run dir and TensorBoard goes down with the run."""
    src = tmp_path_factory.mktemp("ro")
    cfg = write_config(src, {"train": {"epochs": 100_000, "checkpoint_every": 100_000}})
    out = runs / "live01"
    env = {**os.environ, "LLUNG_BOARD_PORT": "0"}
    p = subprocess.Popen([sys.executable, CLI, "run", str(cfg), "--run-dir", str(out), "--board"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        lines = _Lines(p.stdout)
        url = lines.url()
        _tb_runs(url, "live01")
        assert cli.monitor.run_state(out) == "RUNNING"
        p.send_signal(signal.SIGTERM)
        assert p.wait(60) == 1
    finally:
        if p.poll() is None:
            p.kill()
    assert "Stopped" in (out / "FAILED").read_text()
    assert not (out / "DONE").exists()
    assert sorted(x.name for x in src.iterdir()) == ["config.yaml"]
    with pytest.raises(OSError):  # TensorBoard stopped with the run
        urllib.request.urlopen(f"{url}/data/runs", timeout=5)
