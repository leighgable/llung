"""P2 engine features: resume + chunk stop + aux state.

Chunk cycle: train.chunk_steps (or LLUNG_CHUNK_STEPS) budgets a process;
at the limit the engine snapshots (weights + optimizer + RNG + aux) and
exits 2 with the CHUNKED marker -- NO verdict. `execute(resume=True)`
continues mid-curriculum exactly: appends metrics (duplicate rows
skipped), restores optimizer/RNG/aux, and fast-forwards blocks.

The strongest tests: a chunked-then-resumed run must be BIT-FOR-BIT
identical to an uninterrupted run (minus `wall`), and the model's
python-side state (ContextProbe.aux_n) must continue, not restart.

Everything runs in-process on CPU with TINY configs (see conftest.py).
"""

import csv
import os
import sys

import pytest

TESTS = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode, write_config  # noqa: E402

import monitor  # noqa: E402
import train  # noqa: E402

PROBE = f"{TESTS}/toy_models.py:ContextProbe"
CURRICULUM = [
    {"name": "ntp", "steps": 2, "lr": 0.01},
    {"name": "jepa", "lr": 0.001, "blocks": [[4, 2], [8, 3]]},
]


def _overrides(**train_kw):
    return {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "train": {"phases": CURRICULUM, **train_kw},
    }


def _rows(run_dir):
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _strip(rows):
    # ctx_n counts every training_loss call incl. per-process Runner-init
    # replays; it is a probe diagnostic, not run state. Everything else
    # (losses, lr, grad norms) must match bit-for-bit.
    return [{k: v for k, v in r.items() if k != "wall" and not k.endswith("_ctx_n")}
            for r in rows]


def test_chunk_cycle_then_resume(tmp_path):
    run_dir = tmp_path / "r"
    config = write_config(run_dir, _overrides(chunk_steps=2))
    assert train.execute(config) == 2  # chunk budget spent
    assert (run_dir / "CHUNKED").exists()
    assert not (run_dir / "DONE").exists() and not (run_dir / "FAILED").exists()
    assert monitor.run_state(run_dir) == "CHUNKED"
    assert (run_dir / "checkpoints" / "latest.pt").is_file()

    for _ in range(4):  # chunks of 2 from step 2: 3-4, 5-6, 7 -> DONE
        if train.execute(config, resume=True) == 0:
            break
    assert (run_dir / "DONE").exists()
    assert not (run_dir / "CHUNKED").exists()
    rows = _rows(run_dir)
    keys = [(r["phase"], r["K"], r["step"]) for r in rows]
    assert len(keys) == len(set(keys)), "no duplicate rows across chunks"
    assert [r["step"] for r in rows] == [str(i + 1) for i in range(7)]


def test_chunked_run_matches_uninterrupted_bit_for_bit(tmp_path):
    run_dir = tmp_path / "whole"
    config = write_config(run_dir, _overrides())
    assert train.execute(config) == 0
    reference = _strip(_rows(run_dir))

    chunked = tmp_path / "chunked"
    config = write_config(chunked, _overrides(chunk_steps=2))
    assert train.execute(config) == 2  # chunk 1 (fresh)
    for _ in range(3):  # 7 steps total: chunks of 2, 2, 1
        code = train.execute(config, resume=True)
        assert code in (0, 2)
        if code == 0:
            break
    assert (chunked / "DONE").exists()
    assert _strip(_rows(chunked)) == reference, \
        "chunked execution + resume must reproduce the uninterrupted run exactly"


def test_aux_state_survives_resume(tmp_path):
    run_dir = tmp_path / "aux"
    config = write_config(run_dir, _overrides(chunk_steps=3))
    assert train.execute(config) == 2
    for _ in range(3):  # chunks of 3 from step 3: 4-6, then 7 -> DONE
        if train.execute(config, resume=True) == 0:
            break
    assert (run_dir / "DONE").exists()
    ns = [float(r["train_ctx_n"]) for r in _rows(run_dir)]
    # Runner init replays one eval + one dry parts call per process, so the
    # resumed rows are 11,13,15,19 -- what matters: the counter CONTINUES
    # (7 -> 11 across the boundary), it does not restart near 4.
    assert ns == [3.0, 5.0, 7.0, 11.0, 13.0, 15.0, 19.0], ns


def test_env_chunk_steps_wins_over_config(tmp_path):
    run_dir = tmp_path / "env"
    config = write_config(run_dir, _overrides())  # no chunk_steps in config
    old = os.environ.get("LLUNG_CHUNK_STEPS")
    os.environ["LLUNG_CHUNK_STEPS"] = "2"
    try:
        assert train.execute(config) == 2
    finally:
        if old is None:
            del os.environ["LLUNG_CHUNK_STEPS"]
        else:
            os.environ["LLUNG_CHUNK_STEPS"] = old
    assert (run_dir / "CHUNKED").exists()


def test_external_checkpoint_dir_resumes_from_local_mirror(tmp_path):
    """train.checkpoint_dir redirects step_*.pt/latest.pt (e.g. an
    external drive); the local latest.pt mirror lets resume continue
    with the drive absent; keep_checkpoints prunes the external dir."""
    torch = pytest.importorskip("torch")
    ext = tmp_path / "drive" / "ckpt"
    run_dir = tmp_path / "run"
    config = write_config(run_dir, {"train": {"checkpoint_dir": str(ext),
                                              "keep_checkpoints": 1,
                                              "chunk_steps": 1}})
    assert train.execute(config) == 2  # chunk stop at step 1 of 2
    assert (ext / "latest.pt").is_file()
    assert (run_dir / "checkpoints" / "latest.pt").is_file()
    assert len(list(ext.glob("step_*.pt"))) == 1, "keep_checkpoints prunes the external dir"
    assert not list(ext.glob("*.tmp")) and not list((run_dir / "checkpoints").glob("*.tmp")), \
        "write-then-rename must not leave .tmp files"
    mirror = torch.load(run_dir / "checkpoints" / "latest.pt",
                        map_location="cpu", weights_only=False)
    assert mirror["step"] == 1

    # Drive absent: resume continues from the local mirror alone.
    ext.rename(tmp_path / "drive_gone")
    assert train.execute(config, resume=True) == 0
    assert (run_dir / "DONE").exists()


def test_resume_refuses_done(tmp_path):
    run_dir = tmp_path / "done"
    config = write_config(run_dir, _overrides())
    assert train.execute(config) == 0
    with pytest.raises(train.ResumeError, match="is DONE"):
        train.execute(config, resume=True)


def test_resume_requires_checkpoint(tmp_path):
    run_dir = tmp_path / "empty"
    config = write_config(run_dir, _overrides())
    with pytest.raises(train.ResumeError, match="nothing to resume"):
        train.execute(config, resume=True)


def test_resume_refused_for_ga(tmp_path):
    run_dir = tmp_path / "g"
    config = write_config(run_dir, {"model": {"factory": PROBE, "seq_len": 6, "hidden": 8}})
    (run_dir / "checkpoints").mkdir(parents=True)
    torch = pytest.importorskip("torch")
    torch.save({"step": 0, "model": {}}, run_dir / "checkpoints" / "latest.pt")
    with pytest.raises(train.ResumeError, match="only supported in pretrain mode"):
        train.execute(config, mode="ga", resume=True)


def test_resume_rejects_changed_columns(tmp_path):
    run_dir = tmp_path / "cols"
    config = write_config(run_dir, _overrides(chunk_steps=2))
    assert train.execute(config) == 2
    # phases -> epoch-mode header: the file's columns no longer match
    plain = write_config(run_dir, {"model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
                                   "train": {"epochs": 2, "batches_per_epoch": 1}})
    with pytest.raises(train.ResumeError, match="metrics columns changed"):
        train.execute(plain, resume=True)


def test_resume_past_the_end_refused(tmp_path):
    run_dir = tmp_path / "short"
    config = write_config(run_dir, _overrides(chunk_steps=6))
    assert train.execute(config) == 2  # stops at step 6 of 7
    done = write_config(run_dir, _overrides())  # finish the last step
    assert train.execute(done, resume=True) == 0
    with pytest.raises(train.ResumeError, match="is DONE"):
        train.execute(done, resume=True)


def test_engine_checkpoint_warm_starts_via_init(tmp_path):
    """init.checkpoint pointing at an ENGINE checkpoint (latest.pt with
    rng/aux/guards/optimizer inside) must load under weights_only=True --
    the v36-p2 warm-start path (P8 caught numpy scalars in the RNG state
    breaking it)."""
    first = tmp_path / "first"
    config = write_config(first, _overrides())
    assert train.execute(config) == 0
    second = tmp_path / "second"
    config2 = write_config(second, {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "train": {"lr_schedule": "cosine"},  # np.cos lr -> np.float64 in the ckpt
        "init": {"checkpoint": str(first / "checkpoints" / "latest.pt")},
    })
    report = train.check(config2)
    assert "init:" in report, report
    assert train.execute(config2) == 0
