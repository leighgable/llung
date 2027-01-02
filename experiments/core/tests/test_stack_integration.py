"""P2: engine + persistence integration of the OptimizerStack and CBP.

Covers: fixed metrics columns (lr_<route>, cbp_*), versioned resume with
route-fingerprint rejection, chunked execution parity with CBP active,
init.restore_aux warm starts, check()-time validation, provenance hashes,
and the FAILED/guard exception path with a live stack.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))

from conftest import run_mode, write_config  # noqa: E402

import train  # noqa: E402
from toy_models import CBPProbe  # noqa: E402

CBP_MODEL = f"{TESTS}/toy_models.py:CBPProbe"
PROBE = f"{TESTS}/toy_models.py:ContextProbe"

CBP = {"enabled": True, "include": ["*"], "replacement_rate": 0.5,
       "maturity_threshold": 1, "utility_decay": 0.99}
MIXED = [
    {"match": "net.1.weight", "optimizer": "holon", "lr_mult": 0.5},
    {"match": "*"},
]


def _rows(run_dir):
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "wall"} for r in rows]


# ------------------------------------------------------------- columns
def test_default_run_has_no_stack_columns(tmp_path):
    rows = run_mode("pretrain", tmp_path / "plain", {})
    assert rows
    for col in rows[0]:
        assert not col.startswith("cbp_"), col
        assert not col.startswith("lr_") or col == "lr", col


def test_cbp_enabled_adds_fixed_columns_and_recycles(tmp_path):
    rows = run_mode("pretrain", tmp_path / "cbp", {
        "model": {"factory": CBP_MODEL},
        "train": {"cbp": CBP, "optimizer": "adamw"},
    })
    assert rows, "run must log rows"
    for col in ("lr_adamw", "cbp_recycled", "cbp_recycled_total", "cbp_units"):
        assert col in rows[0], col
    assert col in rows[0]
    totals = [float(r["cbp_recycled_total"]) for r in rows]
    assert totals[-1] > 0, "d_ff=8 x rate 0.5 x maturity 1 must recycle"
    assert totals == sorted(totals), "cumulative counter"
    per_step = [float(r["cbp_recycled"]) for r in rows]
    assert all(p == per_step[0] for p in per_step)
    assert all(float(r["cbp_units"]) == 1.0 for r in rows)


def test_mixed_plus_cbp_columns_and_values(tmp_path):
    rows = run_mode("pretrain", tmp_path / "mixed_cbp", {
        "model": {"factory": CBP_MODEL},
        "train": {"lr": 0.01, "optimizer": "adamw", "param_groups": MIXED, "cbp": CBP},
    })
    assert rows
    for col in ("lr_holon", "lr_adamw", "cbp_recycled_total"):
        assert col in rows[0], col
    for row in rows:
        assert float(row["lr_holon"]) == pytest.approx(0.005, rel=1e-6), row
        assert float(row["lr_adamw"]) == pytest.approx(0.01, rel=1e-6), row


# ------------------------------------------------------------- resume
def test_chunk_resume_parity_with_cbp_and_mixed_routing(tmp_path):
    overrides = {
        "model": {"factory": CBP_MODEL},
        "train": {
            "lr": 0.01, "optimizer": "adamw",
            "param_groups": MIXED, "cbp": CBP,
            "phases": [{"name": "ntp", "steps": 4, "lr": 0.01},
                       {"name": "nextlat", "lr": 0.004, "blocks": [[4, 2]]}],
        },
    }
    whole = tmp_path / "whole"
    assert train.execute(write_config(whole, overrides)) == 0
    reference = _strip(_rows(whole))

    chunked = tmp_path / "chunked"
    config = write_config(chunked, {**overrides, "train": {**overrides["train"], "chunk_steps": 2}})
    assert train.execute(config) == 2
    for _ in range(3):
        if train.execute(config, resume=True) == 0:
            break
    assert (chunked / "DONE").exists()
    got = _strip(_rows(chunked))
    assert got == reference, \
        "chunked + resumed mixed/CBP run must reproduce the uninterrupted run exactly"


def test_resume_rejects_route_changes(tmp_path):
    overrides = {
        "model": {"factory": CBP_MODEL},
        "train": {"param_groups": MIXED, "cbp": CBP, "chunk_steps": 2,
                  "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}]},
    }
    run_dir = tmp_path / "r"
    config = write_config(run_dir, overrides)
    assert train.execute(config) == 2
    changed = write_config(run_dir, {
        "model": {"factory": CBP_MODEL},
        "train": {"param_groups": [{"match": "*"}], "cbp": CBP,
                  "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}]},
    })
    with pytest.raises(train.ResumeError, match="changed between chunks"):
        train.execute(changed, resume=True)
    assert not (run_dir / "FAILED").exists(), "ResumeError is a user error, not a run failure"


def test_resume_rejects_cbp_config_changes(tmp_path):
    overrides = {
        "model": {"factory": CBP_MODEL},
        "train": {"cbp": CBP, "chunk_steps": 2,
                  "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}]},
    }
    run_dir = tmp_path / "r"
    config = write_config(run_dir, overrides)
    assert train.execute(config) == 2
    changed = write_config(run_dir, {
        "model": {"factory": CBP_MODEL},
        "train": {"cbp": {**CBP, "replacement_rate": 0.25},
                  "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}]},
    })
    with pytest.raises(train.ResumeError, match="optimizer state incompatible"):
        train.execute(changed, resume=True)


# ------------------------------------------------------- init.restore_aux
def _probe_rows(run_dir):
    return [float(r["train_ctx_n"]) for r in _rows(run_dir)]


def test_init_restore_aux_continues_model_state(tmp_path):
    first = tmp_path / "first"
    assert train.execute(write_config(first, {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "train": {"phases": [{"name": "ntp", "steps": 3, "lr": 0.01}]},
    })) == 0
    assert _probe_rows(first) == [3.0, 5.0, 7.0]

    restored = tmp_path / "restored"
    assert train.execute(write_config(restored, {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "init": {"checkpoint": str(first / "checkpoints" / "latest.pt"),
                 "restore_aux": True},
        "train": {"phases": [{"name": "ntp", "steps": 3, "lr": 0.01}]},
    })) == 0
    assert _probe_rows(restored) == [11.0, 13.0, 15.0], \
        "aux_n must continue from 7 (+2 per-process init calls, +2 first step)"

    plain = tmp_path / "plain"
    assert train.execute(write_config(plain, {
        "model": {"factory": PROBE, "seq_len": 6, "hidden": 8},
        "init": {"checkpoint": str(first / "checkpoints" / "latest.pt")},
        "train": {"phases": [{"name": "ntp", "steps": 3, "lr": 0.01}]},
    })) == 0
    assert _probe_rows(plain) == [3.0, 5.0, 7.0], "default warm start is weights-only"


# ---------------------------------------------------------------- check()
def test_check_catches_cbp_without_model_hook(tmp_path):
    run_dir = tmp_path / "cfg"
    config = write_config(run_dir, {"train": {"cbp": CBP}})  # MLP advertises nothing
    with pytest.raises(ValueError, match="continual_backprop_units"):
        train.check(config)


def test_check_catches_bad_mixed_routing(tmp_path):
    run_dir = tmp_path / "cfg"
    config = write_config(run_dir, {"train": {"param_groups": [
        {"match": "*.bias", "optimizer": "holon"},  # 1-D into holon
        {"match": "*"},
    ]}})
    with pytest.raises(ValueError, match="min dim >= 4"):
        train.check(config)


def test_check_reports_stack_routes(tmp_path):
    run_dir = tmp_path / "cfg"
    config = write_config(run_dir, {
        "model": {"factory": CBP_MODEL},
        "train": {"param_groups": MIXED, "cbp": CBP},
    })
    report = train.check(config)
    assert "optimizer: OptimizerStack(holon, adam)" in report  # TINY fallback is adam


# ------------------------------------------------------------ provenance
def test_meta_records_core_impl_hashes(tmp_path):
    run_dir = tmp_path / "prov"
    assert train.execute(write_config(run_dir, {
        "model": {"factory": CBP_MODEL}, "train": {"cbp": CBP}})) == 0
    meta = json.loads((run_dir / "meta.json").read_text())
    core = meta["core_impl"]
    for name in ("holon_optimizer.py", "optimization.py", "continual_backprop.py"):
        p = TESTS.parent / name
        assert core[name] == hashlib.sha256(p.read_bytes()).hexdigest()


# ----------------------------------------------------- exception path
def test_guard_trip_with_live_stack_writes_failed_cleanly(tmp_path):
    run_dir = tmp_path / "guard"
    code = train.execute(write_config(run_dir, {
        "model": {"factory": CBP_MODEL},
        "train": {
            "cbp": CBP,
            "guards": [{"metric": "cbp_recycled", "above": 0, "streak": 1,
                        "abort": "CBP SILENT"}],
            "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}],
        },
    }))
    assert code == 1
    failed = (run_dir / "FAILED").read_text()
    assert "GuardTrip: CBP SILENT" in failed
    assert not (run_dir / "DONE").exists()


def test_gated_unit_recycles_through_the_engine(tmp_path):
    """The gated (up, gate, down) protocol end to end, not just unit-level."""
    rows = run_mode("pretrain", tmp_path / "gated", {
        "model": {"factory": f"{TESTS}/toy_models.py:GatedCBPProbe"},
        "train": {"cbp": CBP, "optimizer": "adamw"},
    })
    assert rows
    assert float(rows[-1]["cbp_recycled_total"]) > 0


def test_checkpoint_payload_carries_holon_adamw_and_cbp_state(tmp_path):
    """The checkpoint's `optimizer` payload must be a full OptimizerStack
    state: versioned format, per-route fingerprints, HOLON momentum +
    hypergradient state, AdamW moments, and the CBP utility/age records
    -- restorable into a freshly built stack (the engine resume path)."""
    import optimization

    run_dir = tmp_path / "payload"
    # A CHUNKED stop (not DONE): the chunk snapshot is what resume reads.
    # ( execute()'s final post-DONE checkpoint is weights-only and also
    # rewrites step_{N}.pt -- pre-existing semantics, harmless since DONE
    # never resumes.)
    assert train.execute(write_config(run_dir, {
        "model": {"factory": CBP_MODEL},
        "train": {
            "lr": 0.01, "optimizer": "adamw",
            "param_groups": [
                {"match": "net.1.weight", "optimizer": "holon"},
                {"match": "*"},
            ],
            "cbp": CBP,
            "chunk_steps": 2,
            "phases": [{"name": "ntp", "steps": 4, "lr": 0.01}],
        },
    })) == 2
    # NOTE: execute()'s final post-DONE checkpoint is weights-only (pre-
    # existing engine semantics); the per-step checkpoints carry the
    # optimizer payload -- step_2.pt is what a CHUNKED resume would read.
    ck = torch.load(run_dir / "checkpoints" / "step_2.pt", weights_only=False)
    opt = ck["optimizer"]
    assert opt["format"] == optimization.STACK_FORMAT
    routes = {r["name"]: r for r in opt["routes"]}
    assert set(routes) == {"holon", "adamw"}
    holon = routes["holon"]["state"]["state"]
    assert any(torch.is_tensor(v) and v.abs().sum() > 0
               for entry in holon.values() for k, v in entry.items() if k == "buf"), \
        "HOLON momentum buffers must be checkpointed"
    assert any(k == "log_alpha" for entry in holon.values() for k in entry), \
        "HOLON per-layer hypergradient state must be checkpointed"
    adamw = routes["adamw"]["state"]["state"]
    assert any(k == "exp_avg" for entry in adamw.values() for k in entry)
    cbp = opt["cbp"]
    assert cbp["version"] == 1 and cbp["total_recycled"] > 0
    assert [u["name"] for u in cbp["units"]] == ["net.1"]
    assert cbp["units"][0]["utility"].shape == (8,)
    assert cbp["units"][0]["age"].shape == (8,)
    # the payload restores into a fresh stack (fingerprints match)
    cfg = train.load_config(run_dir / "config.yaml")
    exp = train.Experiment(cfg, train.search_path(run_dir / "config.yaml"), "cpu")
    stack = train.make_training_stack(exp.model, cfg["train"])
    stack.load_state_dict(torch.load(run_dir / "checkpoints" / "step_2.pt",
                                     weights_only=False)["optimizer"])
