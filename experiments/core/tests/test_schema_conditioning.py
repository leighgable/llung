"""Phase A/B integration: schema rollout + zero-shock conditioning through
the real MuxLoop and the engine (simplicial_schema_conditioning_plan-v3.md).

Covers: schema parts/grads, exact zero-shock at init for all three cond
modes (one zero per gate path), conditioning actually biting once gates
move, engine end-to-end columns, and the money test -- a chunked+resumed
schema/cond run reproducing the uninterrupted run bit-for-bit (scheduled
sampling RNG rides the engine checkpoint).
"""

import csv
import sys
from pathlib import Path

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS.parent.parent))
sys.path.insert(0, str(TESTS.parent.parent / "models"))

from test_mux_loop import _config, _rows  # noqa: E402  (same-dir helper reuse)

import train  # noqa: E402
from conftest import write_config  # noqa: E402


def _schema_cfg(mode="none"):
    return {"enabled": True, "n_nodes": 16, "k_latent": 4, "dt": 0.15,
            "horizon": 4, "w": 0.1, "closed_loop_steps": 2,
            "cond_mode": mode, "cond_draft_loops": 2}


def _build(tmp_path, mode):
    cfg = _config(tmp_path)
    cfg["model"]["ntp_loop"] = True
    cfg["model"]["ntp_prefix"] = 8
    cfg["model"]["schema"] = _schema_cfg(mode)
    config = write_config(tmp_path / f"m_{mode}", cfg)
    exp = train.Experiment(cfg, train.search_path(config), "cpu")
    return exp.model, cfg


SCHEMA_KEYS = ("schema_pred_err", "schema_kl", "schema_tf", "schema_draft_kl",
               "schema_draft_ce", "schema_alpha", "router_prior_snr", "film_delta_rms")


def test_schema_parts_and_grads(tmp_path):
    train.seed_everything(0)
    model, _ = _build(tmp_path, "none")
    model.train()
    ids = torch.randint(3, 2000, (2, 24))
    loss, parts = model.training_loss(ids, ids[:, 1:])
    assert torch.isfinite(loss)
    for k in SCHEMA_KEYS:
        assert k in parts, f"missing schema part {k} (have {sorted(parts)})"
    assert parts["schema_pred_err"] > 0.0 and parts["schema_tf"] == 1.0
    loss.backward()
    grads = {n: p.grad is not None and float(p.grad.abs().sum()) > 0
             for n, p in model.schema_rollout.named_parameters()}
    assert any(grads.values()), "no gradient reached the rollout parameters"


def test_cond_zero_shock_all_modes(tmp_path):
    """plan-v3 4.2/4.3: arms 1-3 must be BIT-IDENTICAL to arm 0 at init."""
    losses = {}
    for mode in ("none", "router_prior", "entry_film", "hybrid"):
        train.seed_everything(0)
        model, _ = _build(tmp_path, mode)
        model.train()
        torch.manual_seed(7)          # identical RNG entering the forward
        ids = torch.randint(3, 2000, (2, 24))
        loss, _ = model.training_loss(ids, ids[:, 1:])
        losses[mode] = float(loss.detach())
    base = losses["none"]
    for mode, v in losses.items():
        assert v == base, f"cond mode {mode} changed the step-0 loss: {v} != {base}"


def _rig_reset(model, k):
    """Direct forward_ntp calls must replay the rig discipline that
    _ntp_loss applies (plan-v3 6.2): the gamma schedule depends on the
    global probe.call counter, so without a reset, two IDENTICAL calls
    already diverge (pre-existing property, not schema-related)."""
    model.rig.set_context(k=k, fast_warm=False)
    model.rig.reset_probe()


def test_cond_output_identical_at_init(tmp_path):
    """A conditioned forward_ntp with schema_u equals the unconditioned one
    while the gates are at zero (verifier-parity foundation)."""
    train.seed_everything(0)
    model, _ = _build(tmp_path, "hybrid")
    model.eval()
    torch.manual_seed(3)
    ids = torch.randint(3, 2000, (2, 16))
    u = torch.randn(2, model.core.cfg.d_model)
    with torch.no_grad():
        _rig_reset(model, 2)
        hp1, ha1, _ = model.core.forward_ntp(ids, prefix=8, n_latents=2)
        _rig_reset(model, 2)
        hp2, ha2, _ = model.core.forward_ntp(ids, prefix=8, n_latents=2,
                                             schema_u=u, schema_cond=model.schema_cond)
    assert torch.equal(hp1, hp2) and torch.equal(ha1, ha2)


def test_cond_bites_once_gate_moves(tmp_path):
    """Sanity: with alpha_prior / film weights perturbed, the conditioned
    pass must differ from the unconditioned one (conditioning is live)."""
    train.seed_everything(0)
    model, _ = _build(tmp_path, "hybrid")
    model.eval()
    with torch.no_grad():
        for mod in model.schema_cond.router_mods.values():
            mod.alpha_prior.fill_(1.0)
        model.schema_cond.film.film_gamma.weight.normal_(0.0, 0.1)
    torch.manual_seed(3)
    ids = torch.randint(3, 2000, (2, 16))
    u = torch.randn(2, model.core.cfg.d_model)
    with torch.no_grad():
        _rig_reset(model, 2)
        hp1, ha1, _ = model.core.forward_ntp(ids, prefix=8, n_latents=2)
        _rig_reset(model, 2)
        hp2, ha2, _ = model.core.forward_ntp(ids, prefix=8, n_latents=2,
                                             schema_u=u, schema_cond=model.schema_cond)
    assert not torch.allclose(ha1, ha2)


def test_cond_params_receive_grads(tmp_path):
    train.seed_everything(0)
    model, _ = _build(tmp_path, "hybrid")
    model.train()
    torch.manual_seed(7)
    ids = torch.randint(3, 2000, (2, 24))
    loss, _ = model.training_loss(ids, ids[:, 1:])
    loss.backward()
    alphas = [m.alpha_prior.grad for m in model.schema_cond.router_mods.values()]
    assert any(a is not None and float(a.abs()) > 0 for a in alphas), \
        "alpha_prior received no gradient"
    assert model.schema_cond.film.film_gamma.weight.grad is not None
    assert float(model.schema_cond.film.film_gamma.weight.grad.abs().sum()) > 0


def test_schema_run_end_to_end(tmp_path):
    cfg = _config(tmp_path)
    cfg["model"]["ntp_loop"] = True
    cfg["model"]["ntp_prefix"] = 8
    cfg["model"]["schema"] = _schema_cfg("hybrid")
    cfg["train"]["phases"] = [{"name": "ntp", "steps": 2, "lr": 0.005}]
    cfg["task"]["phases"] = cfg["train"]["phases"]
    run_dir = tmp_path / "run"
    assert train.execute(write_config(run_dir, cfg)) == 0, (run_dir / "FAILED").read_text()
    rows = _rows(run_dir)
    assert rows
    cols = list(rows[0])
    for c in ("train_" + k for k in SCHEMA_KEYS):
        assert c in cols, f"missing column {c}"
    assert "train_p_tokenstd" in cols, "p_tokenstd must now be a stable column"
    assert all(float(r["train_schema_pred_err"]) > 0 for r in rows)
    meta_schema = [k for k in rows[0] if k.startswith("train_schema")]
    assert meta_schema


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "wall"} for r in rows]


def test_schema_chunked_run_matches_uninterrupted(tmp_path):
    """The money test: scheduled-sampling RNG + all schema/cond state ride
    the checkpoint; chunked+resumed == uninterrupted, bit-for-bit."""
    cfg = _config(tmp_path)
    cfg["model"]["ntp_loop"] = True
    cfg["model"]["ntp_prefix"] = 8
    cfg["model"]["schema"] = _schema_cfg("hybrid")
    whole = tmp_path / "whole"
    assert train.execute(write_config(whole, cfg)) == 0
    reference = _strip(_rows(whole))

    chunked = tmp_path / "chunked"
    cfg["train"]["chunk_steps"] = 2
    config = write_config(chunked, cfg)
    assert train.execute(config) == 2
    for _ in range(4):
        if train.execute(config, resume=True) == 0:
            break
    assert (chunked / "DONE").exists()
    assert _strip(_rows(chunked)) == reference, \
        "chunked schema/cond run must reproduce the uninterrupted run exactly"
