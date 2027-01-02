"""P6/P7 integration: MatchedCode + MuxLoop through the real engine
(core/train.py) -- the v35 driver path expressed as ONE config.yaml.

Synthetic data in tmp_path (memmap windows, pre-tokenized JEPA pairs,
microns B1/B2/cov); a tiny MuxLM on CPU; a 3-phase curriculum
(ntp -> jepa blocks -> distill) run to DONE. Then the money test: a
chunked run (train.chunk_steps + resume) reproduces the uninterrupted
run bit-for-bit, which exercises rig aux state, the train-step counter,
the lazy teacher rebuild, and metrics dedupe together.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
EXPERIMENTS = TESTS.parent.parent
sys.path.insert(0, str(EXPERIMENTS))
sys.path.insert(0, str(EXPERIMENTS / "models"))

import codetok  # noqa: E402
from conftest import write_config  # noqa: E402

import train  # noqa: E402

PROBE_TASK = "tasks/matched_code.py:MatchedCode"
PROBE_MODEL = "models/mux_loop.py:MuxLoop"

V = codetok.VOCAB_SIZE  # MuxLM requires the full tokenizer vocab (tied embedding)


def _synth_data(tmp: Path):
    rng = np.random.default_rng(0)
    data = tmp / "codeparrot"
    data.mkdir(parents=True, exist_ok=True)
    for name, n in (("train", 4096), ("val", 512)):
        (data / f"{name}.bin").write_bytes(rng.integers(3, V, n, dtype=np.int32).tobytes())
    (data / "meta.json").write_text(json.dumps({"dtype": "int32"}))
    jepa = tmp / "jepa_delex"
    jepa.mkdir(parents=True, exist_ok=True)
    n_tr, n_va, s = 32, 16, 24

    def pairs(n):
        ids = rng.integers(3, V, (n, s)).astype(np.int64)
        mask = np.zeros((n, s), dtype=bool)
        mask[:, -3:] = True  # a few PADs
        return ids, mask

    a_tr, ma_tr = pairs(n_tr)
    b_tr, mb_tr = pairs(n_tr)
    a_va, ma_va = pairs(n_va)
    b_va, mb_va = pairs(n_va)
    np.savez(jepa / "tokenized.npz",
             train_ids_a=a_tr, train_mask_a=ma_tr, train_ids_b=b_tr, train_mask_b=mb_tr,
             val_ids_a=a_va, val_mask_a=ma_va, val_ids_b=b_va, val_mask_b=mb_va)
    ntp = tmp / "jepa_orig"
    ntp.mkdir(parents=True, exist_ok=True)
    np.savez(ntp / "tokenized.npz", train_ids_b=b_tr, val_ids_b=b_va)
    (jepa / "baselines.json").write_text(json.dumps({"lex_delex_r1_64": 0.9, "skel_64": 0.95}))
    micro = tmp / "microns"
    micro.mkdir(parents=True, exist_ok=True)
    np.save(micro / "B1_indices.npy", np.zeros((2, 4), dtype=np.int64))
    np.save(micro / "B1_values.npy", np.ones(4, dtype=np.float32))
    np.save(micro / "B1_shape.npy", np.array([16, 6]))
    np.save(micro / "B2_indices.npy", np.zeros((2, 2), dtype=np.int64))
    np.save(micro / "B2_values.npy", np.ones(2, dtype=np.float32))
    np.save(micro / "B2_shape.npy", np.array([6, 3]))
    np.save(micro / "cov.npy", np.eye(16, dtype=np.float32))
    return data, jepa, ntp, micro


PHASES = [
    {"name": "ntp", "steps": 2, "lr": 0.01},
    {"name": "jepa", "lr": 0.005, "blocks": [[2, 2]], "fast_warm_steps": 1},
    {"name": "distill", "steps": 1, "lr": 0.005},
]


def _config(tmp: Path):
    data, jepa, ntp, micro = _synth_data(tmp / "data")
    return {
        "seed": 0,
        "device": "cpu",
        "model": {
            "factory": PROBE_MODEL,
            "vocab_size": V, "d_model": 32, "n_heads": 4, "d_ff": 64, "n_layers": 2,
            "max_len": 64, "attn_impl": "eager", "dropout": 0.0,
            "n_latents": 2, "max_span": 8, "beta": 1.0, "loop_min": 1, "loop_max": 4,
            "feedback": "projected", "feedback_opts": {"scale": "embedding"},
            "gamma": 1.0, "gamma_warmup": 0, "gamma_ramp": 0, "global_loss": "relative",
            "loop_sampler": "fixed", "loop_bptt": 2,
            "mux_normalize": True, "mux_temperature": 0.2, "step_emb_scale": 0.02,
            "vicreg_weight": 0.0,
            "residual": "cmhc",
            "residual_opts": {"n": 4, "gamma": 0.9, "num_fracs": 1, "num_model_layers": 2,
                              "stream_embed": True, "reduce": "sum", "stream_split": True},
            "loop": {"max_steps": 8, "whiten": {"warmup": 4}},
            "heads": {
                "jepa": {"proj_dim": 8, "n_heads": 2, "dropout": 0.1, "queue": 8,
                         "w": 0.5, "ntp_w": 0.1, "unif_w": 0.05},
                "nextlat": {"microns": str(micro), "n_nodes": 16, "k_latent": 4,
                            "mux_width": 4, "w": 0.1},
                "sadl": {"w": 0.0},
                "distill": {"alpha": 0.3, "tau": 2.0, "teacher_k": 2},
                "hinges": {"lags": [1]},
                "bptt": 2,
                "probe_every": 2,
                "chunk": 8,
            },
        },
        "task": {
            "factory": PROBE_TASK,
            "data": str(tmp / "data" / "codeparrot"),
            "seq": 24, "lq": 8, "lt": 10, "la": 4,
            "n_train": 128, "n_val": 32,
            "jepa_data": str(tmp / "data" / "jepa_delex"),
            "ntp_data": str(tmp / "data" / "jepa_orig"),
            "jepa_seq": 24,
            "baselines": [str(tmp / "data" / "jepa_delex" / "baselines.json")],
            "phases": PHASES,
            "warmup_batches": 4,
        },
        "train": {
            "phases": PHASES,
            "batch_size": 4,
            "optimizer": "adamw", "lr": 0.005, "grad_clip": 1.0,
            "param_groups": [
                {"match": "core.feedback.*", "weight_decay": 0.05, "lr_mult": 0.3},
                {"match": "core.residual.stream_embed"},
                {"match": "*dynamic_alpha_fn*"},
                {"match": "*"},
            ],
            "label_smoothing": 0.1,
            "guards": [],
            "checkpoint_every": 2,
        },
    }


def _rows(run_dir: Path):
    with (run_dir / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _strip(rows):
    # Probe-replay columns (val_jepa_*, margins, AUC, baselines) refresh at
    # chunk-boundary-dependent times -- a resumed process re-probes at
    # Runner init with WARM stats, so mid-run rows legitimately show
    # different stale values across chunkings (display only; they feed no
    # gradient). Everything that feeds the weights (losses, lr, grad
    # norms, train parts) must match bit-for-bit.
    # train_jepa_r1 / pos_cos also appear as probe-cache replays in rows
    # where the JEPA head is phase-gated off (their true train-batch
    # values are still checked in the rows where the head runs, via
    # train_jepa_loss and the rest of the parts).
    drop = {"train_jepa_r1", "train_jepa_r1_b2a", "train_jepa_pos_cos", "train_jepa_r1_fullpool"}
    return [{k: v for k, v in r.items() if k != "wall" and k not in drop
             and (k == "val_loss" or not k.startswith("val_"))}
            for r in rows]


def test_three_phase_run_completes(tmp_path):
    run_dir = tmp_path / "run"
    config = write_config(run_dir, _config(tmp_path))
    assert train.execute(config) == 0, (run_dir / "FAILED").read_text()
    assert (run_dir / "DONE").exists()
    rows = _rows(run_dir)
    assert [(r["phase"], r["K"]) for r in rows] == [
        ("ntp", "0"), ("ntp", "0"), ("jepa", "2"), ("jepa", "2"), ("distill", "0")]
    cols = list(rows[0])
    # the v35-landmark columns exist through the engine's val_/train_ scheme
    for c in ("train_mux", "train_jepa_loss", "train_distill_kl",
              "train_H_latent", "train_content_frac", "val_jepa_r1",
              "val_loss", "val_lex_delex_r1_64", "val_auc", "val_null_cos"):
        assert c in cols, f"missing column {c} (have {cols})"
    jepa_terms = {"train_jepa_loss", "train_jepa_ntp_loss", "train_jepa_q_len",
                  "train_jepa_unif", "train_sadl_q_reg", "train_sadl_d",
                  "train_sadl_q_exc_a", "train_sadl_k_exc_a", "train_sadl_k_tr_a",
                  "train_sadl_q_a", "train_sadl_k_a", "train_sadl_s_a",
                  "train_sadl_q_exc_b", "train_sadl_k_exc_b", "train_sadl_k_tr_b",
                  "train_sadl_q_b", "train_sadl_k_b", "train_sadl_s_b", "train_sadl_s"}
    for r in rows:
        filled = {k for k, v in r.items() if v != ""}
        if r["phase"] == "ntp":
            # loop-only columns are legitimately empty outside loop phases
            assert {"train_loss", "val_loss", "grad_norm", "lr"} <= filled
        elif r["phase"] == "distill":
            # phase 2b is self-distillation: JEPA terms are gated OFF (Rev 1.1)
            empty = {k for k, v in r.items() if v == ""} - {"wall"}
            assert empty <= jepa_terms, f"unexpected empty cells in {r}"
        else:
            empty = {k for k, v in r.items() if v == ""} - {"wall"}
            assert not empty, f"empty cell in {r}"
        assert float(r["val_loss"]) > 0


def test_check_passes(tmp_path):
    report = train.check(write_config(tmp_path / "chk", _config(tmp_path)))
    assert "ok" in report, report
    assert "train step [jepa k=2]:" in report


def test_ntp_stochastic_depth_run(tmp_path):
    cfg = _config(tmp_path)
    phases = [{"name": "ntp", "steps": 8, "lr": 0.005}]
    cfg["train"]["phases"] = phases
    cfg["task"]["phases"] = phases
    cfg["model"].update({
        "ntp_loop": True,
        "ntp_prefix": 8,
        "loop_sampler": "uniform",
        "loop_min": 1,
        "loop_max": 4,
        "loop_bptt": 2,
        "n_latents": 3,
    })
    run_dir = tmp_path / "stochastic_ntp"
    config = write_config(run_dir, cfg)
    assert train.execute(config) == 0, (run_dir / "FAILED").read_text()
    rows = _rows(run_dir)
    assert {r["phase"] for r in rows} == {"ntp"}
    assert {r["K"] for r in rows} == {"0"}, "the curriculum stays flat; the model samples depth"
    depths = [int(float(r["train_loops"])) for r in rows]
    assert set(depths) <= {1, 2, 3, 4} and len(set(depths)) > 1
    assert {r["val_loops"] for r in rows} == {"3.0"}, "validation uses fixed n_latents"
    assert all(float(r["train_H_latent"]) >= 0 for r in rows)

    # Depth draws come from torch RNG: a resumed process must continue the
    # same sampler stream, not restart it or consume a draw in its dry call.
    chunked = tmp_path / "stochastic_ntp_chunked"
    cfg["train"]["chunk_steps"] = 3
    config = write_config(chunked, cfg)
    assert train.execute(config) == 2
    for _ in range(3):
        if train.execute(config, resume=True) == 0:
            break
    assert (chunked / "DONE").exists()
    assert _strip(_rows(chunked)) == _strip(rows)


def test_nextlat_action_embeddings_match_mux_targets(tmp_path):
    from transformer import chunk_spans, mux_targets, positional_weights

    cfg = _config(tmp_path)
    cfg["model"]["gamma"] = 0.0  # must not affect positional action weights
    cfg["model"]["rho"] = 0.65
    config = write_config(tmp_path / "actions", cfg)
    model, _ = train.build(cfg["model"], train.search_path(config))
    trace = torch.randint(3, 2000, (2, 10))
    matching, matching_mask, _ = chunk_spans(trace, 3, model.core.cfg.max_span, model.core.pad_id)
    stale, stale_mask, _ = chunk_spans(trace, 2, model.core.cfg.max_span, model.core.pad_id)
    batches = [
        {"trace": trace},
        {"trace": trace, "spans": matching, "span_mask": matching_mask},
        {"trace": trace, "spans": stale, "span_mask": stale_mask},
    ]
    expected_spans, expected_mask, _ = chunk_spans(
        trace, 3, model.core.cfg.max_span, model.core.pad_id)
    targets = mux_targets(expected_spans, expected_mask, model.core.cfg)
    expected = targets @ model.core.tok_emb.weight
    expected_slot_w = positional_weights(
        model.core.cfg.weighting, model.h["nextlat"]["mux_width"], model.core.cfg.rho,
        model.core.cfg.lam, model.core.cfg.rotary_base).unsqueeze(0).expand(2, -1)
    for batch in batches:
        actual, slot_w = model._build_mux_action_embeds(batch, 3)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(slot_w, expected_slot_w)


def test_ntp_nextlat_observer_then_core_ramp(tmp_path):
    cfg = _config(tmp_path)
    cfg["model"].update({
        "ntp_loop": True, "ntp_prefix": 8,
        "loop_sampler": "fixed", "n_latents": 2,
    })
    cfg["model"]["heads"]["nextlat"].update({
        "ntp": True, "observer_frac": 0.2, "ramp_frac": 0.3,
        "eprop_warmup_lr": 0.0,
    })
    config = write_config(tmp_path / "nextlat_warmup", cfg)
    model, _ = train.build(cfg["model"], train.search_path(config))
    assert model.core.engram_slot is model.nextlat_head.engram_slot
    model.train()
    ids = torch.randint(3, 2000, (2, 25))
    seen_requires_grad = []
    original_forward = model.nextlat_head.forward

    def record_forward(*args, **kwargs):
        seen_requires_grad.append(kwargs["h_loops"].requires_grad)
        return original_forward(*args, **kwargs)

    model.nextlat_head.forward = record_forward
    before_D = model.nextlat_head.D.clone()
    model.set_loop_context(phase="ntp", k=0, block=0, block_steps=10)
    loss, parts = model.training_loss(ids, ids[:, 1:])
    assert parts["nextlat_observer"] == 1.0
    assert parts["nextlat_w"] == pytest.approx(0.1)
    assert seen_requires_grad[-1] is False
    loss.backward()
    assert model.nextlat_head.encoder_in.weight.grad is not None
    assert torch.equal(model.nextlat_head.D, before_D), "observer D warmup is disabled"

    model.zero_grad(set_to_none=True)
    model.set_loop_context(phase="ntp", k=0, block=2, block_steps=10)
    loss, parts = model.training_loss(ids, ids[:, 1:])
    assert parts["nextlat_observer"] == 0.0
    assert parts["nextlat_w"] == pytest.approx(0.1 / 3.0)
    assert seen_requires_grad[-1] is True
    assert model.nextlat_head.eprop_lr == pytest.approx(2e-4)
    loss.backward()

    model.set_loop_context(phase="ntp", k=0, block=4, block_steps=10)
    weight, observer = model._ntp_nextlat_policy()
    assert weight == pytest.approx(0.1) and observer is False


def test_ntp_nextlat_warmup_run_uses_phase_progress(tmp_path):
    cfg = _config(tmp_path)
    phases = [{"name": "ntp", "steps": 6, "lr": 0.005}]
    cfg["train"]["phases"] = phases
    cfg["task"]["phases"] = phases
    cfg["model"].update({
        "ntp_loop": True, "ntp_prefix": 8,
        "loop_sampler": "fixed", "n_latents": 2,
    })
    cfg["model"]["heads"]["nextlat"].update({
        "ntp": True, "observer_frac": 1 / 3, "ramp_frac": 1 / 3,
        "eprop_warmup_lr": 0.0,
    })
    run_dir = tmp_path / "nextlat_warmup_run"
    assert train.execute(write_config(run_dir, cfg)) == 0, (run_dir / "FAILED").read_text()
    rows = _rows(run_dir)
    assert [float(r["train_nextlat_observer"]) for r in rows] == [1, 1, 0, 0, 0, 0]
    assert [float(r["train_nextlat_w"]) for r in rows] == pytest.approx(
        [0.1, 0.1, 0.05, 0.1, 0.1, 0.1])
    assert all(float(r["train_nextlat_loss"]) >= 0 for r in rows)
    assert rows[0]["train_nextlat_D_norm"] == rows[1]["train_nextlat_D_norm"]


def test_chunked_run_matches_uninterrupted(tmp_path):
    run_dir = tmp_path / "whole"
    assert train.execute(write_config(run_dir, _config(tmp_path))) == 0
    reference = _strip(_rows(run_dir))

    chunked = tmp_path / "chunked"
    cfg = _config(tmp_path)
    cfg["train"]["chunk_steps"] = 2
    config = write_config(chunked, cfg)
    assert train.execute(config) == 2
    for _ in range(3):
        if train.execute(config, resume=True) == 0:
            break
    assert (chunked / "DONE").exists()
    assert _strip(_rows(chunked)) == reference, \
        "chunked MuxLoop run must reproduce the uninterrupted run exactly"


def test_resume_rebuilds_teacher_consistently(tmp_path):
    """The teacher is a deepcopy of the phase-1 model made lazily at the
    first loop step. After a resume it must be rebuilt from the RESTORED
    weights -- the chunk-boundary KL values prove it (they are part of
    the bit-for-bit test above; here just assert the run completes)."""
    run_dir = tmp_path / "r"
    cfg = _config(tmp_path)
    cfg["train"]["chunk_steps"] = 3  # boundary INSIDE the jepa block
    config = write_config(run_dir, cfg)
    assert train.execute(config) == 2  # stops at step 3, INSIDE the jepa block
    code = 2
    for _ in range(3):
        code = train.execute(config, resume=True)
        if code == 0:
            break
    assert code == 0
    assert (run_dir / "DONE").exists()


# ------------------------------------------------- HOLON/CBP smoke (P3)
def test_advertises_valid_cbp_units(tmp_path):
    """MuxLoop's CBP adapter: one unit per trunk MLP, valid per the core
    protocol (HOLON_CBP_INTEGRATION_PLAN.md P3)."""
    from continual_backprop import normalize_units
    cfg = _config(tmp_path)
    config = write_config(tmp_path / "units", cfg)
    model, _ = train.build(cfg["model"], train.search_path(config))
    units = normalize_units(model.continual_backprop_units())
    assert [u.name for u in units] == ["core.blocks.0.ff", "core.blocks.1.ff"]
    assert all(u.d_ff == 64 for u in units)


def test_holon_cbp_smoke_run(tmp_path):
    """The real MuxLoop through the P1/P2 stack: HOLON on the trunk MLP
    matrices, AdamW everywhere else, CBP recycling the same MLPs --
    one tiny run to DONE with the new columns live."""
    cfg = _config(tmp_path)
    cfg["train"]["param_groups"] = [
        {"match": "core.blocks.*.ff.*.weight", "optimizer": "holon",
         "options": {"momentum": 0.95, "hypergrad_lr": 0.06}},
        *cfg["train"]["param_groups"],  # v35 groups below; catch-all last
    ]
    cfg["train"]["cbp"] = {
        "enabled": True, "include": ["core.blocks.*.ff"],
        "replacement_rate": 0.5, "maturity_threshold": 2, "utility_decay": 0.99,
    }
    run_dir = tmp_path / "holon_cbp"
    assert train.execute(write_config(run_dir, cfg)) == 0, (run_dir / "FAILED").read_text()
    rows = _rows(run_dir)
    cols = list(rows[0])
    for c in ("lr_holon", "lr_adamw", "cbp_recycled", "cbp_recycled_total", "cbp_units"):
        assert c in cols, f"missing column {c} (have {cols})"
    assert float(rows[-1]["cbp_recycled_total"]) > 0, "maturity 2 + rate 0.5 must recycle"
    assert float(rows[-1]["cbp_units"]) == 2.0
    losses = [float(r["train_loss"]) for r in rows]
    assert all(l == l and abs(l) < 1e6 for l in losses)
