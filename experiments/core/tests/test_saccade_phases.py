"""The three-stage active-vision arc (core/saccade_phases.py), end to end
with the sketch model from models/saccade_training.py on CPU."""

import sys
from pathlib import Path

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))  # core/
sys.path.insert(0, str(TESTS.parents[1] / "models"))  # experiments/models

import saccade_phases as sp  # noqa: E402
from saccade_training import MinimalSaccadicVLM  # noqa: E402


def make_batch(B=4, H=24, W=24, d_model=32, vocab=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.rand(B, 3, H, W, generator=g) * 2 - 1,
        "prompt_emb": torch.randn(B, d_model, generator=g),
        "target": torch.randint(0, vocab, (B,), generator=g),
        "target_xy": torch.rand(B, 2, generator=g) * 2 - 1,
    }


def make_model(d_model=32, vocab=8, seed=0):
    torch.manual_seed(seed)
    return MinimalSaccadicVLM(d_model=d_model, vocab_size=vocab, num_exc=24, num_inh=8)


# ------------------------------------------------------------------ schedule


def test_stage_boundaries_and_inner_progress():
    assert sp.stage_for_progress(0.0) == "warmup"
    assert sp.stage_for_progress(0.29) == "warmup"
    assert sp.stage_for_progress(0.30) == "self_distill"
    assert sp.stage_for_progress(0.69) == "self_distill"
    assert sp.stage_for_progress(0.70) == "vpo"
    assert sp.stage_progress(0.0) == pytest.approx(0.0)
    assert sp.stage_progress(0.50) == pytest.approx(0.5)
    assert sp.stage_progress(0.70) == pytest.approx(0.0)
    assert sp.stage_progress(1.0) == pytest.approx(1.0)


def test_curriculum_noise_ramps_and_flattens():
    assert sp.curriculum_noise(0.0) == pytest.approx(0.05)
    assert sp.curriculum_noise(0.29) == pytest.approx(0.05)
    mid = sp.curriculum_noise(0.50)
    assert 0.05 < mid < 0.30
    assert sp.curriculum_noise(0.70) == pytest.approx(0.30)
    assert sp.curriculum_noise(1.0) == pytest.approx(0.30)


def test_distill_taper_declines_to_floor():
    assert sp.distill_taper(0.0) == pytest.approx(1.0)
    assert sp.distill_taper(1.0) == pytest.approx(0.2)
    assert sp.distill_taper(0.5) == pytest.approx(0.6)


def test_grad_mode_and_param_groups_follow_the_stage():
    model = make_model()
    sp.set_stage_grad_mode(model, "warmup")
    assert not any(p.requires_grad for n, p in model.named_parameters() if n.startswith("backbone"))
    assert any(p.requires_grad for n, p in model.named_parameters() if n.startswith("in_to_e"))
    groups = sp.staged_param_groups(model, "warmup", lr=1e-3)
    assert len(groups) == 1  # frozen backbone gets no group

    sp.set_stage_grad_mode(model, "self_distill")
    assert all(p.requires_grad for n, p in model.named_parameters() if n.startswith("backbone"))
    groups = sp.staged_param_groups(model, "self_distill", lr=1e-3)
    assert len(groups) == 2 and groups[1]["lr"] == pytest.approx(1e-4)  # 0.1x

    groups = sp.staged_param_groups(model, "vpo", lr=1e-3)
    assert len(groups) == 2 and groups[1]["lr"] == pytest.approx(5e-5)  # 0.05x


# ------------------------------------------------------------------ VPO math


def test_vpo_advantages_rank_rollouts_and_center():
    torch.manual_seed(0)
    # Rollout 0 dominates on every axis -> positive advantage under all
    # Dirichlet weightings; the dominated one goes negative.
    rewards = torch.tensor([[3.0, 3.0, 3.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    adv = sp.compute_vpo_group_advantages(rewards, num_dirs=64)
    assert adv.shape == (3,)
    assert adv[0] > 0 > adv[2]
    assert adv.mean().abs() < 0.2  # roughly centered within the group
    # One rollout: no baseline to compare against.
    assert torch.equal(sp.compute_vpo_group_advantages(rewards[:1]), torch.zeros(1))


def test_reward_vector_axes():
    B, K, V = 4, 3, 6
    targets = torch.zeros(B, dtype=torch.long)
    logits = torch.zeros(B, V)
    logits[:, 0] = 20.0  # certain of the right class
    target_xy = torch.zeros(B, 2)
    centers = torch.zeros(B, K, 2)  # parked exactly on target: max coverage, no travel
    rewards, parts = sp.reward_vector(logits, centers, targets, target_xy)
    assert rewards.shape == (B, 3)
    assert rewards[:, 0].mean() > 0.99  # r_acc
    assert rewards[:, 1].mean() == pytest.approx(1.0)  # r_hit
    assert rewards[:, 2].mean() == pytest.approx(0.0)  # r_eff
    assert set(parts) == {"r_acc", "r_hit", "r_eff"}


# ------------------------------------------------------------------- phases


def test_warmup_loss_flows_to_front_end_only():
    model, batch = make_model(), make_batch()
    sp.set_stage_grad_mode(model, "warmup")
    out = model(batch["image"], batch["prompt_emb"], num_saccades=3, stochastic=False, radius=0.30)
    loss, parts = sp.warmup_loss(model, batch["image"], out, batch["target_xy"])
    assert {"recon", "coord", "wiring"} <= set(parts)
    loss.backward()
    assert model.in_to_e.weight.grad is not None
    assert all(p.grad is None for n, p in model.named_parameters() if n.startswith("backbone"))


def test_self_distill_loss_terms_and_zero_kd_when_identical():
    model, batch = make_model(), make_batch()
    student = model(batch["image"], batch["prompt_emb"], num_saccades=4, stochastic=False)
    teacher = sp.teacher_pass(model, batch["image"], batch["prompt_emb"], 4, 0.25)
    assert teacher["centers"].shape[1] == 6  # the higher-budget pass
    assert not teacher["logits"].requires_grad
    loss, parts = sp.self_distill_loss(model, student, teacher, batch["target"])
    assert {"task", "kd", "path", "wiring"} <= set(parts)
    assert torch.isfinite(loss) and parts["task"] > 0
    # A teacher identical to the student gives zero KL.
    loss2, parts2 = sp.self_distill_loss(model, student, student, batch["target"], w_path=0.0)
    assert parts2["kd"] == pytest.approx(0.0, abs=1e-6)


def test_vpo_loss_updates_the_policy():
    model, batch = make_model(), make_batch()
    sp.set_stage_grad_mode(model, "vpo")
    loss, parts = sp.vpo_loss(model, batch["image"], batch["prompt_emb"],
                              batch["target"], batch["target_xy"], group_size=4)
    assert {"ce", "pg", "ent", "adv_std", "r_acc", "r_hit", "r_eff", "wiring"} <= set(parts)
    assert torch.isfinite(loss)
    loss.backward()
    # Policy heads and the E/I cell get gradient; rewards stay per-axis.
    assert model.delta_mean.weight.grad is not None
    assert model.w_ee.grad is not None


def test_phase_loss_dispatches_every_stage():
    model, batch = make_model(), make_batch()
    for stage in sp.STAGES:
        model.zero_grad()
        loss, parts = sp.phase_loss(
            stage, model, batch["image"], batch["prompt_emb"],
            batch["target"], batch["target_xy"], stage_p=0.5,
        )
        assert torch.isfinite(loss), stage
        assert parts, stage
        loss.backward()


def test_phase_loss_rejects_unknown_stage():
    model, batch = make_model(), make_batch()
    with pytest.raises(ValueError, match="unknown stage"):
        sp.phase_loss("zzz", model, batch["image"], batch["prompt_emb"],
                      batch["target"], batch["target_xy"])
