"""core/saccade_phases.py -- the three-stage active-vision training arc.

Implements models/multimodal_training.md (Warmup -> Self-Distillation
Curriculum -> VPO RL) as loss/schedule functions a saccadic plug-in
model calls from its `training_loss` hook; the engine (train.py) stays
architecture-agnostic. Grown from the sketch in
models/saccade_training.py.

Model contract -- forward(image, prompt_emb, num_saccades=K,
stochastic=bool, radius=r) returns a dict with:

    logits          (B, n_classes)   task output
    centers         (B, K, 2)        fixation path in [-1, 1]^2
    tokens|fov_seq  (B, K, d_model)  foveal tokens along the path
    log_prob        (B,)             policy log-prob (stochastic passes)
    entropy         (B,)

Optional hooks: model.aux_patch_recon (warmup reconstruction decoder),
model.wiring_penalty() (E/I wiring regularizer).

Stages (stage_for_progress):

    warmup       ground foveal tokens (reconstruction) + prompt-anchored
                 focus (coordinate loss); backbone frozen.
    self_distill a higher-budget self-teacher pass (more saccades, wider
                 radius, no grad) distills logits AND the scanpath; the
                 backbone co-adapts at a low LR; the distill weight
                 tapers as the difficulty curriculum rises.
    vpo          stochastic group rollouts scored with a reward VECTOR
                 (accuracy, coverage, efficiency); per-group advantages
                 averaged over randomized Dirichlet scalarizations, so
                 diverse scanpath strategies survive instead of
                 collapsing onto one scalar-reward habit.

Guardrails (from the plan): keep the reward vector at 2-3 crisp axes,
log each axis separately (every phase returns a parts dict -> train_<k>
metrics columns), and keep max_step_delta / E/I damping bounded on the
model side -- exploratory VPO rollouts probe wide jumps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

STAGES = ("warmup", "self_distill", "vpo")

# ------------------------------------------------------------------ schedule


def stage_for_progress(progress: float, boundaries: tuple[float, float] = (0.30, 0.70)) -> str:
    """progress in [0, 1] (step / total_steps) -> the active stage."""
    lo, hi = boundaries
    if progress < lo:
        return "warmup"
    if progress < hi:
        return "self_distill"
    return "vpo"


def stage_progress(progress: float, boundaries: tuple[float, float] = (0.30, 0.70)) -> float:
    """Progress WITHIN the active stage, in [0, 1] -- drives the
    difficulty curriculum and the distillation taper."""
    lo, hi = boundaries
    stage = stage_for_progress(progress, boundaries)
    if stage == "warmup":
        return progress / max(lo, 1e-9)
    if stage == "self_distill":
        return (progress - lo) / max(hi - lo, 1e-9)
    return (progress - hi) / max(1.0 - hi, 1e-9)


def curriculum_noise(progress: float, start: float = 0.05, end: float = 0.30,
                     boundaries: tuple[float, float] = (0.30, 0.70)) -> float:
    """Input-noise level for the difficulty ladder: flat `start` during
    warmup, ramping to `end` by the end of self_distill, flat after.
    Clean, high-contrast inputs first; cluttered / degraded inputs later."""
    if progress < boundaries[0]:
        return start
    t = min(1.0, stage_progress(progress, boundaries))
    return start + (end - start) * (t if progress < boundaries[1] else 1.0)


def distill_taper(p: float, start: float = 1.0, floor: float = 0.2) -> float:
    """Distillation weight as difficulty rises within self_distill:
    strong scanpath/logit guidance early (the teacher knows where the
    evidence is), tapered to `floor` so the student stands alone later."""
    return start + (floor - start) * min(1.0, max(0.0, p))


def set_stage_grad_mode(model: torch.nn.Module, stage: str,
                        backbone_prefixes: tuple[str, ...] = ("backbone", "head")) -> None:
    """Freeze the backbone in warmup; train it (at a low LR, see
    staged_param_groups) afterwards. Front-end modules -- foveal/audio
    encoders, prompt-to-start head, E/I saccade cell -- always train."""
    train_backbone = stage != "warmup"
    for name, p in model.named_parameters():
        if name.split(".")[0] in backbone_prefixes:
            p.requires_grad = train_backbone


def staged_param_groups(model: torch.nn.Module, stage: str, lr: float,
                        backbone_prefixes: tuple[str, ...] = ("backbone", "head"),
                        self_distill_frac: float = 0.1, vpo_frac: float = 0.05,
                        weight_decay: float = 1e-4) -> list[dict]:
    """Optimizer param groups for the joint schedule: sampler/RNN and
    encoders at `lr`; the backbone at a fraction of it (the plan's
    0.05x-0.2x), lowest in VPO so RL can't drag the language/reasoning
    backbone. In warmup the backbone is frozen and gets no group."""
    front, backbone = [], []
    for name, p in model.named_parameters():
        (backbone if name.split(".")[0] in backbone_prefixes else front).append(p)
    groups = [{"params": front, "lr": lr, "weight_decay": weight_decay}]
    if stage == "self_distill":
        groups.append({"params": backbone, "lr": lr * self_distill_frac, "weight_decay": weight_decay})
    elif stage == "vpo":
        groups.append({"params": backbone, "lr": lr * vpo_frac, "weight_decay": weight_decay})
    return groups


# ------------------------------------------------------------------ VPO math


def compute_vpo_group_advantages(reward_vecs: torch.Tensor, num_dirs: int = 32,
                                 dir_alpha: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Vector Policy Optimization within-group advantages.

    reward_vecs: (G, K_obj) rewards of G rollouts of ONE prompt over
    K_obj reward axes. Instead of collapsing the vector into one fixed
    scalar, sample `num_dirs` weightings w ~ Dir(dir_alpha), standardize
    the scalarized rewards within the group per direction, and average
    over directions -> (G,) advantages. Rollouts that are good under
    MANY objective weightings win; single-axis specialists don't
    dominate, which keeps diverse sampling strategies alive.
    """
    G = reward_vecs.shape[0]
    if G <= 1:
        return torch.zeros(G, device=reward_vecs.device, dtype=reward_vecs.dtype)
    conc = torch.full((reward_vecs.shape[-1],), dir_alpha,
                      device=reward_vecs.device, dtype=torch.float32)
    weights = torch.distributions.Dirichlet(conc).sample((num_dirs,)).to(reward_vecs.dtype)
    scalarized = reward_vecs @ weights.t()                       # (G, num_dirs)
    mean = scalarized.mean(dim=0, keepdim=True)
    std = scalarized.std(dim=0, keepdim=True).clamp(min=eps)
    return ((scalarized - mean) / std).mean(dim=1)               # (G,)


def reward_vector(logits: torch.Tensor, centers: torch.Tensor, targets: torch.Tensor,
                  target_xy: torch.Tensor, hit_scale: float = 1.5,
                  eff_coef: float = 0.15) -> tuple[torch.Tensor, dict]:
    """The reward vector r in R^3 (the plan's three crisp axes):

        r_acc  task correctness: softmax prob of the target class
        r_hit  evidence/coverage: 1 - clamp(min_t ||c_t - target_xy|| / hit_scale)
        r_eff  efficiency: -eff_coef * total path length

    Returns ((B, 3) rewards, parts) with per-axis means -- log the axes
    separately so one dominating axis is visible in metrics.csv."""
    with torch.no_grad():
        r_acc = F.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        dist = torch.linalg.norm(centers - target_xy.unsqueeze(1), dim=-1).min(dim=-1).values
        r_hit = 1.0 - (dist / hit_scale).clamp(0.0, 1.0)
        jumps = torch.linalg.norm(centers[:, 1:, :] - centers[:, :-1, :], dim=-1).sum(dim=-1)
        r_eff = -eff_coef * jumps
        rewards = torch.stack([r_acc, r_hit, r_eff], dim=-1)
    parts = {"r_acc": float(r_acc.mean()), "r_hit": float(r_hit.mean()), "r_eff": float(r_eff.mean())}
    return rewards, parts


# ------------------------------------------------------------------- phase 1


def warmup_loss(model: torch.nn.Module, image: torch.Tensor, out: dict,
                target_xy: torch.Tensor, aux_decode=None,
                w_coord: float = 0.5, w_wiring: float = 1e-3) -> tuple[torch.Tensor, dict]:
    """Stage 1 -- sensory & prompt-anchor warmup.

    Grounds foveal tokens by reconstructing the image sample AT the
    first fixation (needs an aux decoder: model.aux_patch_recon or an
    explicit aux_decode), and anchors the scanpath's final focus on the
    coarse target region (the prompt-to-initial-focus supervision).
    `out` comes from a deterministic (stochastic=False) forward."""
    tokens = out.get("tokens", out.get("fov_seq"))
    centers = out["centers"]
    B, C = image.shape[0], image.shape[1]
    loss = image.new_zeros(())
    parts: dict[str, float] = {}

    aux_decode = aux_decode or getattr(model, "aux_patch_recon", None)
    if aux_decode is not None:
        gt = F.grid_sample(
            image, centers[:, :1, :].view(B, 1, 1, 2),
            mode="bilinear", padding_mode="border", align_corners=True,
        ).view(B, C)
        recon = F.mse_loss(aux_decode(tokens[:, 0, :]), gt)
        loss = loss + recon
        parts["recon"] = float(recon.detach())

    coord = F.smooth_l1_loss(centers[:, -1, :], target_xy)
    loss = loss + w_coord * coord
    parts["coord"] = float(coord.detach())

    if hasattr(model, "wiring_penalty"):
        wiring = model.wiring_penalty()
        loss = loss + w_wiring * wiring
        parts["wiring"] = float(wiring.detach())
    return loss, parts


# ------------------------------------------------------------------- phase 2


def teacher_pass(model: torch.nn.Module, image: torch.Tensor, prompt_emb: torch.Tensor,
                 num_saccades: int, radius: float, extra_saccades: int = 2,
                 teacher_radius: float = 0.40) -> dict:
    """The stronger self-teacher: same model, no grad, MORE saccades and
    a WIDER foveal radius (a higher-budget reference pass). For an
    EMA-stabilized teacher, pass an EMA copy of the model instead."""
    with torch.no_grad():
        return model(image, prompt_emb, num_saccades=num_saccades + extra_saccades,
                     stochastic=False, radius=teacher_radius)


def self_distill_loss(model: torch.nn.Module, student_out: dict, teacher_out: dict,
                      targets: torch.Tensor, temperature: float = 2.0,
                      w_kd: float = 0.5, w_path: float = 0.25,
                      w_wiring: float = 1e-3) -> tuple[torch.Tensor, dict]:
    """Stage 2 -- self-distillation curriculum.

    task CE + logit alignment to the teacher (KL at `temperature`, the
    classic T^2-scaled soft-target loss) + soft scanpath guidance toward
    where the higher-budget pass finally focused. Weight w_kd / w_path
    with distill_taper(stage_progress) as difficulty rises."""
    task = F.cross_entropy(student_out["logits"], targets)
    kd = F.kl_div(
        F.log_softmax(student_out["logits"] / temperature, dim=-1),
        F.softmax(teacher_out["logits"] / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature * temperature
    path = F.smooth_l1_loss(student_out["centers"][:, -1, :], teacher_out["centers"][:, -1, :])
    loss = task + w_kd * kd + w_path * path
    parts = {"task": float(task.detach()), "kd": float(kd.detach()), "path": float(path.detach())}
    if hasattr(model, "wiring_penalty"):
        wiring = model.wiring_penalty()
        loss = loss + w_wiring * wiring
        parts["wiring"] = float(wiring.detach())
    return loss, parts


# ------------------------------------------------------------------- phase 3


def vpo_loss(model: torch.nn.Module, image: torch.Tensor, prompt_emb: torch.Tensor,
             targets: torch.Tensor, target_xy: torch.Tensor, group_size: int = 4,
             num_saccades: int = 4, radius: float = 0.25, num_dirs: int = 24,
             dir_alpha: float = 1.0, ent_beta: float = 1e-2,
             w_wiring: float = 1e-3) -> tuple[torch.Tensor, dict]:
    """Stage 3 -- end-to-end RL with Vector Policy Optimization.

    `group_size` stochastic rollouts per input; each is scored with the
    reward VECTOR (reward_vector), advantages come from randomized
    Dirichlet scalarizations within the group (compute_vpo_group_advantages),
    and the saccade policy is updated by REINFORCE on its log_prob plus
    the task CE and a mild entropy bonus. Returns (loss, parts) with the
    per-axis reward means included."""
    B = image.shape[0]
    img_g = image.repeat_interleave(group_size, dim=0)
    prompt_g = prompt_emb.repeat_interleave(group_size, dim=0)
    targets_g = targets.repeat_interleave(group_size, dim=0)
    target_xy_g = target_xy.repeat_interleave(group_size, dim=0)

    out = model(img_g, prompt_g, num_saccades=num_saccades, stochastic=True, radius=radius)

    rewards, rparts = reward_vector(out["logits"], out["centers"], targets_g, target_xy_g)
    adv = torch.stack(
        [compute_vpo_group_advantages(rewards.view(B, group_size, -1)[b],
                                      num_dirs=num_dirs, dir_alpha=dir_alpha) for b in range(B)],
        dim=0,
    ).reshape(B * group_size)

    ce = F.cross_entropy(out["logits"], targets_g)
    pg = -(adv.detach() * out["log_prob"]).mean()
    ent = out["entropy"].mean()
    loss = ce + pg - ent_beta * ent
    parts = {
        "ce": float(ce.detach()), "pg": float(pg.detach()), "ent": float(ent.detach()),
        "adv_std": float(adv.std().detach()), **rparts,
    }
    if hasattr(model, "wiring_penalty"):
        wiring = model.wiring_penalty()
        loss = loss + w_wiring * wiring
        parts["wiring"] = float(wiring.detach())
    return loss, parts


# ----------------------------------------------------------------- dispatcher


def phase_loss(stage: str, model: torch.nn.Module, image: torch.Tensor,
               prompt_emb: torch.Tensor, targets: torch.Tensor, target_xy: torch.Tensor,
               num_saccades: int = 4, radius: float = 0.25,
               stage_p: float = 0.0, **kw) -> tuple[torch.Tensor, dict]:
    """One-call hook for a plug-in's training_loss: dispatch on the stage
    (stage_for_progress of the run's progress), running the teacher pass
    and distillation taper internally for self_distill. Extra kwargs go
    to the phase function. `stage_p` is stage_progress(progress)."""
    if stage == "warmup":
        out = model(image, prompt_emb, num_saccades=max(3, num_saccades - 1),
                    stochastic=False, radius=max(radius, 0.30))
        return warmup_loss(model, image, out, target_xy, **kw)
    if stage == "self_distill":
        taper = distill_taper(stage_p)
        out = model(image, prompt_emb, num_saccades=num_saccades, stochastic=False, radius=radius)
        teacher = teacher_pass(model, image, prompt_emb, num_saccades, radius)
        kw["w_kd"] = kw.get("w_kd", 0.5) * taper
        kw["w_path"] = kw.get("w_path", 0.25) * taper
        loss, parts = self_distill_loss(model, out, teacher, targets, **kw)
        parts["taper"] = taper
        return loss, parts
    if stage == "vpo":
        return vpo_loss(model, image, prompt_emb, targets, target_xy,
                        num_saccades=num_saccades, radius=radius, **kw)
    raise ValueError(f"unknown stage '{stage}' (expected one of: {', '.join(STAGES)})")
