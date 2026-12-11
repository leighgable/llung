import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_vpo_group_advantages(
    reward_vecs: torch.Tensor,  # (G, K_obj)
    num_dirs: int = 32,
    dir_alpha: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    G, _ = reward_vecs.shape
    if G <= 1:
        return torch.zeros(G, device=reward_vecs.device, dtype=reward_vecs.dtype)
    conc = torch.full((reward_vecs.shape[-1],), dir_alpha, device=reward_vecs.device, dtype=torch.float32)
    weights = torch.distributions.Dirichlet(conc).sample((num_dirs,)).to(reward_vecs.dtype)
    scalarized = reward_vecs @ weights.t()  # (G, num_dirs)
    mean = scalarized.mean(dim=0, keepdim=True)
    std = scalarized.std(dim=0, keepdim=True).clamp(min=eps)
    return ((scalarized - mean) / std).mean(dim=1)  # (G,)


class MinimalSaccadicVLM(nn.Module):
    """
    Minimal glimpse-free saccadic visual + prompt model.
    Replaces heavy blocks with small stand-ins so you can focus on the loop structure.
    """

    def __init__(self, d_model: int = 128, vocab_size: int = 64, num_exc: int = 64, num_inh: int = 16):
        super().__init__()
        self.d_model = d_model
        self.num_exc = num_exc
        self.num_inh = num_inh
        h_dim = num_exc + num_inh

        # Prompt encoder & initial fixation from prompt alone (no coarse visual glimpse)
        self.prompt_proj = nn.Linear(d_model, d_model)
        self.prompt_to_h0 = nn.Sequential(nn.Linear(d_model, h_dim), nn.Tanh())
        self.init_center_head = nn.Linear(num_exc, 2)

        # Lightweight E/I recurrent saccade controller
        in_dim = d_model + 3  # [fov_tok, prev_x, prev_y, step_frac]
        self.in_to_e = nn.Linear(in_dim, num_exc)
        self.in_to_i = nn.Linear(in_dim, num_inh)
        self.w_ee = nn.Parameter(torch.randn(num_exc, num_exc) * 0.05)
        self.w_ie = nn.Parameter(torch.randn(num_inh, num_exc) * 0.05)
        self.w_ei = nn.Parameter(torch.randn(num_exc, num_inh) * 0.05)
        self.w_ii = nn.Parameter(torch.randn(num_inh, num_inh) * 0.05)

        self.delta_mean = nn.Linear(num_exc, 2)
        self.delta_log_std = nn.Linear(num_exc, 2)
        self.max_step_delta = 0.40

        # Foveal token projection (takes sampled patch summary + (x, y))
        self.fov_proj = nn.Sequential(
            nn.Linear(3 + 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # Compact backbone & task head
        self.backbone = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, batch_first=True),
            num_layers=2,
        )
        self.head = nn.Linear(d_model, vocab_size)
        # Auxiliary decoder used in Stage 1 warmup to ground foveal tokens
        self.aux_patch_recon = nn.Linear(d_model, 3)

    def wiring_penalty(self) -> torch.Tensor:
        return (
            F.softplus(self.w_ee).mean()
            + F.softplus(self.w_ie).mean()
            + F.softplus(self.w_ei).mean()
            + F.softplus(self.w_ii).mean()
        )

    def _sample_fovea(self, image: torch.Tensor, center: torch.Tensor, radius: float = 0.25) -> torch.Tensor:
        """
        Differentiable local sample around `center` (B, 2) in [-1, 1] -> fov_tok (B, d_model).
        Uses a 3x3 local grid around `center` for a minimal runnable example.
        """
        B = image.shape[0]
        offs = torch.linspace(-radius, radius, 3, device=image.device, dtype=image.dtype)
        gy, gx = torch.meshgrid(offs, offs, indexing="ij")
        rel = torch.stack([gx, gy], dim=-1).reshape(1, 9, 2)  # (1, 9, 2)
        coords = (center.unsqueeze(1) + rel).clamp(-1.0, 1.0).view(B, 3, 3, 2)
        sampled = F.grid_sample(image, coords, mode="bilinear", padding_mode="border", align_corners=True)
        pooled = sampled.mean(dim=(-2, -1))  # (B, 3)
        return self.fov_proj(torch.cat([pooled, center], dim=-1))

    def _ei_step(
        self,
        h: torch.Tensor,
        prev_center: torch.Tensor,
        fov_tok: torch.Tensor,
        step_idx: int,
        num_steps: int,
        stochastic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = prev_center.shape[0]
        h_e = F.relu(h[:, : self.num_exc])
        h_i = F.relu(h[:, self.num_exc :])

        step_frac = torch.full((B, 1), step_idx / max(1, num_steps - 1), device=h.device, dtype=h.dtype)
        x_in = torch.cat([fov_tok, prev_center, step_frac], dim=-1)

        rec_e = h_e @ (F.softplus(self.w_ee) / math.sqrt(self.num_exc)).t() - h_i @ (
            F.softplus(self.w_ei) / math.sqrt(self.num_inh)
        ).t()
        rec_i = h_e @ (F.softplus(self.w_ie) / math.sqrt(self.num_exc)).t() - h_i @ (
            F.softplus(self.w_ii) / math.sqrt(self.num_inh)
        ).t()

        next_e = F.relu(0.65 * h_e + 0.35 * (self.in_to_e(x_in) + rec_e))
        next_i = F.relu(0.65 * h_i + 0.35 * (self.in_to_i(x_in) + rec_i))
        h_next = torch.cat([next_e, next_i], dim=-1)

        mean_raw = self.delta_mean(next_e)
        log_std = self.delta_log_std(next_e).clamp(-3.0, 0.3)
        std = torch.exp(log_std)

        if stochastic:
            eps = torch.randn_like(mean_raw)
            u = mean_raw + std * eps
            th = torch.tanh(u)
            lp = -0.5 * (((u - mean_raw) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
            lp = (lp - torch.log((1.0 - th * th).clamp(min=1e-6))).sum(dim=-1)
            ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)
            delta = self.max_step_delta * th
        else:
            delta = self.max_step_delta * torch.tanh(mean_raw)
            lp = torch.zeros(B, device=h.device, dtype=h.dtype)
            ent = torch.zeros(B, device=h.device, dtype=h.dtype)

        next_center = (prev_center + delta).clamp(-1.0, 1.0)
        return h_next, next_center, lp, ent

    def forward(
        self,
        image: torch.Tensor,       # (B, 3, H, W)
        prompt_emb: torch.Tensor,  # (B, d_model)
        num_saccades: int = 4,
        stochastic: bool = False,
        radius: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        p_tok = self.prompt_proj(prompt_emb).unsqueeze(1)  # (B, 1, d_model)
        h = self.prompt_to_h0(prompt_emb)
        center = 0.75 * torch.tanh(self.init_center_head(F.relu(h[:, : self.num_exc])))

        fov_tokens = []
        centers = []
        log_probs = []
        entropies = []

        for t in range(num_saccades):
            tok = self._sample_fovea(image, center, radius=radius)
            fov_tokens.append(tok)
            centers.append(center)
            if t < num_saccades - 1:
                h, center, lp, ent = self._ei_step(h, center, tok, t, num_saccades, stochastic)
                log_probs.append(lp)
                entropies.append(ent)

        fov_seq = torch.stack(fov_tokens, dim=1)       # (B, K, d_model)
        centers_seq = torch.stack(centers, dim=1)      # (B, K, 2)
        seq = torch.cat([p_tok, fov_seq], dim=1)       # (B, 1 + K, d_model)
        hidden = self.backbone(seq)
        logits = self.head(hidden[:, 0, :])            # (B, vocab_size) pooled from prompt/summary slot

        return {
            "logits": logits,
            "centers": centers_seq,
            "fov_seq": fov_seq,
            "log_prob": torch.stack(log_probs, dim=1).sum(dim=1) if log_probs else torch.zeros(image.shape[0], device=image.device),
            "entropy": torch.stack(entropies, dim=1).mean(dim=1) if entropies else torch.zeros(image.shape[0], device=image.device),
        }


def set_stage_grad_mode(model: MinimalSaccadicVLM, stage: str) -> None:
    freeze_backbone = stage == "warmup"
    for p in model.backbone.parameters():
        p.requires_grad = not freeze_backbone
    for p in model.head.parameters():
        p.requires_grad = not freeze_backbone


def train_loop(model: MinimalSaccadicVLM, dataset_batches: list[dict[str, torch.Tensor]], device: torch.device):
    model.to(device)

    # Separate parameter groups: higher LR for saccade/fovea modules, lower LR for backbone
    backbone_params = list(model.backbone.parameters()) + list(model.head.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    front_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": front_params, "lr": 3e-4, "weight_decay": 1e-4},
            {"params": backbone_params, "lr": 5e-5, "weight_decay": 1e-4},
        ]
    )

    total_steps = 30
    group_size = 4  # G rollouts per item in VPO stage

    for step in range(total_steps):
        progress = step / max(1, total_steps - 1)

        if progress < 0.30:
            stage = "warmup"
            num_saccades = 3
            difficulty_noise = 0.05
        elif progress < 0.70:
            stage = "self_distill"
            num_saccades = 4
            difficulty_noise = 0.05 + 0.25 * ((progress - 0.30) / 0.40)
        else:
            stage = "vpo"
            num_saccades = 4
            difficulty_noise = 0.30

        set_stage_grad_mode(model, stage)
        batch = dataset_batches[step % len(dataset_batches)]

        # Curriculum difficulty: add mild visual noise as curriculum advances
        img = (batch["image"].to(device) + difficulty_noise * torch.randn_like(batch["image"], device=device)).clamp(-1.0, 1.0)
        prompt_emb = batch["prompt_emb"].to(device)
        targets = batch["target"].to(device)           # (B,)
        target_xy = batch["target_xy"].to(device)     # (B, 2) rough target region in [-1, 1]

        optimizer.zero_grad()

        if stage == "warmup":
            out = model(img, prompt_emb, num_saccades=num_saccades, stochastic=False, radius=0.30)
            # Ground foveal tokens on local sampled RGB mean + nudge initial/final fixation toward target_xy
            gt_rgb = F.grid_sample(img, out["centers"][:, :1, :].view(-1, 1, 1, 2), mode="bilinear", padding_mode="border", align_corners=True).view(-1, 3)
            recon_loss = F.mse_loss(model.aux_patch_recon(out["fov_seq"][:, 0, :]), gt_rgb)
            coord_loss = F.smooth_l1_loss(out["centers"][:, -1, :], target_xy)
            loss = recon_loss + 0.5 * coord_loss + 1e-3 * model.wiring_penalty()

        elif stage == "self_distill":
            student_out = model(img, prompt_emb, num_saccades=num_saccades, stochastic=False, radius=0.25)
            # Stronger self-teacher pass: more fixations + wider radius
            with torch.no_grad():
                teacher_out = model(img, prompt_emb, num_saccades=num_saccades + 2, stochastic=False, radius=0.40)

            task_loss = F.cross_entropy(student_out["logits"], targets)
            kd_loss = F.kl_div(
                F.log_softmax(student_out["logits"] / 2.0, dim=-1),
                F.softmax(teacher_out["logits"] / 2.0, dim=-1),
                reduction="batchmean",
            ) * 4.0
            # Softly distill scanpath toward teacher's final focus
            path_kd = F.smooth_l1_loss(student_out["centers"][:, -1, :], teacher_out["centers"][:, -1, :])
            loss = task_loss + 0.5 * kd_loss + 0.25 * path_kd + 1e-3 * model.wiring_penalty()

        else:  # stage == "vpo"
            B = img.shape[0]
            # Expand batch by `group_size` rollouts: (B * G, ...)
            img_g = img.repeat_interleave(group_size, dim=0)
            prompt_g = prompt_emb.repeat_interleave(group_size, dim=0)
            targets_g = targets.repeat_interleave(group_size, dim=0)
            target_xy_g = target_xy.repeat_interleave(group_size, dim=0)

            out_g = model(img_g, prompt_g, num_saccades=num_saccades, stochastic=True, radius=0.25)

            with torch.no_grad():
                probs = F.softmax(out_g["logits"], dim=-1)
                acc_r = probs.gather(1, targets_g.unsqueeze(1)).squeeze(1)
                # Proximity reward to target region (clamped in [0, 1])
                dist = torch.linalg.norm(out_g["centers"] - target_xy_g.unsqueeze(1), dim=-1).min(dim=-1).values
                hit_r = (1.0 - (dist / 1.5).clamp(0.0, 1.0))
                # Step-length efficiency penalty (penalize excessive total jump distance)
                step_jumps = torch.linalg.norm(out_g["centers"][:, 1:, :] - out_g["centers"][:, :-1, :], dim=-1).sum(dim=-1)
                eff_r = -0.15 * step_jumps

                reward_vecs = torch.stack([acc_r, hit_r, eff_r], dim=-1).view(B, group_size, 3)
                adv_bg = torch.stack(
                    [compute_vpo_group_advantages(reward_vecs[b], num_dirs=24, dir_alpha=1.0) for b in range(B)],
                    dim=0,
                ).reshape(B * group_size)

            ce_loss = F.cross_entropy(out_g["logits"], targets_g)
            # Policy gradient on saccade log_prob + mild entropy & wiring regularization
            pg_loss = -(adv_bg.detach() * out_g["log_prob"]).mean()
            loss = ce_loss + pg_loss - 1e-2 * out_g["entropy"].mean() + 1e-3 * model.wiring_penalty()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 5 == 0 or step == total_steps - 1:
            print(f"step={step:02d} stage={stage:12s} loss={loss.item():.4f}")
