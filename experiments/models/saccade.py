
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptSaccadePolicyHead(nn.Module):
    """
    Generates sequential visual fixations c_t in [-1, 1]^2 (x, y) without a coarse glimpse.
    Seeded from prompt context `prompt_emb` and updated autoregressively with each
    foveal token `fov_token` returned by FovealMCConvEncoder.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 128,
        max_step_delta: float = 0.45,   # max displacement per saccade in [-1, 1] coords
        init_pos_scale: float = 0.75,   # allows prompt to place initial fixation broadly
        min_log_std: float = -3.0,
        max_log_std: float = 0.5,
    ):
        super().__init__()
        self.max_step_delta = max_step_delta
        self.init_pos_scale = init_pos_scale
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

        # Map prompt context -> initial GRU hidden state & initial fixation c_0
        self.prompt_to_h0 = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.init_center_head = nn.Linear(hidden_dim, 2)

        # Step update: receives [foveal_token, current_center (2), step_frac (1)]
        self.step_cell = nn.GRUCell(d_model + 3, hidden_dim)

        # Outputs bounded delta mean (and optional log_std for RL exploration)
        self.delta_mean_head = nn.Linear(hidden_dim, 2)
        self.delta_log_std_head = nn.Linear(hidden_dim, 2)

    def initial_fixation(self, prompt_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        prompt_emb: (B, d_model) pooled or summary representation of the text prompt.
        Returns:
          h: (B, hidden_dim)
          c0: (B, 2) in [-1, 1]
        """
        h = torch.tanh(self.prompt_to_h0(prompt_emb))
        c0 = self.init_pos_scale * torch.tanh(self.init_center_head(h))
        return h, c0

    def next_fixation(
        self,
        h: torch.Tensor,
        prev_center: torch.Tensor,
        fov_token: torch.Tensor,
        step_idx: int,
        num_steps: int,
        stochastic: bool = False,
        temp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """
        Given previous hidden state `h`, `prev_center` (B, 2), and newly sampled `fov_token` (B, d_model),
        compute next fixation `next_center` (B, 2) in [-1, 1].
        """
        B = prev_center.shape[0]
        step_frac = torch.full(
            (B, 1),
            float(step_idx) / max(1, num_steps - 1),
            device=prev_center.device,
            dtype=prev_center.dtype,
        )
        cell_in = torch.cat([fov_token, prev_center, step_frac], dim=-1)
        h_next = self.step_cell(cell_in, h)

        raw_mean = self.delta_mean_head(h_next)
        log_std = self.delta_log_std_head(h_next).clamp(self.min_log_std, self.max_log_std)
        std = torch.exp(log_std) * temp

        if stochastic:
            eps = torch.randn_like(raw_mean)
            pre_tanh = raw_mean + std * eps
            # Exact log-prob under Tanh(Normal(raw_mean, std))
            tanh_val = torch.tanh(pre_tanh)
            gaussian_lp = -0.5 * (
                ((pre_tanh - raw_mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
            )
            # Jacobian log |d(tanh(u))/du| = log(1 - tanh(u)^2)
            log_det = torch.log((1.0 - tanh_val * tanh_val).clamp(min=1e-6))
            log_prob = (gaussian_lp - log_det).sum(dim=-1)  # (B,)
            # Entropy proxy of underlying Gaussian (useful for exploration bonus)
            entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)  # (B,)
            delta = self.max_step_delta * tanh_val
        else:
            delta = self.max_step_delta * torch.tanh(raw_mean)
            log_prob = torch.zeros(B, device=prev_center.device, dtype=prev_center.dtype)
            entropy = torch.zeros(B, device=prev_center.device, dtype=prev_center.dtype)

        next_center = (prev_center + delta).clamp(-1.0, 1.0)
        return {
            "h": h_next,
            "center": next_center,
            "delta": delta,
            "log_prob": log_prob,
            "entropy": entropy,
        }

def run_saccade_rollout(
    image: torch.Tensor,            # (B, C, H, W)
    prompt_emb: torch.Tensor,        # (B, d_model)
    foveal_encoder: nn.Module,       # FovealMCConvEncoder(..., out_dim=d_model)
    policy_head: PromptSaccadePolicyHead,
    num_saccades: int = 6,
    stochastic: bool = False,
    teacher_centers: torch.Tensor | None = None,  # optional (B, num_saccades, 2) for Stage B
    teacher_mix: float = 0.0,                       # prob of feeding teacher center at step t
) -> dict[str, torch.Tensor]:
    B = image.shape[0]
    h, curr_center = policy_head.initial_fixation(prompt_emb)

    centers_list = []
    tokens_list = []
    log_probs = []
    entropies = []

    for t in range(num_saccades):
        # Optionally blend teacher coordinate during imitation / scheduled sampling
        if teacher_centers is not None and teacher_mix > 0.0:
            use_teacher = (torch.rand(B, 1, device=image.device) < teacher_mix).to(curr_center.dtype)
            active_center = use_teacher * teacher_centers[:, t, :] + (1.0 - use_teacher) * curr_center
        else:
            active_center = curr_center

        # Sample 1 fixation at a time: (B, 1, 2) -> fov_tok: (B, 1, d_model)
        fov_tok = foveal_encoder(image, active_center.unsqueeze(1))
        fov_vec = fov_tok.squeeze(1)

        centers_list.append(active_center)
        tokens_list.append(fov_vec)

        # Generate next fixation after step t (skip extra step after final fixation)
        if t < num_saccades - 1:
            out = policy_head.next_fixation(
                h=h,
                prev_center=active_center,
                fov_token=fov_vec,
                step_idx=t,
                num_steps=num_saccades,
                stochastic=stochastic,
            )
            h = out["h"]
            curr_center = out["center"]
            log_probs.append(out["log_prob"])
            entropies.append(out["entropy"])

    return {
        "centers": torch.stack(centers_list, dim=1),                    # (B, K, 2)
        "tokens": torch.stack(tokens_list, dim=1),                      # (B, K, d_model)
        "log_prob": torch.stack(log_probs, dim=1).sum(dim=1) if log_probs else torch.zeros(B, device=image.device),
        "entropy": torch.stack(entropies, dim=1).mean(dim=1) if entropies else torch.zeros(B, device=image.device),
    }
