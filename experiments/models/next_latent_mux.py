"""
Modular NextLat head for MuxLM - simplified version without MICrONS cortical geometry.
Based on NextLatSimplicialHead from next_latent.py (J. Teoh 2025, Dehghani 2026).

Usage:
    from next_latent_mux import NextLatCfg, NextLatMuxHead, make_nextlat_head
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


def _spectral_norm_power(D: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Solver-free estimate of the largest singular value (power iteration).
    Avoids hipsolver handle allocation (HIPSOLVER_STATUS_ALLOC_FAILED) that
    torch.linalg.matrix_norm(ord=2) triggers on ROCm."""
    v = D.new_zeros(D.size(1))
    v[0] = 1.0
    for _ in range(iters):
        u = D @ v
        n = u.norm()
        if n < 1e-12:
            return u.new_zeros(())
        v = u / n
    return (D @ v).norm()


@dataclass
class NextLatCfg:
    enabled: bool = False
    weight: float = 0.1           # coefficient on auxiliary loss
    k_latent: int = 64            # cortical latent dimension
    mux_width: int = 4            # number of superposed tokens per MUX latent
    dt: float = 0.15              # SDE timestep
    eprop_lr: float = 2e-4        # e-prop learning rate
    kl_weight: float = 0.5        # KL vs trajectory loss balance
    halt_threshold: float = 0.02  # relative velocity threshold for halting
    inject: bool = False          # fold NextLat draft into the latent feedback token


class NextLatMuxHead(nn.Module):
    """
    Simplified NextLat head without cortical geometry requirements.
    
    Core dynamics: drift-diffusion SDE on a learned latent manifold
        dz/dt = -grad_U(z) @ D + encode(h, x)
    
    Training: predicts h_{r+1} from h_r conditioned on latent embedding x,
    with multi-slot KL distillation and online e-prop updates to D.
    
    Inference: halts when relative cortical velocity drops below threshold.
    """
    
    def __init__(
        self,
        d_model: int,
        k_latent: int = 64,
        mux_width: int = 4,
        dt: float = 0.15,
        eprop_lr: float = 2e-4,
        kl_weight: float = 0.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.k_latent = k_latent
        self.mux_width = mux_width
        self.dt = dt
        self.eprop_lr = eprop_lr
        self.kl_weight = kl_weight
        
        # Encoder: maps (h_r, latent_emb) -> cortical coordinates
        self.encoder = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, k_latent),
        )
        
        # Drift matrix D (learned, starts as scaled identity + noise for symmetry)
        D_init = 0.1 * torch.eye(k_latent) + 0.01 * torch.randn(k_latent, k_latent)
        D_init = 0.5 * (D_init + D_init.T)  # symmetrize
        self.register_buffer("D", D_init)
        
        # Gradient of potential U (learned nonlinear potential landscape)
        self.grad_U = nn.Sequential(
            nn.Linear(k_latent, k_latent),
            nn.Tanh(),
            nn.Linear(k_latent, k_latent, bias=False),
        )
        
        # Readout: cortical latent -> hidden state
        self.readout = nn.Linear(k_latent, d_model)
        
        # Slot demultiplexer: unpacks predicted h_hat into W subword slots
        self.slot_demux = nn.Linear(d_model, mux_width * d_model, bias=False)
    
    def encode(self, h_r: torch.Tensor, latent_emb: torch.Tensor) -> torch.Tensor:
        """Encode (hidden state, latent embedding) -> cortical coordinates."""
        return self.encoder(torch.cat([h_r, latent_emb], dim=-1))
    
    def forward(
        self,
        h_loops: torch.Tensor,       # (B, R, d_model) states across R reasoning loops
        latent_embeds: torch.Tensor, # (B, d_model) global action OR (B, R, d_model) per-step latents
        lm_head: nn.Module,          # Shared Transformer unembedding head (d_model -> V)
        slot_weights: torch.Tensor = None,  # Optional (B, W) MUX superposition weights
        return_metrics: bool = False, # Return (loss, metrics_dict) instead of just loss
    ):
        """
        Train across loop iterations r = 0 .. R-2 with multi-slot demultiplexed KL
        and online e-prop updates on drift matrix D.
        
        Returns scalar loss, or (loss, metrics) if return_metrics=True.
        """
        B, R, d_model = h_loops.shape
        W = self.mux_width
        device = h_loops.device
        
        if R < 2:
            zero = torch.tensor(0.0, device=device)
            if return_metrics:
                return zero, {
                    "nextlat_pred_err": 0.0,
                    "nextlat_kl": 0.0,
                    "nextlat_D_norm": _spectral_norm_power(self.D).item(),
                }
            return zero
        
        if slot_weights is None:
            slot_weights = torch.full((B, W), 1.0 / W, device=device, dtype=torch.float32)
        else:
            slot_weights = slot_weights.float()
        
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_loops.float()
            act_f32 = latent_embeds.float()
            act_per_step = act_f32.dim() == 3
            if act_per_step:
                if act_f32.size(1) < R:
                    pad = act_f32[:, -1:].repeat(1, R - act_f32.size(1), 1)
                    act_f32 = torch.cat([act_f32, pad], dim=1)
                else:
                    act_f32 = act_f32[:, :R]
            
            z_r = torch.zeros(B, self.k_latent, device=device, dtype=torch.float32)
            elig_trace = torch.zeros(B, self.k_latent, self.k_latent, device=device, dtype=torch.float32)
            
            total_latent_loss = 0.0
            total_kl_loss = 0.0
            
            for r in range(R - 1):
                act_r = act_f32[:, r] if act_per_step else act_f32
                z_enc = self.encode(h_f32[:, r], act_r)
                g_z = self.grad_U(z_r)
                
                # Anisotropic drift step (clone: the e-prop update mutates self.D in-place;
                # detach() would still share the version counter)
                D_local = self.D.clone()
                z_next = z_r + self.dt * (-(g_z @ D_local.T) + z_enc)
                h_hat_next = self.readout(z_next)
                h_target = h_f32[:, r + 1].detach()
                
                # Latent state trajectory loss
                total_latent_loss = total_latent_loss + F.smooth_l1_loss(h_hat_next, h_target)
                
                # Multi-slot demultiplexed KL self-distillation
                pred_slots = self.slot_demux(h_hat_next).view(B, W, d_model)
                with torch.no_grad():
                    targ_slots = self.slot_demux(h_target).view(B, W, d_model)
                    targ_logits = lm_head(targ_slots.to(h_loops.dtype)).float()
                    targ_probs = F.softmax(targ_logits, dim=-1)
                
                pred_logits = lm_head(pred_slots.to(h_loops.dtype)).float()
                pred_log_probs = F.log_softmax(pred_logits, dim=-1)
                
                slot_kl = F.kl_div(pred_log_probs, targ_probs, reduction="none").sum(dim=-1)
                weighted_kl = (slot_kl * slot_weights).sum(dim=-1).mean()
                total_kl_loss = total_kl_loss + weighted_kl
                
                # Online e-prop update for drift matrix D
                with torch.no_grad():
                    decay = 1.0 - self.dt * torch.diagonal(self.D).unsqueeze(0).unsqueeze(-1)
                    elig_trace = decay.clamp(0.0, 0.99) * elig_trace - self.dt * g_z.unsqueeze(1)
                    
                    prob_diff = (F.softmax(pred_logits, dim=-1) - targ_probs) * slot_weights.unsqueeze(-1)
                    slot_h_err = (prob_diff @ lm_head.weight.float()).reshape(B, W * d_model)
                    demux_vocab_err = slot_h_err @ self.slot_demux.weight.float()
                    
                    h_err = ((h_hat_next - h_target) + self.kl_weight * demux_vocab_err) / B
                    L_signal = h_err @ self.readout.weight
                    
                    delta_D = -self.eprop_lr * torch.einsum("bi,bij->ij", L_signal, elig_trace)
                    self.D.add_(0.5 * (delta_D + delta_D.T))
                    
                    # Spectral norm clipping to prevent drift instability
                    spec_norm = _spectral_norm_power(self.D)
                    if spec_norm > 1.2:
                        self.D.mul_(1.2 / spec_norm)
                
                z_r = z_next.detach()
                elig_trace = elig_trace.detach()
        
        loss = (total_latent_loss + self.kl_weight * total_kl_loss) / (R - 1)
        
        if return_metrics:
            metrics = {
                "nextlat_pred_err": (total_latent_loss / (R - 1)).item(),  # pure prediction error
                "nextlat_kl": (total_kl_loss / (R - 1)).item(),            # slot KL distillation
                "nextlat_D_norm": _spectral_norm_power(self.D).item(),  # drift stability
            }
            return loss, metrics
        return loss
    
    def predict_next(
        self,
        h_r: torch.Tensor,          # (B, d_model) current loop hidden state
        latent_emb: torch.Tensor,   # (B, d_model) latent feedback token
        z_r: torch.Tensor = None,   # (B, k_latent) previous cortical state
    ):
        """One drift-diffusion step; returns (z_next, h_hat_next)."""
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_r.float()
            act_f32 = latent_emb.float()
            if z_r is None:
                z_prev = torch.zeros(h_f32.shape[0], self.k_latent, device=h_r.device, dtype=torch.float32)
            else:
                z_prev = z_r.float()

            z_enc = self.encode(h_f32, act_f32)
            g_z = self.grad_U(z_prev)
            D_local = self.D.clone()
            z_next = z_prev + self.dt * (-(g_z @ D_local.T) + z_enc)
            h_hat_next = self.readout(z_next)

        return z_next, h_hat_next

    def step(
        self,
        h_r: torch.Tensor,
        latent_emb: torch.Tensor,
        z_r: torch.Tensor = None,
        halt_threshold: float = 0.02,
    ):
        """predict_next plus relative velocity / halt flag."""
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_r.float()
            if z_r is None:
                z_prev = torch.zeros(h_f32.shape[0], self.k_latent, device=h_r.device, dtype=torch.float32)
            else:
                z_prev = z_r.float()

        z_next, h_hat_next = self.predict_next(h_r, latent_emb, z_prev)
        rel_velocity = (z_next - z_prev).norm(dim=-1) / (
            self.dt * (z_prev.norm(dim=-1) + 1e-5)
        )
        should_halt = (rel_velocity < halt_threshold).all().item()
        return z_next, h_hat_next, rel_velocity, should_halt

    @torch.no_grad()
    def check_halt(
        self,
        h_r: torch.Tensor,          # (B, d_model) current loop hidden state
        latent_emb: torch.Tensor,   # (B, d_model) latent embedding
        z_r: torch.Tensor = None,   # (B, k_latent) previous state (None at r=0)
        halt_threshold: float = 0.02,
    ):
        """
        Inference-time halt detection via relative cortical velocity.
        
        Returns:
            z_next: (B, k_latent) updated cortical state
            rel_velocity: (B,) relative velocity per sample
            should_halt: bool, True if all samples below threshold
        """
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_r.float()
            act_f32 = latent_emb.float()
            
            if z_r is None:
                z_r = torch.zeros(h_f32.shape[0], self.k_latent, device=h_r.device, dtype=torch.float32)
            
            z_enc = self.encode(h_f32, act_f32)
            g_z = self.grad_U(z_r)
            z_next = z_r + self.dt * (-(g_z @ self.D.T) + z_enc)  # no_grad here
            
            # Relative cortical velocity ||dz/dt|| / ||z||
            rel_velocity = torch.linalg.norm(z_next - z_r, dim=-1) / (
                self.dt * (torch.linalg.norm(z_r, dim=-1) + 1e-5)
            )
            should_halt = (rel_velocity < halt_threshold).all().item()
        
        return z_next, rel_velocity, should_halt


def make_nextlat_head(d_model: int, cfg: NextLatCfg) -> NextLatMuxHead | None:
    """Factory function to create NextLat head from config."""
    if not cfg.enabled:
        return None
    return NextLatMuxHead(
        d_model=d_model,
        k_latent=cfg.k_latent,
        mux_width=cfg.mux_width,
        dt=cfg.dt,
        eprop_lr=cfg.eprop_lr,
        kl_weight=cfg.kl_weight,
    )
