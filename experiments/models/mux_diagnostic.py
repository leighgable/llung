"""core/mux_diagnostic.py -- diagnostics for multiplexed latent reasoning.

Reusable metrics for analyzing latent dynamics in MUX models:
  - Activation norm ratio: ||h_{t+1}|| / ||h_t|| per latent step
  - Step-to-step cosine similarity: cos(h_t, h_{t+1})
  - Effective rank: singular value distribution of the latent matrix [B, K, D]

Usage:
    from mux_diagnostic import MuxDiagnostic
    
    diag = MuxDiagnostic(model)
    metrics = diag.compute(batch)  # dict with norm_ratios, cos_sims, etc.
    
    # Or standalone functions on any [B, K, D] latent tensor:
    ratios = norm_ratios(latents)       # [K-1] mean ratios per transition
    sims = cosine_similarities(latents) # [K-1] mean cosine per transition
    rank = effective_rank(latents)      # scalar effective rank
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from transformer import LatentLM


# ---- Standalone metric functions (work on any [B, K, D] tensor) ---------- #

def norm_ratios(latents: torch.Tensor) -> torch.Tensor:
    """Compute ||h_{t+1}|| / ||h_t|| for consecutive latent steps.
    
    Args:
        latents: [B, K, D] tensor of latent embeddings
        
    Returns:
        [K-1] tensor of mean norm ratios per step transition
    """
    norms = latents.norm(dim=-1)  # [B, K]
    ratios = norms[:, 1:] / norms[:, :-1].clamp(min=1e-8)  # [B, K-1]
    return ratios.mean(dim=0)  # [K-1]


def norm_ratios_per_sample(latents: torch.Tensor) -> torch.Tensor:
    """Per-sample norm ratios (not averaged over batch).
    
    Returns: [B, K-1] tensor
    """
    norms = latents.norm(dim=-1)
    return norms[:, 1:] / norms[:, :-1].clamp(min=1e-8)


def cosine_similarities(latents: torch.Tensor) -> torch.Tensor:
    """Compute cos(h_t, h_{t+1}) for consecutive latent steps.
    
    Args:
        latents: [B, K, D] tensor of latent embeddings
        
    Returns:
        [K-1] tensor of mean cosine similarities per step transition
    """
    h_t = latents[:, :-1]   # [B, K-1, D]
    h_tp1 = latents[:, 1:]  # [B, K-1, D]
    sims = F.cosine_similarity(h_t, h_tp1, dim=-1)  # [B, K-1]
    return sims.mean(dim=0)  # [K-1]


def cosine_similarities_per_sample(latents: torch.Tensor) -> torch.Tensor:
    """Per-sample cosine similarities (not averaged over batch).
    
    Returns: [B, K-1] tensor
    """
    return F.cosine_similarity(latents[:, :-1], latents[:, 1:], dim=-1)


def effective_rank(latents: torch.Tensor, normalize: bool = True) -> float:
    """Compute effective rank of the latent matrix via singular values.
    
    Uses the entropy-based effective rank:
        erank = exp(-sum(p_i * log(p_i)))
    where p_i = sigma_i / sum(sigma_j) is the normalized singular value.
    
    Args:
        latents: [B, K, D] tensor of latent embeddings
        normalize: if True, divide by min(B*K, D) to get 0-1 scale
        
    Returns:
        Effective rank (scalar)
    """
    B, K, D = latents.shape
    X = latents.reshape(B * K, D).float()
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    p = S / S.sum().clamp(min=1e-8)
    entropy = -(p * p.clamp(min=1e-12).log()).sum()
    erank = entropy.exp().item()
    
    if normalize:
        return erank / min(B * K, D)
    return erank


def singular_values(latents: torch.Tensor, top_k: Optional[int] = None) -> torch.Tensor:
    """Get singular values of the latent matrix.
    
    Args:
        latents: [B, K, D] tensor of latent embeddings
        top_k: if set, return only top k singular values
        
    Returns:
        Tensor of singular values (normalized by largest)
    """
    B, K, D = latents.shape
    X = latents.reshape(B * K, D).float()
    _, S, _ = torch.linalg.svd(X, full_matrices=False)
    S = S / S[0].clamp(min=1e-8)  # normalize by largest
    if top_k is not None:
        S = S[:top_k]
    return S


# ---- Class interface (wraps model + batch handling) ---------------------- #

class MuxDiagnostic:
    """Diagnostic toolkit for multiplexed latent reasoning models.
    
    Collects latent states from a forward pass and computes metrics.
    Works with any model that has a `forward_continuous` method returning
    latents [B, K, D].
    """
    
    def __init__(self, model: "LatentLM", n_latents: Optional[int] = None):
        """
        Args:
            model: a LatentLM or MuxLM instance with forward_continuous
            n_latents: override model's n_latents for diagnostics
        """
        self.model = model
        self.n_latents = n_latents
    
    @torch.no_grad()
    def collect_latents(self, batch: Dict[str, torch.Tensor], 
                        return_sources: bool = False) -> Dict[str, torch.Tensor]:
        """Run forward pass and collect latent states.
        
        Args:
            batch: dict with 'q' (question ids) and 'answer' (answer ids)
            return_sources: if True, also return the hidden states that
                           built each latent (what to_latent was applied to)
        
        Returns:
            dict with 'latents' [B, K, D] and optionally 'sources' [B, K, D]
        """
        q_ids = batch['q']
        answer_ids = batch['answer']
        K = self.n_latents or getattr(self.model.cfg, 'n_latents', None)
        
        was_training = self.model.training
        self.model.eval()
        
        try:
            if return_sources:
                latents, _, _, sources = self.model.forward_continuous(
                    q_ids, answer_ids, n_latents=K, return_sources=True
                )
                return {'latents': latents, 'sources': sources}
            else:
                latents, _, _ = self.model.forward_continuous(
                    q_ids, answer_ids, n_latents=K
                )
                return {'latents': latents}
        finally:
            if was_training:
                self.model.train()
    
    @torch.no_grad()
    def compute(self, batch: Dict[str, torch.Tensor], 
                include_sources: bool = False,
                include_svd: bool = True,
                svd_top_k: int = 10) -> Dict[str, Any]:
        """Compute all diagnostic metrics for a batch.
        
        Args:
            batch: dict with 'q' and 'answer' tensors
            include_sources: also compute metrics on source hidden states
            include_svd: include singular value decomposition analysis
            svd_top_k: number of top singular values to include
            
        Returns:
            dict with:
              - norm_ratios: [K-1] mean ||h_{t+1}||/||h_t|| per transition
              - cosine_sims: [K-1] mean cos(h_t, h_{t+1}) per transition
              - norms: [K] mean ||h_t|| per step
              - effective_rank: scalar (normalized 0-1)
              - effective_rank_raw: scalar (unnormalized)
              - singular_values: [top_k] normalized singular values
              - K, B, D: dimensions
        """
        collected = self.collect_latents(batch, return_sources=include_sources)
        latents = collected['latents']
        B, K, D = latents.shape
        
        result: Dict[str, Any] = {
            'B': B,
            'K': K, 
            'D': D,
            'norms': latents.norm(dim=-1).mean(dim=0).cpu(),  # [K]
            'norm_ratios': norm_ratios(latents).cpu(),         # [K-1]
            'cosine_sims': cosine_similarities(latents).cpu(), # [K-1]
        }
        
        if include_svd:
            result['effective_rank'] = effective_rank(latents, normalize=True)
            result['effective_rank_raw'] = effective_rank(latents, normalize=False)
            result['singular_values'] = singular_values(latents, top_k=svd_top_k).cpu()
        
        if include_sources and 'sources' in collected:
            sources = collected['sources']
            result['source_norms'] = sources.norm(dim=-1).mean(dim=0).cpu()
            result['source_norm_ratios'] = norm_ratios(sources).cpu()
            result['source_cosine_sims'] = cosine_similarities(sources).cpu()
            if include_svd:
                result['source_effective_rank'] = effective_rank(sources, normalize=True)
        
        return result
    
    def summary(self, metrics: Dict[str, Any]) -> str:
        """Format metrics as a human-readable summary string."""
        lines = [
            f"MUX Diagnostics (B={metrics['B']}, K={metrics['K']}, D={metrics['D']})",
            "",
            "Per-step norms ||h_t||:",
            "  " + "  ".join(f"t{i}={v:.3f}" for i, v in enumerate(metrics['norms'].tolist())),
        ]
        # Handle K=1 (no transitions)
        nr = metrics['norm_ratios']
        cs = metrics['cosine_sims']
        if nr.numel() > 0:
            lines.extend([
                "",
                "Norm ratios ||h_{t+1}||/||h_t||:",
                "  " + "  ".join(f"{i}→{i+1}: {v:.3f}" for i, v in enumerate(nr.tolist())),
            ])
        if cs.numel() > 0:
            lines.extend([
                "",
                "Cosine similarities cos(h_t, h_{t+1}):",
                "  " + "  ".join(f"{i}→{i+1}: {v:.4f}" for i, v in enumerate(cs.tolist())),
            ])
        if nr.numel() == 0:
            lines.extend(["", "(K=1: no step transitions to measure)"])
        
        if 'effective_rank' in metrics:
            sv = metrics['singular_values'][:5].tolist()
            lines.extend([
                "",
                f"Effective rank: {metrics['effective_rank_raw']:.2f} "
                f"(normalized: {metrics['effective_rank']:.4f})",
                f"Top 5 singular values: [{', '.join(f'{v:.3f}' for v in sv)}]"
            ])
        
        if 'source_norms' in metrics:
            lines.extend([
                "",
                "Source hidden states (pre-projection):",
                f"  Effective rank: {metrics.get('source_effective_rank', 'N/A'):.4f}",
            ])
        
        return "\n".join(lines)


def to_csv_row(metrics: Dict[str, Any], prefix: str = "diag_") -> Dict[str, float]:
    """Convert diagnostics to flat dict suitable for metrics.csv logging.
    
    Returns scalars: mean/min/max norm ratio, cosine sim, effective rank.
    Handles K=1 (no transitions) gracefully by returning NaN for ratio/sim stats.
    """
    nr = metrics['norm_ratios']
    cs = metrics['cosine_sims']
    # Handle empty tensors (K=1 means no transitions)
    if nr.numel() == 0:
        nr_mean = nr_min = nr_max = float('nan')
    else:
        nr_mean, nr_min, nr_max = float(nr.mean()), float(nr.min()), float(nr.max())
    if cs.numel() == 0:
        cs_mean = cs_min = cs_max = float('nan')
    else:
        cs_mean, cs_min, cs_max = float(cs.mean()), float(cs.min()), float(cs.max())
    return {
        f"{prefix}norm_ratio_mean": nr_mean,
        f"{prefix}norm_ratio_min": nr_min,
        f"{prefix}norm_ratio_max": nr_max,
        f"{prefix}cosine_sim_mean": cs_mean,
        f"{prefix}cosine_sim_min": cs_min,
        f"{prefix}cosine_sim_max": cs_max,
        f"{prefix}effective_rank": metrics.get('effective_rank', 0.0),
        f"{prefix}K": float(metrics['K']),
    }
