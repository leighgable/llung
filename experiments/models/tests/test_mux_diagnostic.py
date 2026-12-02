"""Tests for mux_diagnostic module."""

import pytest
import torch
import sys
sys.path.insert(0, '/home/leigh/Code/llung/experiments/models')

from mux_diagnostic import (
    norm_ratios, norm_ratios_per_sample,
    cosine_similarities, cosine_similarities_per_sample,
    effective_rank, singular_values, to_csv_row,
    MuxDiagnostic
)


class TestNormRatios:
    def test_shape(self):
        latents = torch.randn(4, 6, 64)
        result = norm_ratios(latents)
        assert result.shape == (5,), f"expected (K-1,), got {result.shape}"
    
    def test_per_sample_shape(self):
        latents = torch.randn(4, 6, 64)
        result = norm_ratios_per_sample(latents)
        assert result.shape == (4, 5), f"expected (B, K-1), got {result.shape}"
    
    def test_constant_norm(self):
        # All vectors same norm -> ratios should be ~1
        latents = torch.randn(4, 6, 64)
        latents = latents / latents.norm(dim=-1, keepdim=True)  # normalize
        result = norm_ratios(latents)
        assert torch.allclose(result, torch.ones(5), atol=1e-5)
    
    def test_growing_norm(self):
        # Each step 2x the previous -> ratios should be ~2
        latents = torch.randn(4, 6, 64)
        for k in range(6):
            latents[:, k] *= (2 ** k)
        result = norm_ratios(latents)
        assert torch.allclose(result, torch.full((5,), 2.0), atol=0.1)


class TestCosineSimilarities:
    def test_shape(self):
        latents = torch.randn(4, 6, 64)
        result = cosine_similarities(latents)
        assert result.shape == (5,)
    
    def test_per_sample_shape(self):
        latents = torch.randn(4, 6, 64)
        result = cosine_similarities_per_sample(latents)
        assert result.shape == (4, 5)
    
    def test_identical_vectors(self):
        # Same vector repeated -> cosine should be 1
        v = torch.randn(4, 1, 64)
        latents = v.expand(4, 6, 64).clone()
        result = cosine_similarities(latents)
        assert torch.allclose(result, torch.ones(5), atol=1e-5)
    
    def test_orthogonal_vectors(self):
        # Orthogonal consecutive vectors -> cosine should be ~0
        # Use first 6 basis vectors
        latents = torch.zeros(1, 6, 64)
        for k in range(6):
            latents[0, k, k] = 1.0
        result = cosine_similarities(latents)
        assert torch.allclose(result, torch.zeros(5), atol=1e-5)


class TestEffectiveRank:
    def test_normalized_range(self):
        latents = torch.randn(4, 6, 64)
        result = effective_rank(latents, normalize=True)
        assert 0 <= result <= 1, f"normalized rank {result} not in [0,1]"
    
    def test_raw_vs_normalized(self):
        latents = torch.randn(4, 6, 64)
        raw = effective_rank(latents, normalize=False)
        norm = effective_rank(latents, normalize=True)
        B, K, D = latents.shape
        assert abs(norm - raw / min(B * K, D)) < 1e-5
    
    def test_rank_one_matrix(self):
        # All rows identical -> rank 1
        v = torch.randn(1, 1, 64)
        latents = v.expand(4, 6, 64).clone()
        result = effective_rank(latents, normalize=False)
        assert result < 1.5, f"rank-1 matrix has effective rank {result}"
    
    def test_full_rank_approx(self):
        # Random matrix should have high effective rank
        torch.manual_seed(42)
        latents = torch.randn(4, 6, 64)
        result = effective_rank(latents, normalize=True)
        assert result > 0.8, f"random matrix has low rank {result}"


class TestSingularValues:
    def test_shape(self):
        latents = torch.randn(4, 6, 64)
        result = singular_values(latents)
        assert result.shape[0] == min(4 * 6, 64)
    
    def test_top_k(self):
        latents = torch.randn(4, 6, 64)
        result = singular_values(latents, top_k=5)
        assert result.shape == (5,)
    
    def test_normalized(self):
        latents = torch.randn(4, 6, 64)
        result = singular_values(latents)
        assert abs(result[0].item() - 1.0) < 1e-5, "largest SV should be 1"
        assert (result <= 1.0 + 1e-5).all(), "all SVs should be <= 1"


class TestToCsvRow:
    def test_keys(self):
        metrics = {
            'norm_ratios': torch.tensor([1.0, 1.1, 0.9]),
            'cosine_sims': torch.tensor([0.5, 0.6, 0.7]),
            'effective_rank': 0.85,
            'K': 4
        }
        result = to_csv_row(metrics)
        expected_keys = {
            'diag_norm_ratio_mean', 'diag_norm_ratio_min', 'diag_norm_ratio_max',
            'diag_cosine_sim_mean', 'diag_cosine_sim_min', 'diag_cosine_sim_max',
            'diag_effective_rank', 'diag_K'
        }
        assert set(result.keys()) == expected_keys
    
    def test_prefix(self):
        metrics = {
            'norm_ratios': torch.tensor([1.0]),
            'cosine_sims': torch.tensor([0.5]),
            'effective_rank': 0.85,
            'K': 4
        }
        result = to_csv_row(metrics, prefix="val_")
        assert all(k.startswith("val_") for k in result.keys())
    
    def test_k1_empty_tensors(self):
        """K=1 means no transitions -> empty norm_ratios/cosine_sims."""
        import math
        metrics = {
            'norm_ratios': torch.tensor([]),  # empty
            'cosine_sims': torch.tensor([]),  # empty
            'effective_rank': 0.99,
            'K': 1
        }
        result = to_csv_row(metrics)
        assert math.isnan(result['diag_norm_ratio_mean'])
        assert math.isnan(result['diag_cosine_sim_mean'])
        assert result['diag_K'] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
