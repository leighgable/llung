import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.spatial import Delaunay
from torch import nn

from engram import EngramZeroSlot

"""
    Based on "Next-Latent Prediction Transformers Learn Compact World Models" by
    J. Teoh, 2025.
    Cortical init based on Nima Dehghani, "Harnessing cortical geometry, wiring,
    and function as inductive biases for recurrent neural networks" June, 2026.
"""

# utility functions
#

def build_sttc_weighted_simplices(
    coords: np.ndarray,          # (N, 3) 3D MICrONS soma coordinates (µm)
    sttc_matrix: np.ndarray,     # (N, N) MICrONS pairwise STTC matrix
    max_edge_dist: float = 150.0,
    geom_floor: float = 0.05,    # Minimum baseline weight for spatial-only triangles
):
    """
    Constructs sparse oriented boundary incidence matrices B1 (N x E) and
    STTC-weighted B2 (E x T) where each 2-simplex (triangle) is weighted by
    the geometric mean of pairwise spike synchrony across its three edges.
    """
    n_nodes = coords.shape[0]

    # 1. 3D Delaunay triangulation -> canonical sorted tetrahedra
    tri = Delaunay(coords)
    tets = np.sort(tri.simplices, axis=1)

    # 2. Extract unique 2-simplices (triangles)
    faces = np.vstack([
        tets[:, [0, 1, 2]],
        tets[:, [0, 1, 3]],
        tets[:, [0, 2, 3]],
        tets[:, [1, 2, 3]],
    ])
    triangles = np.unique(faces, axis=0)  # (T_raw, 3), v0 < v1 < v2

    # 3. Extract the 3 edges of each triangle and filter by spatial cutoff
    e01 = triangles[:, [0, 1]]
    e02 = triangles[:, [0, 2]]
    e12 = triangles[:, [1, 2]]

    d01 = np.linalg.norm(coords[e01[:, 0]] - coords[e01[:, 1]], axis=1)
    d02 = np.linalg.norm(coords[e02[:, 0]] - coords[e02[:, 1]], axis=1)
    d12 = np.linalg.norm(coords[e12[:, 0]] - coords[e12[:, 1]], axis=1)
    valid_tri = (d01 <= max_edge_dist) & (d02 <= max_edge_dist) & (d12 <= max_edge_dist)

    triangles = triangles[valid_tri]
    e01, e02, e12 = e01[valid_tri], e02[valid_tri], e12[valid_tri]
    n_tris = triangles.shape[0]

    # 4. Compute triangle weights w_tau from MICrONS STTC matrix
    # Clip negative anti-correlations to 0 so geometric mean is well-defined
    sttc_pos = np.clip(sttc_matrix, 0.0, None)
    s01 = sttc_pos[e01[:, 0], e01[:, 1]]
    s02 = sttc_pos[e02[:, 0], e02[:, 1]]
    s12 = sttc_pos[e12[:, 0], e12[:, 1]]

    # Geometric mean of 3 edge synchronies + spatial baseline floor
    w_tri = np.cbrt(s01 * s02 * s12) + geom_floor
    # Normalize mean triangle weight to 1.0 so hodge_alpha scale stays invariant
    w_tri = w_tri / (np.mean(w_tri) + 1e-8)
    sqrt_w_tri = np.sqrt(w_tri)

    # 5. Collect unique 1-simplices (edges)
    all_edges = np.vstack([e01, e02, e12])
    edges, inverse_idx = np.unique(all_edges, axis=0, return_inverse=True)
    n_edges = edges.shape[0]

    e01_idx = inverse_idx[0:n_tris]
    e02_idx = inverse_idx[n_tris : 2 * n_tris]
    e12_idx = inverse_idx[2 * n_tris : 3 * n_tris]

    # 6. Build unweighted B1 (N x E)
    rows_B1 = np.concatenate([edges[:, 0], edges[:, 1]])
    cols_B1 = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
    vals_B1 = np.concatenate([-np.ones(n_edges), np.ones(n_edges)])
    B1_scipy = sp.coo_matrix((vals_B1, (rows_B1, cols_B1)), shape=(n_nodes, n_edges))

    # 7. Build STTC-weighted B2_w = B2 @ diag(sqrt(w_tri)) (E x T)
    rows_B2 = np.concatenate([e12_idx, e02_idx, e01_idx])
    cols_B2 = np.concatenate([np.arange(n_tris), np.arange(n_tris), np.arange(n_tris)])
    vals_B2 = np.concatenate([sqrt_w_tri, -sqrt_w_tri, sqrt_w_tri])
    B2_scipy = sp.coo_matrix((vals_B2, (rows_B2, cols_B2)), shape=(n_edges, n_tris))

    # Verify topological boundary condition still holds: B1 @ B2_w == 0
    assert np.abs((B1_scipy @ B2_scipy).data).max() < 1e-6, "Boundary check failed!"

    def to_torch_sparse(mat: sp.coo_matrix) -> torch.Tensor:
        indices = torch.tensor(np.vstack([mat.row, mat.col]), dtype=torch.long)
        values = torch.tensor(mat.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, size=mat.shape).coalesce()

    return to_torch_sparse(B1_scipy), to_torch_sparse(B2_scipy), w_tri

class NextLatSimplicialHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_nodes: int,
        k_latent: int,
        mux_width: int,            # W: number of superposed tokens per MUX latent
        B1: torch.Tensor,          # Sparse (N, E) node-to-edge incidence
        B2: torch.Tensor,          # Sparse (E, T) edge-to-triangle incidence
        microns_cov: torch.Tensor, # (N, N) MICrONS 'corr' or 'precision' matrix
        dt: float = 0.15,
        eprop_lr: float = 2e-4,
        kl_weight: float = 0.5,
        d_mem: int = 256,
    ):
        super().__init__()
        self.k_latent = k_latent
        self.mux_width = mux_width
        self.dt = dt
        self.eprop_lr = eprop_lr
        self.kl_weight = kl_weight
        self.eprop_on = True
        self.d_model = d_model

        self.register_buffer("B1", B1)
        self.register_buffer("B2", B2)

        # action-conditioned encoder: concat(h_t^(r), mux_embedding_t)
        self.encoder_in = nn.Linear(2 * d_model, n_nodes, bias=False)
        self.basis_psi = nn.Parameter(torch.randn(n_nodes, k_latent) * (n_nodes ** -0.5))
        self.hodge_alpha = nn.Parameter(torch.tensor(0.2))

        # initialize drift covariance D from MICrONS prior in float32
        with torch.no_grad():
            init_D = self.basis_psi.T @ microns_cov.float() @ self.basis_psi
            init_D = 0.5 * (init_D + init_D.T) + 0.1 * torch.eye(k_latent)
            eigvals = torch.linalg.eigvalsh(init_D)
            init_D = init_D / (eigvals.max() + 1e-6)

        self.register_buffer("D", init_D)

        self.grad_U = nn.Sequential(
            nn.Linear(k_latent, k_latent),
            nn.Tanh(),
            nn.Linear(k_latent, k_latent, bias=False),
        )
        self.readout = nn.Linear(k_latent, d_model)

        # Lightweight slot demultiplexer: unpacks predicted h_hat into W subword slots
        self.slot_demux = nn.Linear(d_model, mux_width * d_model, bias=False)
        self.engram_slot = EngramZeroSlot(d_model, d_mem=d_mem)

    def simplicial_encode(self, h_r: torch.Tensor, mux_act: torch.Tensor) -> torch.Tensor:
        u_r = F.gelu(self.encoder_in(torch.cat([h_r, mux_act], dim=-1)))

        # Sparse 2-simplex Hodge diffusion
        e_flow = torch.sparse.mm(self.B1.t(), u_r.t())
        t_flow = torch.sparse.mm(self.B2.t(), e_flow)
        e_diff = torch.sparse.mm(self.B2, t_flow)
        u_hodge = torch.sparse.mm(self.B1, e_diff).t()

        u_simp = u_r - self.hodge_alpha * u_hodge
        return u_simp @ self.basis_psi

    def forward_train(
        self,
        h_loops: torch.Tensor,       # (B_tot, R, d_model) states across R reasoning loops
        mux_embeds: torch.Tensor,    # (B_tot, [R,] d_model) multiplexed action embeddings
        lm_head: nn.Module,          # Shared Transformer unembedding head (d_model -> V)
        slot_weights: torch.Tensor = None,  # Optional (B_tot, W) MUX superposition weights
    ):
        """
        Trains across loop iterations r = 0 .. R-2 with multi-slot demultiplexed KL
        and online e-prop updates on full drift matrix D.
        """
        B_tot, R, d_model = h_loops.shape
        W = self.mux_width
        device = h_loops.device
        if R < 2:
            zero = h_loops.sum() * 0.0
            return zero, {"nextlat_pred_err": 0.0, "nextlat_kl": 0.0,
                          "nextlat_D_norm": torch.linalg.matrix_norm(self.D, ord=2).item()}

        if slot_weights is None:
            slot_weights = torch.full((B_tot, W), 1.0 / W, device=device, dtype=torch.float32)
        else:
            slot_weights = slot_weights.float()

        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_loops.float()
            act_f32 = mux_embeds.float()
            if act_f32.ndim not in (2, 3):
                raise ValueError(f"mux_embeds must be (B,D) or (B,R,D), got {tuple(act_f32.shape)}")
            if act_f32.ndim == 3 and act_f32.shape[:2] != (B_tot, R):
                raise ValueError(f"mux_embeds must align with h_loops (B,R): "
                                 f"{tuple(act_f32.shape)} vs {tuple(h_f32.shape)}")

            z_r = torch.zeros(B_tot, self.k_latent, device=device, dtype=torch.float32)
            elig_trace = torch.zeros(B_tot, self.k_latent, self.k_latent, device=device, dtype=torch.float32)

            total_latent_loss = 0.0
            total_kl_loss = 0.0

            for r in range(R - 1):
                # condition transition r -> r+1 on incoming MUX step r+1
                # with stop-grad on target action
                if act_f32.ndim == 3:
                    act_step = act_f32[:, r + 1].detach()
                else:  # legacy fixed-action fallback
                    act_step = act_f32.detach()
                z_enc = self.simplicial_encode(h_f32[:, r], act_step)
                g_z = self.grad_U(z_r)

                # E-prop mutates the buffer after this forward. Autograd must
                # retain the transition's own snapshot, not aliased self.D.
                D_local = self.D.detach().clone()
                z_next = z_r + self.dt * (-(g_z @ D_local.T) + z_enc)
                h_hat_next = self.readout(z_next)
                h_target = h_f32[:, r + 1].detach()

                # latent state trajectory loss
                l1_step = F.smooth_l1_loss(h_hat_next, h_target)
                total_latent_loss = total_latent_loss + l1_step

                # multi-slot demultiplexed KL self-distillation
                # unpack both predicted and target latents into (B_tot, W, d_model)
                # Anchor target logits directly to h_target (prevents slot_demux collapse)
                pred_slots = self.slot_demux(h_hat_next).view(B_tot, W, d_model)
                with torch.no_grad():
                    targ_logits = lm_head(h_target.to(h_loops.dtype)).float()
                    targ_probs = F.softmax(targ_logits, dim=-1).unsqueeze(1).expand(B_tot, W, -1)

                pred_logits = lm_head(pred_slots.to(h_loops.dtype)).float()
                pred_log_probs = F.log_softmax(pred_logits, dim=-1)

                # slot-wise KL: (B_tot, W) -> weighted average by MUX slot weights
                slot_kl = F.kl_div(pred_log_probs, targ_probs, reduction="none").sum(dim=-1)
                weighted_kl = (slot_kl * slot_weights).sum(dim=-1).mean()
                total_kl_loss = total_kl_loss + weighted_kl

                # online e-prop update for drift matrix D. Dry/eval calls
                # must not mutate it, or chunk/resume trajectories diverge.
                if torch.is_grad_enabled() and self.eprop_on:
                    with torch.no_grad():
                        decay = 1.0 - self.dt * torch.diagonal(self.D).unsqueeze(0).unsqueeze(-1)
                        elig_trace = decay.clamp(0.0, 0.99) * elig_trace - self.dt * g_z.unsqueeze(1)

                        # backproject multi-slot vocabulary error through lm_head & slot_demux
                        prob_diff = (F.softmax(pred_logits, dim=-1) - targ_probs) * slot_weights.unsqueeze(-1)
                        slot_h_err = (prob_diff @ lm_head.weight.float()).reshape(B_tot, W * d_model)
                        demux_vocab_err = slot_h_err @ self.slot_demux.weight.float()

                        h_err = ((h_hat_next - h_target) + self.kl_weight * demux_vocab_err) / B_tot
                        L_signal = h_err @ self.readout.weight  # (B_tot, K)

                        delta_D = -self.eprop_lr * torch.einsum("bi,bij->ij", L_signal, elig_trace)
                        self.D.add_(0.5 * (delta_D + delta_D.T))

                        spec_norm = torch.linalg.matrix_norm(self.D, ord=2)
                        if spec_norm > 1.2:
                            self.D.mul_(1.2 / spec_norm)

                z_r = z_next.detach()
                elig_trace = elig_trace.detach()

        denom = max(R - 1, 1)
        loss = (total_latent_loss + self.kl_weight * total_kl_loss) / denom
        metrics = {
            "nextlat_pred_err": float((total_latent_loss / denom).detach()),
            "nextlat_kl": float((total_kl_loss / denom).detach()),
            "nextlat_D_norm": torch.linalg.matrix_norm(self.D, ord=2).item(),
        }
        return loss, metrics

    def forward(
        self,
        h_loops: torch.Tensor,
        mux_embeds: torch.Tensor,
        lm_head: nn.Module,
        slot_weights: torch.Tensor | None = None,
        return_metrics: bool = False,
    ):
        loss, metrics = self.forward_train(
            h_loops=h_loops,
            mux_embeds=mux_embeds,
            lm_head=lm_head,
            slot_weights=slot_weights,
        )
        return (loss, metrics) if return_metrics else loss

    @torch.no_grad()
    def step_and_check_halt(
        self,
        h_r: torch.Tensor,          # (B_tot, d_model) current loop hidden state
        mux_embeds: torch.Tensor,   # (B_tot, d_model) multiplexed action embeddings
        z_r: torch.Tensor = None,   # (B_tot, K) previous cortical FAE state (None at r=0)
        halt_threshold: float = 0.02,
    ):
        """
        Inference-time dynamical observer: advances cortical state z_r -> z_next
        and signals early loop termination when latent trajectory reaches equilibrium.
        """
        with torch.amp.autocast("cuda", enabled=False):
            h_f32 = h_r.float()
            act_f32 = mux_embeds.float()

            if z_r is None:
                z_r = torch.zeros(h_f32.shape[0], self.k_latent, device=h_r.device, dtype=torch.float32)

            z_enc = self.simplicial_encode(h_f32, act_f32)
            g_z = self.grad_U(z_r)
            z_next = z_r + self.dt * (-(g_z @ self.D.T) + z_enc)

            # Relative cortical velocity ||dz/dt|| / ||z||
            rel_velocity = torch.linalg.norm(z_next - z_r, dim=-1) / (
                self.dt * (torch.linalg.norm(z_r, dim=-1) + 1e-5)
            )
            should_halt = (rel_velocity < halt_threshold).all().item()

        return z_next, rel_velocity, should_halt

