from itertools import combinations

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.optim as optim
from torchsde import sdeint_adjoint as sdeint


def calculate_entropy(probabilities):
    """Computes Shannon entropy in bits."""
    # Filter out zero probabilities to avoid log(0)
    nonzero_p = probabilities[probabilities > 0]
    return -np.sum(nonzero_p * np.log2(nonzero_p))

def compute_joint_entropy(data_matrix, gene_indices, bins=3):
    """
    Calculates the joint entropy H(S) for a specific subset of genes.
    data_matrix: Shape (num_cells, num_genes)
    gene_indices: List or tuple of columns to compute joint entropy over
    """
    num_cells = data_matrix.shape[0]
    sub_data = data_matrix[:, gene_indices]
    
    # 1. Quantize the continuous expression levels into discrete states
    # This prevents sparse empty spaces in high dimensions
    discretized = np.zeros_like(sub_data, dtype=int)
    for i in range(sub_data.shape[1]):
        # Use percentile-based binning to handle zero-inflation in scRNA-seq
        discretized[:, i] = np.digitize(sub_data[:, i], bins=np.linspace(sub_data[:, i].min(), sub_data[:, i].max(), bins))

    # 2. Extract unique multi-gene states and their frequencies
    _, counts = np.unique(discretized, axis=0, return_counts=True)
    probs = counts / num_cells
    
    return calculate_entropy(probs)

def calculate_3rd_order_homi(data_matrix, gene_triplet, bins=3):
    """
    Formally calculates the 3rd-order Interaction Information for a triplet of genes.
    Negative values = Highly Synergistic Complex.
    """
    g1, g2, g3 = gene_triplet
    
    # Compute all subset entropies required for the alternating sum
    h_123 = compute_joint_entropy(data_matrix, [g1, g2, g3], bins)
    
    h_12 = compute_joint_entropy(data_matrix, [g1, g2], bins)
    h_13 = compute_joint_entropy(data_matrix, [g1, g3], bins)
    h_23 = compute_joint_entropy(data_matrix, [g2, g3], bins)
    
    h_1 = compute_joint_entropy(data_matrix, [g1], bins)
    h_2 = compute_joint_entropy(data_matrix, [g2], bins)
    h_3 = compute_joint_entropy(data_matrix, [g3], bins)
    
    # Alternating sum expansion of I(X1; X2; X3)
    interaction_info = -(h_123 - (h_12 + h_13 + h_23) + (h_1 + h_2 + h_3))
    
    return interaction_info

def build_synergistic_incidence_matrix(data_matrix, num_genes, top_k_edges=100, bins=3):
    """
    Screens all triplets and extracts the most synergistic complexes 
    to populate the hypergraph incidence matrix.
    """
    synergy_scores = []
    
    # 1. Screen all possible combinations (Triplets shown here)
    for triplet in combinations(range(num_genes), 3):
        homi = calculate_3rd_order_homi(data_matrix, triplet, bins)
        # Remember: Negative values denote higher-order synergy
        if homi < 0:
            synergy_scores.append((abs(homi), triplet))
            
    # 2. Sort to find the strongest synergistic hyperedges
    synergy_scores.sort(key=lambda x: x[0], reverse=True)
    selected_edges = synergy_scores[:top_k_edges]
    
    # 3. Assemble the binary Incidence Matrix H (Vertices x Hyperedges)
    H = np.zeros((num_genes, top_k_edges))
    for edge_idx, (_, triplet) in enumerate(selected_edges):
        for gene in triplet:
            H[gene, edge_idx] = 1.0
            
    return torch.tensor(H, dtype=torch.float32)

class FAEHypergraphNSDE(nn.Module):
    def __init__(self, fae_encoder, fae_decoder, hypergraph_drift, num_genes, num_hyperedges):
        super().__init__()
        self.encoder = fae_encoder  # Pre-trained Functional Autoencoder Encoder
        self.decoder = fae_decoder  # Pre-trained Functional Autoencoder Decoder
        self.drift_net = hypergraph_drift
        
        # Non-diagonal diffusion network over latent tokens to simulate correlated epigenetic noise
        self.latent_dim = fae_encoder.latent_dim
        self.diffusion_net = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * self.latent_dim),
            nn.Tanh()
        )

    def set_hypergraph(self, H):
        """Passes the calculated HOMI incidence matrix to the drift network."""
        self.H = nn.Parameter(H, requires_grad=False)

    def f(self, t, z):
        """Deterministic Drift: Bounded by the Hypergraph Matrix."""
        # z shape: (batch_size, latent_dim)
        return self.drift_net(t, z, self.H)

    def g(self, t, z):
        """Stochastic Diffusion: Captures correlated noise transitions."""
        batch_size = z.size(0)
        out = self.diffusion_net(z).view(batch_size, self.latent_dim, self.latent_dim)
        return out


def compute_biological_loss(pred_cells, true_cells, drift_field, latents):
    """
    Combines data fidelity with biological physics regularization.
    """
    # 1. Trajectory Mean Squared Error (or Wasserstein Distance via Sinkhorn)
    loss_recon = nn.functional.mse_loss(pred_cells, true_cells)
    
    # 2. Non-Negativity Boundary Penalty (Expression cannot drop below 0)
    loss_boundary = torch.mean(torch.relu(-pred_cells) ** 2)
    
    # 3. Jacobian Regularization for Sparsity/Synergy Consistency
    # We penalize the Frobenius norm of the Jacobian to ensure smooth landscape transitions
    loss_smooth = 0.0
    if drift_field.requires_grad:
        grads = torch.autograd.grad(outputs=drift_field.sum(), inputs=latents, 
                                    create_graph=True, retain_graph=True)[0]
        loss_smooth = torch.mean(grads ** 2)
        
    total_loss = loss_recon + (10.0 * loss_boundary) + (0.1 * loss_smooth)
    return total_loss


def train_reprogramming_simulator(model, dataloader, H_matrix, epochs=100, lr=1e-3):
    model.set_hypergraph(H_matrix)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    model.train()
    for epoch in range(epochs):
        total_epoch_loss = 0.0
        
        for batch in dataloader:
            # batch contains: 
            # cells_t0: cells sampled at time t_i (shape: batch, genes)
            # cells_t1: paired future target cells at time t_i+1 (shape: batch, genes)
            # t_span: tensor containing [t_i, t_i+1]
            cells_t0, cells_t1, t_span = batch
            
            optimizer.zero_grad()
            
            # Step A: Encode continuous point cloud into FAE latent tokens
            z_t0 = model.encoder(cells_t0) # Shape: (batch, latent_dim)
            z_t0.requires_grad_(True)      # Required for Jacobian regularization
            
            # Step B: Solve the Stochastic Differential Equation forward in time
            # sdeint_adjoint uses O(1) backpropagation memory, critical for large systems
            z_trajectory = sdeint(model, z_t0, t_span, method='euler', dt=0.1)
            z_t1_pred = z_trajectory[-1]   # Extract the final predicted latent state at t_i+1
            
            # Step C: Decode latent tokens back to raw, high-dimensional gene expression
            cells_t1_pred = model.decoder(z_t1_pred)
            
            # Compute explicit drift force at t0 for smoothness loss
            drift_force = model.f(t_span[0], z_t0)
            
            # Step D: Calculate regularized loss and backpropagate
            loss = compute_biological_loss(cells_t1_pred, cells_t1, drift_force, z_t0)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients in chaotic SDE trajectories
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1:03d} | Loss: {total_epoch_loss / len(dataloader):.4f}")

