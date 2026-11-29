
In a MUX (Multiplexed Continuous Reasoning) looped Transformer, you replace discrete subword tokens with continuous multiplexed latent tokens—where each latent token \(m_{t}\) is a weighted superposition of a span of reasoning subwords—and refine them across R recurrent loop iterations.
Because there is no single discrete "next token" \(x_{t+1}\) during the latent reasoning phase, the multiplexed token \(m_{t+1}\) (or the loop-to-loop transition \(\Delta m^{(r)}\)) becomes our continuous "action" space, and the cortical FAE attaches as an auxiliary world-model head across loop iterations and multiplexed steps (similar in spirit to LoopMTP, without injecting residuals back into the loop).

1. Defining "State" and "Action" in a MUX Looped Transformer

In standard NextLat, the transition is \((h_t, \text{embed}(x_{t+1})) \rightarrow h_{t+1}\). In our architecture, we have two natural dynamical axes—and supervising across loop depth r is the strongest fit:
• Option A: Cross-Loop Dynamics (Recommended for Looped MUX)
	• State (\(s_{r}\)): The Transformer's hidden representation of the multiplexed token at loop iteration r, \(h_{t}^{(r)}\).
	• Action (\(a_{r}\)): The multiplexed target superposition \(m_t^* = \sum_{j=1}^W w_j \text{embed}(x_{t,j})\) (or the loop-step residual update \(h_t^{(r)} - h_t^{(r-1)}\)).
	• Target (\(s_{r+1}\)): The hidden state at the next loop iteration \(h_{t}^{(r+1)}\) (with stop-gradient).
	• Why it works: Looped Transformers often suffer from latent overthinking or undifferentiated computation across iterations. Guiding each loop transition r → r+1 with a continuous cortical SDE/ODE world model forces each loop iteration to make structured progress along the multiplexed reasoning manifold rather than spinning in place.
• Option B: Cross-Step Multiplexed Dynamics (Between Continuous Thought Tokens)
	• State (\(s_{t}\)): Post-loop hidden state \(h_{t}^{(R)}\) of multiplexed thought token t.
	• Action (\(a_{t}\)): The next multiplexed token embedding \(m_{t+1}\) (the continuous weighted sum of the next reasoning span).
	• Target (\(s_{t+1}\)): Post-loop hidden state \(h_{t+1}^{(R)}\) of the next multiplexed token.

2. Where and How to Attach the Cortical FAE Head

Because I chose the pure NextLat auxiliary head design (see the next_latent.py file in this folder), we do not inject anything back into the looped block's residual stream. Instead:
1. Tap the Post-Loop Hidden States: Extract the sequence of states across loop iterations \(\{h_t^{(1)}, h_t^{(2)}, \dots, h_t^{(R)}\}\) for each multiplexed reasoning position t.
2. Condition on the Multiplexed Superposition: Feed [h_t^(r), m_t] into encoder_in. Because m_t is already a continuous linear superposition of subword embeddings in \(d_{\text{model}}\), encoder_in accepts it directly with zero architectural changes.
3. Replace Single-Token KL with Demultiplexed / Multi-Position KL:
	• Instead of projecting \(\^{h}_{t}^{(r+1)}\) against one vocabulary distribution, pass \(\^{h}_{t}^{(r+1)}\) through our demultiplexing head(s) (or positional readout projections \(W_{\text{demux}}^{(j)}\)) and compute KL divergence against the target span's subword distributions.
	• This anchors our continuous cortical drift matrix D so that every loop step preserves all superposed subwords in the MUX bundle without losing low-weight trailing tokens (preventing latent collapse).

3. Minimal Adaptation to our NextLatSimplicialHead

python
# Inside our Looped MUX training step:
# h_loops: (B, R, T_mux, d_model) -> hidden states across R loops for T_mux multiplexed tokens
# mux_inputs: (B, T_mux, d_model) -> continuous multiplexed input embeddings m_t

B, R, T_mux, d_model = h_loops.shape

# Flatten (B * T_mux) so the cortical FAE evolves continuously across the R reasoning loops
h_loop_traj = h_loops.permute(0, 2, 1, 3).reshape(B * T_mux, R, d_model)
mux_action = mux_inputs.reshape(B * T_mux, 1, d_model).expand(-1, R, -1)

# Run NextLatSimplicialHead across loop depth r = 0 .. R-2:
# Predicts h_loop_traj[:, r+1] given (h_loop_traj[:, r], mux_action[:, r])
aux_world_loss = nextlat_head(
    h_seq=h_loop_traj,
    token_embeds=mux_action,
    lm_head=demux_lm_head,  # our MUX demultiplexing / unembedding projection
)

total_loss = mux_task_loss + 0.1 * aux_world_loss
Use code with caution.

Why This Pairing Fits MUX So Well

• Short Loop Horizon (R = 4 to 16): Running the sequential e-prop + SDE loop over the loop dimension R (typically 4–16 steps) instead of a 2,048-token sequence makes the sequential loop 100x faster while giving e-prop an ideal timescale (dt ≈ 0.15 - 0.25) to adapt the full drift matrix D across reasoning depth.
• No Latent Collapse: Because MUX relies on preserving multiple superposed thoughts simultaneously without early collapse, the full covariance drift matrix D naturally maintains orthogonal multi-mode trajectories across loop iterations rather than collapsing onto a single greedy path.
