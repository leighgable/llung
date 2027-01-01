from holon_optimizer import Holon

# 1. Build HOLON + AdamW param groups (keeps cmHC static_alpha, gamma_dyn,
#    FeedbackWhitener, and EngramZeroSlot completely safe on AdamW)
holon_groups, adamw_groups = split_cmhc_holon_param_groups(
    model, holon_lr=1e-3, adamw_lr=3e-4, weight_decay=0.01
)

opt_holon = Holon(holon_groups)  # Your HOLON optimizer instance
opt_adamw = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95), eps=1e-8)
optimizers = [opt_holon, opt_adamw]

# 2. Collect (w_up, w_down) or (w_up, w_gate, w_down) from your 4 looped layers ONLY
mlp_pairs = [
    (layer.mlp.up_proj, layer.mlp.gate_proj, layer.mlp.down_proj)  # or (layer.mlp.fc1, layer.mlp.fc2)
    for layer in model.loop_layers
]
cbp = MLPContinualBackprop(
    mlp_pairs,
    replacement_rate=1e-4,    # Recycles ~0.01% of d_ff per step
    maturity_threshold=500,   # Neuron must survive 500 loop calls (~40-60 steps) before recycling
)

# 3. Inside your training step:
for opt in optimizers:
    opt.zero_grad(set_to_none=True)

loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

for opt in optimizers:
    opt.step()

# Recycle dead MLP units & clear their HOLON/AdamW state slices
recycled_count = cbp.step(optimizers)

