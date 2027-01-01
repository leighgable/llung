#!/usr/bin/env python3
"""core/holon_usage_example.py -- runnable HOLON + AdamW + CBP sketch.

The original version of this file was pseudocode with dangling imports
(`from holon_optimizer import Holon`, undefined split helpers). This one
is self-contained and executable; it demonstrates the intended
architecture-agnostic wiring end to end on a toy looped trunk:

  1. split parameters: 2D trunk matrices -> HOLON (zero-hook mode),
     embeddings/norms/biases/scalars -> AdamW;
  2. declare CBP units on the model (up/gate/down triples);
  3. wrap both optimizers + CBP in one OptimizerStack;
  4. train: clip -> stack.step() (optimizers first, then recycling).

Run:  torch-python experiments/core/holon_usage_example.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from continual_backprop import build_cbp
from holon_optimizer import HOLON
from optimization import OptimizerStack, Route


# ------------------------------------------------------------- toy model
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=True)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # a plain matrix mix stands in for attention: the demo only needs
        # 2D trunk matrices for HOLON routing (SDPA is unsupported on some
        # ROCm iGPUs, and attention math is beside the point here).
        self.mix = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x):
        x = x + self.o_proj(torch.tanh(self.mix(x)))
        return x + self.mlp(x)


class ToyLoopModel(nn.Module):
    """A minimal stand-in for a looped trunk: K recurrent passes over the
    same layers, one learned step embedding per pass."""

    def __init__(self, n_layers: int = 2, d_model: int = 32, d_ff: int = 64,
                 n_loops: int = 3):
        super().__init__()
        self.n_loops = n_loops
        self.step_emb = nn.Parameter(torch.randn(n_loops, d_model) * 0.02)
        self.final_ln = nn.LayerNorm(d_model)
        self.loop_layers = nn.ModuleList(
            ToyLayer(d_model, d_ff) for _ in range(n_layers))

    def forward(self, x):
        for k in range(self.n_loops):
            h = x + self.step_emb[k]
            for layer in self.loop_layers:
                h = layer(h)
            x = h
        return self.final_ln(x)

    # ------------------------------------------------------ CBP protocol
    def continual_backprop_units(self):
        return [
            {
                "name": f"loop_layers.{i}.mlp",
                "in": (layer.mlp.up_proj, layer.mlp.gate_proj),
                "out": layer.mlp.down_proj,
            }
            for i, layer in enumerate(self.loop_layers)
        ]


# --------------------------------------------------- parameter splitting
# Keywords that must NEVER see orthogonalized matrix updates: embeddings,
# norms/biases, and every scalar gate (in the real run: cmHC static_alpha /
# gamma_dyn / stream_embed, feedback, engram slots, ...).
ADAMW_ONLY = ("emb", "embed", "norm", "bias", "static_alpha", "gamma_dyn",
              "residual_scale", "stream_embed", "to_latent", "from_latent",
              "engram", "logit_scale", "step_emb")


def split_holon_param_groups(model, holon_lr: float, adamw_lr: float,
                             weight_decay: float = 0.01):
    """2D unprotected trunk matrices -> HOLON; everything else -> AdamW."""
    holon_params, decay_params, no_decay_params = [], [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        if p.ndim == 2 and not any(kw in lname for kw in ADAMW_ONLY):
            holon_params.append(p)
        elif p.ndim < 2 or any(kw in lname for kw in ("norm", "static_alpha", "gamma_dyn")):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    holon_groups = [{"params": holon_params, "lr": holon_lr,
                     "weight_decay": weight_decay}]
    adamw_groups = [
        {"params": decay_params, "lr": adamw_lr, "weight_decay": weight_decay},
        {"params": no_decay_params, "lr": adamw_lr, "weight_decay": 0.0},
    ]
    return holon_groups, adamw_groups


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ToyLoopModel().to(device)

    holon_groups, adamw_groups = split_holon_param_groups(
        model, holon_lr=1e-3, adamw_lr=3e-4)
    opt_holon = HOLON(holon_groups, lr=1e-3, hypergrad_lr=0.06,
                      weight_decay=0.01, momentum=0.95)
    opt_adamw = torch.optim.AdamW(adamw_groups, lr=3e-4,
                                  betas=(0.9, 0.95), eps=1e-8)

    cbp = build_cbp(model, {
        "enabled": True,
        "include": ["loop_layers.*.mlp"],
        "replacement_rate": 1e-3,   # toy d_ff=64: ~0.064 units/step of budget
        "maturity_threshold": 4,    # toy: age counts every recurrent call
        "utility_decay": 0.99,
    })

    stack = OptimizerStack(
        [Route("holon", "holon", opt_holon),
         Route("adamw", "adamw", opt_adamw)],
        cbp=cbp,
    )

    x = torch.randn(8, 16, 32, device=device)
    target = torch.randn(8, 16, 32, device=device)
    try:
        for step in range(20):
            for group in stack.param_groups:  # engine-style LR scheduling
                group["lr"] = group.get("lr")  # constant here; phases would reset it
            stack.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            stack.step()
            print(f"step {step:02d}  loss {float(loss):.6f}  "
                  f"{stack.metrics()}", flush=True)
    finally:
        stack.close()

    print("holon_usage_example: OK (HOLON + AdamW + CBP smoke test passed)")


if __name__ == "__main__":
    main()
