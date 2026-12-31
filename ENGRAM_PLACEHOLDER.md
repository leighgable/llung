### Zero input architectural placeholder

The idea is to add this tiny module right after self.tok_emb(input_ids) and before self.to_latent(h_0) or whatever they are called in the NextLatSimplicial arch.    

```python
import torch
import torch.nn as nn

class EngramZeroSlot(nn.Module):
    """
    Minimal architectural slot reserving the k=0 N-gram memory interface.
    Accepts `mem_zeros` of shape [B, S, d_mem] (all zeros during base tests)
    without altering forward activations or destabilizing gradients.
    """
    def __init__(self, d_model: int, d_mem: int = 256):
        super().__init__()
        self.d_mem = d_mem
        # Linear adapter reserving parameter shapes for future N-gram vectors
        self.mem_proj = nn.Linear(d_mem, d_model, bias=False)
        # Zero-init output gate/scale so initial contribution is strictly 0
        self.gate_scale = nn.Parameter(torch.zeros(1))

    def forward(self, h_0: torch.Tensor, engram_mem: torch.Tensor | None = None) -> torch.Tensor:
        if engram_mem is None:
            engram_mem = torch.zeros(
                h_0.size(0), h_0.size(1), self.d_mem,
                dtype=h_0.dtype, device=h_0.device
            )
        # Strictly zero output while keeping computational graph & parameter shapes intact
        return h_0 + self.gate_scale * self.mem_proj(engram_mem)

```
