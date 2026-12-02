```python
def stopgrad_vicreg_latent_loss(
    z: torch.Tensor,
    predictor: torch.nn.Module,
    gamma_std: float = 1.0,
    pred_weight: float = 1.0,
    var_weight: float = 1.0,
) -> torch.Tensor:
    z_norm = F.layer_norm(z, (z.size(-1),))

    pred = predictor(z_norm[:, :-1, :])
    target = z_norm[:, 1:, :].detach()
    pred_loss = F.mse_loss(pred, target)

    step_std = torch.sqrt(z_norm.var(dim=1, unbiased=False) + 1e-4)
    step_var_loss = F.relu(gamma_std - step_std).mean()

    batch_std = torch.sqrt(z_norm.reshape(-1, z.size(-1)).var(dim=0, unbiased=False) + 1e-4)
    batch_var_loss = F.relu(gamma_std - batch_std).mean()

    return pred_weight * pred_loss + var_weight * (step_var_loss + batch_var_loss)
  
```
