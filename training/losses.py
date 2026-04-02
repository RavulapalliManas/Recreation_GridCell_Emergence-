from __future__ import annotations

import torch

from models.conformal_models import ModelOutput


def compute_losses(
    outputs: ModelOutput,
    adjacency_targets: torch.Tensor,
    lambda_dynamics: float,
) -> dict[str, torch.Tensor]:
    reconstruction = torch.mean((adjacency_targets - outputs.place_readout) ** 2)
    dynamics = torch.mean(
        torch.sum((outputs.v_x_next_target - outputs.v_x_next_pred) ** 2, dim=-1)
    )
    total = reconstruction + lambda_dynamics * dynamics
    return {
        "total": total,
        "reconstruction": reconstruction,
        "dynamics": dynamics,
        "mean_delta_norm": torch.mean(outputs.delta_norm),
        "mean_scale": torch.mean(outputs.scale),
        "mean_derivative_norm": torch.mean(outputs.derivative_norm),
    }
