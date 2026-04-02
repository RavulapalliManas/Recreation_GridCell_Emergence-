from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from models.conformal_models import BaseConformalModel
from utils.spatial import SpatialEnvironment


@dataclass
class PathIntegrationResult:
    positions: np.ndarray
    decoded_positions: np.ndarray
    errors: np.ndarray
    condition: str
    horizon: int


@torch.no_grad()
def rollout_path_integration(
    model: BaseConformalModel,
    env: SpatialEnvironment,
    device: torch.device,
    num_trajectories: int,
    horizon: int,
    reencode_each_step: bool,
) -> PathIntegrationResult:
    batch = env.sample_trajectory_batch(
        batch_size=num_trajectories,
        num_steps=horizon,
        device=device,
    )
    positions = batch["positions"]
    theta = batch["theta"]
    delta_r = batch["delta_r"]

    state = model.encode_continuous(positions[:, 0, :])
    decoded_positions = torch.zeros(num_trajectories, horizon + 1, 2, device=device)
    decoded_positions[:, 0, :] = positions[:, 0, :]

    readout_positions = env.positions.to(device)
    for step in range(horizon):
        if reencode_each_step and step > 0:
            state = model.encode_continuous(positions[:, step, :])
        state, _, _, _ = model.transition(state, theta[:, step], delta_r[:, step])
        scores = model.decode_scores(state)
        decoded_idx = torch.argmax(scores, dim=-1)
        decoded_positions[:, step + 1, :] = readout_positions[decoded_idx]

    errors = torch.linalg.norm(decoded_positions - positions, dim=-1)
    condition = "oracle_reencode" if reencode_each_step else "pure_recurrence"
    return PathIntegrationResult(
        positions=positions.cpu().numpy(),
        decoded_positions=decoded_positions.cpu().numpy(),
        errors=errors.cpu().numpy(),
        condition=condition,
        horizon=horizon,
    )
