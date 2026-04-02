from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SpatialConfig:
    grid_size: int = 40
    arena_size: float = 1.0
    sigma: float = 0.07
    max_step_bins: float = 2.95
    num_heading_bins: int = 24
    zero_step_fraction: float = 0.10


class SpatialEnvironment:
    def __init__(self, config: SpatialConfig) -> None:
        self.config = config
        self.grid_size = config.grid_size
        self.arena_size = config.arena_size
        self.bin_size = self.arena_size / self.grid_size
        self.max_step = config.max_step_bins * self.bin_size

        axis = np.linspace(
            self.bin_size / 2.0,
            self.arena_size - self.bin_size / 2.0,
            self.grid_size,
            dtype=np.float32,
        )
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        coords = np.stack([xx, yy], axis=-1).reshape(-1, 2)

        self.positions = torch.tensor(coords, dtype=torch.float32)
        self.num_positions = self.positions.shape[0]
        self.heading_values = torch.linspace(
            0.0,
            2.0 * torch.pi,
            steps=config.num_heading_bins + 1,
            dtype=torch.float32,
        )[:-1]
        self.adjacency = self._build_place_kernel(self.positions, sigma=config.sigma)

    def _build_place_kernel(self, positions: torch.Tensor, sigma: float) -> torch.Tensor:
        deltas = positions[:, None, :] - positions[None, :, :]
        distances_sq = torch.sum(deltas**2, dim=-1)
        return torch.exp(-distances_sq / (2.0 * sigma * sigma))

    def sample_reconstruction_batch(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_idx = torch.randint(0, self.num_positions, (batch_size,), device=device)
        x_prime_idx = torch.randint(0, self.num_positions, (batch_size,), device=device)
        targets = self.adjacency.to(device)[x_idx, x_prime_idx]
        return x_idx, x_prime_idx, targets

    def sample_dynamics_batch(
        self,
        batch_size: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        start_idx = torch.randint(0, self.num_positions, (batch_size,), device=device)
        start_pos = self.positions.to(device)[start_idx]

        displacement = torch.empty(batch_size, device=device).uniform_(0.0, self.max_step)
        headings = torch.empty(batch_size, device=device).uniform_(0.0, 2.0 * torch.pi)

        zero_mask = torch.rand(batch_size, device=device) < self.config.zero_step_fraction
        displacement[zero_mask] = 0.0

        dx = displacement * torch.cos(headings)
        dy = displacement * torch.sin(headings)
        end_pos = start_pos + torch.stack([dx, dy], dim=-1)

        invalid = (
            (end_pos[:, 0] < 0.0)
            | (end_pos[:, 0] > self.arena_size)
            | (end_pos[:, 1] < 0.0)
            | (end_pos[:, 1] > self.arena_size)
        )
        while torch.any(invalid):
            count = int(invalid.sum().item())
            displacement[invalid] = torch.empty(count, device=device).uniform_(0.0, self.max_step)
            headings[invalid] = torch.empty(count, device=device).uniform_(0.0, 2.0 * torch.pi)
            displacement[invalid & zero_mask] = 0.0

            dx = displacement * torch.cos(headings)
            dy = displacement * torch.sin(headings)
            end_pos = start_pos + torch.stack([dx, dy], dim=-1)
            invalid = (
                (end_pos[:, 0] < 0.0)
                | (end_pos[:, 0] > self.arena_size)
                | (end_pos[:, 1] < 0.0)
                | (end_pos[:, 1] > self.arena_size)
            )

        return {
            "start_indices": start_idx,
            "start_positions": start_pos,
            "end_positions": end_pos,
            "delta_r": displacement,
            "theta": headings,
            "delta_xy": torch.stack([dx, dy], dim=-1),
        }

    def sample_trajectory_batch(
        self,
        batch_size: int,
        num_steps: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        positions = torch.zeros(batch_size, num_steps + 1, 2, device=device)
        start_idx = torch.randint(0, self.num_positions, (batch_size,), device=device)
        positions[:, 0, :] = self.positions.to(device)[start_idx]

        headings = torch.zeros(batch_size, num_steps, device=device)
        delta_r = torch.zeros(batch_size, num_steps, device=device)
        delta_xy = torch.zeros(batch_size, num_steps, 2, device=device)

        current_positions = positions[:, 0, :]
        for step in range(num_steps):
            displacement = torch.empty(batch_size, device=device).uniform_(0.0, self.max_step)
            theta = torch.empty(batch_size, device=device).uniform_(0.0, 2.0 * torch.pi)
            dx = displacement * torch.cos(theta)
            dy = displacement * torch.sin(theta)
            next_positions = current_positions + torch.stack([dx, dy], dim=-1)

            invalid = (
                (next_positions[:, 0] < 0.0)
                | (next_positions[:, 0] > self.arena_size)
                | (next_positions[:, 1] < 0.0)
                | (next_positions[:, 1] > self.arena_size)
            )
            while torch.any(invalid):
                count = int(invalid.sum().item())
                displacement[invalid] = torch.empty(count, device=device).uniform_(0.0, self.max_step)
                theta[invalid] = torch.empty(count, device=device).uniform_(0.0, 2.0 * torch.pi)
                dx = displacement * torch.cos(theta)
                dy = displacement * torch.sin(theta)
                next_positions = current_positions + torch.stack([dx, dy], dim=-1)
                invalid = (
                    (next_positions[:, 0] < 0.0)
                    | (next_positions[:, 0] > self.arena_size)
                    | (next_positions[:, 1] < 0.0)
                    | (next_positions[:, 1] > self.arena_size)
                )

            positions[:, step + 1, :] = next_positions
            headings[:, step] = theta
            delta_r[:, step] = displacement
            delta_xy[:, step, :] = torch.stack([dx, dy], dim=-1)
            current_positions = next_positions

        return {
            "positions": positions,
            "start_indices": start_idx,
            "theta": headings,
            "delta_r": delta_r,
            "delta_xy": delta_xy,
        }

    def bilinear_interpolate(self, table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim != 2 or positions.shape[-1] != 2:
            raise ValueError("positions must have shape [batch, 2]")

        scaled_x = positions[:, 0] / self.bin_size - 0.5
        scaled_y = positions[:, 1] / self.bin_size - 0.5

        x0 = torch.floor(scaled_x).long().clamp(0, self.grid_size - 1)
        y0 = torch.floor(scaled_y).long().clamp(0, self.grid_size - 1)
        x1 = (x0 + 1).clamp(0, self.grid_size - 1)
        y1 = (y0 + 1).clamp(0, self.grid_size - 1)

        x_frac = (scaled_x - x0.float()).unsqueeze(-1)
        y_frac = (scaled_y - y0.float()).unsqueeze(-1)

        flat = table.view(self.grid_size, self.grid_size, -1)
        q00 = flat[y0, x0]
        q10 = flat[y0, x1]
        q01 = flat[y1, x0]
        q11 = flat[y1, x1]

        top = q00 * (1.0 - x_frac) + q10 * x_frac
        bottom = q01 * (1.0 - x_frac) + q11 * x_frac
        return top * (1.0 - y_frac) + bottom * y_frac
