from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from utils.spatial import SpatialEnvironment


@dataclass
class ModelOutput:
    v_x: torch.Tensor
    v_x_prime: torch.Tensor
    v_x_next_target: torch.Tensor
    v_x_next_pred: torch.Tensor
    place_readout: torch.Tensor
    delta_norm: torch.Tensor
    scale: torch.Tensor
    derivative_norm: torch.Tensor


class CircularMatrixBank(nn.Module):
    def __init__(self, num_bins: int, dim: int, init_scale: float) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(num_bins, dim, dim) * init_scale)

    def get_matrices(self, theta: torch.Tensor) -> torch.Tensor:
        theta = torch.remainder(theta, 2.0 * torch.pi)
        position = theta / (2.0 * torch.pi) * self.num_bins
        left_idx = torch.floor(position).long() % self.num_bins
        right_idx = (left_idx + 1) % self.num_bins
        right_weight = (position - torch.floor(position)).unsqueeze(-1).unsqueeze(-1)
        left_matrix = self.weight[left_idx]
        right_matrix = self.weight[right_idx]
        return left_matrix * (1.0 - right_weight) + right_matrix * right_weight


class BaseConformalModel(nn.Module):
    def __init__(
        self,
        env: SpatialEnvironment,
        embedding_dim: int,
        norm_eps: float = 1e-6,
        embedding_radius: float = 1.0,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.env = env
        self.embedding_dim = embedding_dim
        self.norm_eps = norm_eps
        self.embedding_radius = embedding_radius

        grid_size = env.grid_size
        self.grid_embedding = nn.Parameter(
            torch.randn(grid_size, grid_size, embedding_dim) * init_scale
        )
        self.place_readout_raw = nn.Parameter(
            torch.randn(grid_size, grid_size, embedding_dim) * init_scale
        )
        self.matrix_bank = CircularMatrixBank(
            num_bins=env.config.num_heading_bins,
            dim=embedding_dim,
            init_scale=init_scale,
        )

    def normalized_grid_embedding(self) -> torch.Tensor:
        flat = self.grid_embedding.view(-1, self.embedding_dim)
        flat = F.normalize(flat, dim=-1, eps=self.norm_eps) * self.embedding_radius
        return flat.view_as(self.grid_embedding)

    def positive_place_readout(self) -> torch.Tensor:
        return F.softplus(self.place_readout_raw)

    def encode_index(self, indices: torch.Tensor) -> torch.Tensor:
        embedding = self.normalized_grid_embedding().view(-1, self.embedding_dim)
        return embedding[indices]

    def encode_continuous(self, positions: torch.Tensor) -> torch.Tensor:
        interpolated = self.env.bilinear_interpolate(self.normalized_grid_embedding(), positions)
        return F.normalize(interpolated, dim=-1, eps=self.norm_eps) * self.embedding_radius

    def readout_index(self, indices: torch.Tensor) -> torch.Tensor:
        readout = self.positive_place_readout().view(-1, self.embedding_dim)
        return readout[indices]

    def decode_scores(self, embeddings: torch.Tensor) -> torch.Tensor:
        readout = self.positive_place_readout().view(-1, self.embedding_dim)
        return embeddings @ readout.T

    def directional_derivative(self, v: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def scale_factor(self, v: torch.Tensor) -> torch.Tensor:
        heading_values = self.env.heading_values.to(v.device)
        sample_count = heading_values.shape[0]
        expanded_v = v[:, None, :].expand(-1, sample_count, -1).reshape(-1, self.embedding_dim)
        expanded_theta = heading_values[None, :].expand(v.shape[0], -1).reshape(-1)
        derivatives = self.directional_derivative(expanded_v, expanded_theta)
        derivative_norm = torch.linalg.norm(derivatives, dim=-1)
        return derivative_norm.view(v.shape[0], sample_count).mean(dim=-1, keepdim=True)

    def normalized_step(
        self,
        v: torch.Tensor,
        theta: torch.Tensor,
        delta_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        derivative = self.directional_derivative(v, theta)
        derivative_norm = torch.linalg.norm(derivative, dim=-1, keepdim=True)
        scale = self.scale_factor(v)
        normalized_delta = scale * delta_r.unsqueeze(-1) / (derivative_norm + self.norm_eps)
        return derivative, derivative_norm, normalized_delta, scale

    def transition(self, v: torch.Tensor, theta: torch.Tensor, delta_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def forward(
        self,
        x_indices: torch.Tensor,
        x_prime_indices: torch.Tensor,
        end_positions: torch.Tensor,
        theta: torch.Tensor,
        delta_r: torch.Tensor,
    ) -> ModelOutput:
        v_x = self.encode_index(x_indices)
        v_x_prime = self.readout_index(x_prime_indices)
        v_x_next_target = self.encode_continuous(end_positions)
        v_x_next_pred, derivative_norm, delta_norm, scale = self.transition(v_x, theta, delta_r)
        place_readout = torch.sum(v_x * v_x_prime, dim=-1)
        return ModelOutput(
            v_x=v_x,
            v_x_prime=v_x_prime,
            v_x_next_target=v_x_next_target,
            v_x_next_pred=v_x_next_pred,
            place_readout=place_readout,
            delta_norm=delta_norm.squeeze(-1),
            scale=scale.squeeze(-1),
            derivative_norm=derivative_norm.squeeze(-1),
        )


class LinearConformalModel(BaseConformalModel):
    def directional_derivative(self, v: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        matrices = self.matrix_bank.get_matrices(theta)
        return torch.einsum("bij,bj->bi", matrices, v)

    def transition(
        self,
        v: torch.Tensor,
        theta: torch.Tensor,
        delta_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        derivative, derivative_norm, delta_norm, scale = self.normalized_step(v, theta, delta_r)
        updated = v + delta_norm * derivative
        updated = F.normalize(updated, dim=-1, eps=self.norm_eps) * self.embedding_radius
        return updated, derivative_norm, delta_norm, scale


class NonlinearConformalModel(BaseConformalModel):
    def __init__(
        self,
        env: SpatialEnvironment,
        embedding_dim: int,
        activation: str,
        norm_eps: float = 1e-6,
        embedding_radius: float = 1.0,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__(
            env=env,
            embedding_dim=embedding_dim,
            norm_eps=norm_eps,
            embedding_radius=embedding_radius,
            init_scale=init_scale,
        )
        self.recurrent_weight = nn.Parameter(torch.randn(embedding_dim, embedding_dim) * init_scale)
        self.activation_name = activation.lower()
        if self.activation_name not in {"tanh", "gelu"}:
            raise ValueError("activation must be 'tanh' or 'gelu'")

    def activation(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "tanh":
            return torch.tanh(tensor)
        return F.gelu(tensor)

    def activation_prime(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "tanh":
            tanh_value = torch.tanh(tensor)
            return 1.0 - tanh_value * tanh_value

        sqrt_two = torch.sqrt(torch.tensor(2.0, device=tensor.device, dtype=tensor.dtype))
        sqrt_two_pi = torch.sqrt(torch.tensor(2.0 * torch.pi, device=tensor.device, dtype=tensor.dtype))
        cdf = 0.5 * (1.0 + torch.erf(tensor / sqrt_two))
        pdf = torch.exp(-0.5 * tensor * tensor) / sqrt_two_pi
        return cdf + tensor * pdf

    def recurrent_base(self, v: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ij,bj->bi", self.recurrent_weight, v)

    def directional_derivative(self, v: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        matrices = self.matrix_bank.get_matrices(theta)
        base = self.recurrent_base(v)
        input_drive = torch.einsum("bij,bj->bi", matrices, v)
        return self.activation_prime(base) * input_drive

    def transition(
        self,
        v: torch.Tensor,
        theta: torch.Tensor,
        delta_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        matrices = self.matrix_bank.get_matrices(theta)
        scale = self.scale_factor(v)
        derivative = self.directional_derivative(v, theta)
        derivative_norm = torch.linalg.norm(derivative, dim=-1, keepdim=True)
        delta_norm = scale * delta_r.unsqueeze(-1) / (derivative_norm + self.norm_eps)
        base = self.recurrent_base(v)
        drive = torch.einsum("bij,bj->bi", matrices, v)
        updated = self.activation(base + delta_norm * drive)
        updated = F.normalize(updated, dim=-1, eps=self.norm_eps) * self.embedding_radius
        return updated, derivative_norm, delta_norm, scale
