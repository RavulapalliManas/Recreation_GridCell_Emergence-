from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch

from models.conformal_models import LinearConformalModel, NonlinearConformalModel
from training.losses import compute_losses
from utils.io import save_checkpoint, write_json
from utils.spatial import SpatialConfig, SpatialEnvironment


@dataclass
class TrainConfig:
    model_type: str = "linear"
    activation: str = "gelu"
    embedding_dim: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    lambda_dynamics: float = 1.0
    train_steps: int = 100000
    batch_size: int = 256
    log_interval: int = 250
    eval_interval: int = 2000
    checkpoint_interval: int = 5000
    val_batches: int = 32
    grad_clip: float = 1.0
    norm_eps: float = 1e-6
    embedding_radius: float = 1.0
    init_scale: float = 0.02
    grid_size: int = 40
    sigma: float = 0.07
    max_step_bins: float = 2.95
    num_heading_bins: int = 24
    zero_step_fraction: float = 0.10
    seed: int = 7
    deterministic: bool = True
    device: str = "auto"
    output_root: str = "outputs"
    run_name: str | None = None

    def finalize(self) -> "TrainConfig":
        if self.embedding_dim is None:
            self.embedding_dim = 360 if self.model_type == "linear" else 192
        return self

    def spatial_config(self) -> SpatialConfig:
        return SpatialConfig(
            grid_size=self.grid_size,
            sigma=self.sigma,
            max_step_bins=self.max_step_bins,
            num_heading_bins=self.num_heading_bins,
            zero_step_fraction=self.zero_step_fraction,
        )


def build_model(config: TrainConfig, env: SpatialEnvironment) -> torch.nn.Module:
    if config.model_type == "linear":
        return LinearConformalModel(
            env=env,
            embedding_dim=int(config.embedding_dim),
            norm_eps=config.norm_eps,
            embedding_radius=config.embedding_radius,
            init_scale=config.init_scale,
        )
    return NonlinearConformalModel(
        env=env,
        embedding_dim=int(config.embedding_dim),
        activation=config.activation,
        norm_eps=config.norm_eps,
        embedding_radius=config.embedding_radius,
        init_scale=config.init_scale,
    )


def training_step(
    model: torch.nn.Module,
    env: SpatialEnvironment,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TrainConfig,
) -> dict[str, float]:
    model.train()
    x_idx, x_prime_idx, adjacency_targets = env.sample_reconstruction_batch(
        batch_size=config.batch_size,
        device=device,
    )
    dyn_batch = env.sample_dynamics_batch(batch_size=config.batch_size, device=device)

    outputs = model(
        x_indices=x_idx,
        x_prime_indices=x_prime_idx,
        end_positions=dyn_batch["end_positions"],
        theta=dyn_batch["theta"],
        delta_r=dyn_batch["delta_r"],
    )
    losses = compute_losses(
        outputs=outputs,
        adjacency_targets=adjacency_targets,
        lambda_dynamics=config.lambda_dynamics,
    )

    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    if config.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    optimizer.step()

    return {key: float(value.item()) for key, value in losses.items()}


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    env: SpatialEnvironment,
    device: torch.device,
    config: TrainConfig,
) -> dict[str, float]:
    model.eval()
    aggregates = {
        "total": 0.0,
        "reconstruction": 0.0,
        "dynamics": 0.0,
        "mean_delta_norm": 0.0,
        "mean_scale": 0.0,
        "mean_derivative_norm": 0.0,
    }

    for _ in range(config.val_batches):
        x_idx, x_prime_idx, adjacency_targets = env.sample_reconstruction_batch(
            batch_size=config.batch_size,
            device=device,
        )
        dyn_batch = env.sample_dynamics_batch(batch_size=config.batch_size, device=device)
        outputs = model(
            x_indices=x_idx,
            x_prime_indices=x_prime_idx,
            end_positions=dyn_batch["end_positions"],
            theta=dyn_batch["theta"],
            delta_r=dyn_batch["delta_r"],
        )
        losses = compute_losses(
            outputs=outputs,
            adjacency_targets=adjacency_targets,
            lambda_dynamics=config.lambda_dynamics,
        )
        for key in aggregates:
            aggregates[key] += float(losses[key].item())

    return {key: value / config.val_batches for key, value in aggregates.items()}


def plot_history(history: dict[str, list[float]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["step"], history["train_total"], label="Train total")
    axes[0].plot(history["step"], history["val_total"], label="Val total")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["step"], history["train_reconstruction"], label="Train L0")
    axes[1].plot(history["step"], history["val_reconstruction"], label="Val L0")
    axes[1].plot(history["step"], history["train_dynamics"], label="Train L1")
    axes[1].plot(history["step"], history["val_dynamics"], label="Val L1")
    axes[1].set_title("Loss Components")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=220)
    plt.close(fig)


def train_model(
    model: torch.nn.Module,
    env: SpatialEnvironment,
    device: torch.device,
    config: TrainConfig,
    output_dir: Path,
) -> tuple[dict[str, list[float]], Path]:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = {
        "step": [],
        "train_total": [],
        "train_reconstruction": [],
        "train_dynamics": [],
        "val_total": [],
        "val_reconstruction": [],
        "val_dynamics": [],
    }
    best_val = float("inf")
    best_path = output_dir / "best_model.pt"

    running_metrics: list[dict[str, float]] = []
    for step in range(1, config.train_steps + 1):
        metrics = training_step(model, env, optimizer, device, config)
        running_metrics.append(metrics)

        if step % config.log_interval == 0:
            averaged = {
                key: sum(item[key] for item in running_metrics) / len(running_metrics)
                for key in running_metrics[0]
            }
            print(
                f"step {step:06d} | total={averaged['total']:.6f} | "
                f"L0={averaged['reconstruction']:.6f} | "
                f"L1={averaged['dynamics']:.6f} | "
                f"scale={averaged['mean_scale']:.4f}"
            )
            running_metrics.clear()

        if step % config.eval_interval == 0 or step == config.train_steps:
            val_metrics = evaluate_model(model, env, device, config)
            history["step"].append(step)
            history["train_total"].append(metrics["total"])
            history["train_reconstruction"].append(metrics["reconstruction"])
            history["train_dynamics"].append(metrics["dynamics"])
            history["val_total"].append(val_metrics["total"])
            history["val_reconstruction"].append(val_metrics["reconstruction"])
            history["val_dynamics"].append(val_metrics["dynamics"])

            print(
                f"[eval] step {step:06d} | val_total={val_metrics['total']:.6f} | "
                f"val_L0={val_metrics['reconstruction']:.6f} | "
                f"val_L1={val_metrics['dynamics']:.6f}"
            )

            if val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                save_checkpoint(
                    path=best_path,
                    model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    config=asdict(config),
                    metrics=val_metrics,
                )

        if step % config.checkpoint_interval == 0:
            save_checkpoint(
                path=output_dir / f"checkpoint_step_{step:06d}.pt",
                model_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                config=asdict(config),
                metrics={"step": step},
            )

    write_json(output_dir / "training_history.json", history)
    plot_history(history, output_dir)
    return history, best_path
