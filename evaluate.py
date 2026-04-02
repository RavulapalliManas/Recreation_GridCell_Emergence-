from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.path_integration import rollout_path_integration
from analysis.visualization import plot_manifold, plot_path_integration, run_full_analysis
from training.trainer import TrainConfig, build_model
from utils.reproducibility import resolve_device, set_global_seed
from utils.spatial import SpatialEnvironment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained conformal-normalized grid-cell model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-trajectories", type=int, default=32)
    parser.add_argument("--grid-threshold", type=float, default=0.37)
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, SpatialEnvironment, TrainConfig]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = TrainConfig(**checkpoint["config"]).finalize()
    env = SpatialEnvironment(config.spatial_config())
    model = build_model(config, env).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, env, config


def export_embedding_maps(model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
    grid_embedding = model.normalized_grid_embedding().detach().cpu().numpy()
    positions = np.stack(np.meshgrid(np.arange(grid_embedding.shape[1]), np.arange(grid_embedding.shape[0])), axis=-1)
    positions = positions.reshape(-1, 2).astype(np.float32)
    maps = np.moveaxis(grid_embedding, -1, 0)
    return maps, positions


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    model, env, config = load_model(checkpoint_path, device)
    set_global_seed(config.seed, deterministic=config.deterministic)

    output_dir = checkpoint_path.parent / "evaluation"
    output_dir.mkdir(exist_ok=True)

    embedding_maps, grid_positions = export_embedding_maps(model)
    analysis_summary = run_full_analysis(
        embedding_maps=embedding_maps,
        output_dir=output_dir,
        grid_threshold=args.grid_threshold,
    )

    flat_embeddings = embedding_maps.reshape(embedding_maps.shape[0], -1).T
    manifold_summary = plot_manifold(
        embeddings=flat_embeddings,
        positions=env.positions.cpu().numpy(),
        output_path=output_dir / "manifold.png",
    )

    path_results = []
    for horizon in (30, 100):
        path_results.append(
            rollout_path_integration(
                model=model,
                env=env,
                device=device,
                num_trajectories=args.num_trajectories,
                horizon=horizon,
                reencode_each_step=False,
            )
        )
        path_results.append(
            rollout_path_integration(
                model=model,
                env=env,
                device=device,
                num_trajectories=args.num_trajectories,
                horizon=horizon,
                reencode_each_step=True,
            )
        )
    plot_path_integration(path_results, output_dir / "path_integration.png")

    path_summary = {}
    for result in path_results:
        key = f"{result.condition}_{result.horizon}"
        path_summary[key] = {
            "mean_error": float(result.errors.mean()),
            "final_error": float(result.errors[:, -1].mean()),
            "max_error": float(result.errors.max()),
        }

    summary = {
        "analysis": analysis_summary,
        "manifold": manifold_summary,
        "path_integration": path_summary,
    }
    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Evaluation written to: {output_dir}")
    print(f"Top units: {analysis_summary['top_units']}")
    print(f"Fraction above gridness threshold: {analysis_summary['fraction_above_threshold']:.3f}")
    print(f"Path integration summary: {path_summary}")


if __name__ == "__main__":
    main()
