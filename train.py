from __future__ import annotations

import argparse
from dataclasses import asdict

from training.trainer import TrainConfig, build_model, train_model
from utils.io import prepare_run_directory, write_json
from utils.reproducibility import resolve_device, set_global_seed
from utils.spatial import SpatialEnvironment


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train conformal-normalized recurrent grid-cell models."
    )
    parser.add_argument("--model-type", choices=("linear", "nonlinear"), default="linear")
    parser.add_argument("--activation", choices=("gelu", "tanh"), default="gelu")
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambda-dynamics", type=float, default=1.0)
    parser.add_argument("--train-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--checkpoint-interval", type=int, default=5000)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grid-size", type=int, default=40)
    parser.add_argument("--sigma", type=float, default=0.07)
    parser.add_argument("--max-step-bins", type=float, default=2.95)
    parser.add_argument("--num-heading-bins", type=int, default=24)
    parser.add_argument("--zero-step-fraction", type=float, default=0.10)
    parser.add_argument("--embedding-radius", type=float, default=1.0)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--quick-smoke", action="store_true")

    args = parser.parse_args()
    arg_dict = vars(args).copy()
    quick_smoke = bool(arg_dict.pop("quick_smoke"))
    config = TrainConfig(**arg_dict).finalize()

    if quick_smoke:
        config.train_steps = 80
        config.batch_size = 64
        config.eval_interval = 20
        config.log_interval = 10
        config.checkpoint_interval = 40
        config.val_batches = 4
        if config.model_type == "linear":
            config.embedding_dim = min(int(config.embedding_dim), 96)
        else:
            config.embedding_dim = min(int(config.embedding_dim), 64)

    return config


def main() -> None:
    config = parse_args()
    device = resolve_device(config.device)
    set_global_seed(config.seed, deterministic=config.deterministic)

    env = SpatialEnvironment(config.spatial_config())
    model = build_model(config, env).to(device)
    output_dir = prepare_run_directory(config.output_root, config.run_name)

    write_json(output_dir / "config.json", asdict(config))
    write_json(
        output_dir / "environment.json",
        {
            "grid_size": env.grid_size,
            "arena_size": env.arena_size,
            "bin_size": env.bin_size,
            "num_positions": env.num_positions,
            "num_heading_bins": env.config.num_heading_bins,
            "max_step_m": env.max_step,
        },
    )

    print(
        f"Training {config.model_type} model on {device} | "
        f"d={config.embedding_dim} | steps={config.train_steps}"
    )
    history, best_path = train_model(model, env, device, config, output_dir)
    print(f"Training complete. Best checkpoint: {best_path}")
    print(f"History file: {output_dir / 'training_history.json'}")
    print(f"Curves: {output_dir / 'training_curves.png'}")
    if history["val_total"]:
        print(f"Best recorded validation loss: {min(history['val_total']):.6f}")


if __name__ == "__main__":
    main()
