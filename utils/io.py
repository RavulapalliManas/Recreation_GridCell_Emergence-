from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


def prepare_run_directory(output_root: str, run_name: str | None) -> Path:
    resolved_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_root) / resolved_name
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_checkpoint(
    path: Path,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    torch.save(
        {
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer_state,
            "config": config,
            "metrics": metrics,
        },
        path,
    )
