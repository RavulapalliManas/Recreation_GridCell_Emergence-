from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from analysis.grid_metrics import fft_power_spectrum, gridness_score, summarize_fft_peaks
from analysis.manifold import pca_projection, spectral_projection
from analysis.path_integration import PathIntegrationResult


def plot_unit_panel(
    maps: np.ndarray,
    indices: np.ndarray,
    output_path: Path,
    title: str,
    cmap: str = "viridis",
) -> None:
    cols = min(4, len(indices))
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, index in zip(axes, indices):
        image = ax.imshow(maps[index], origin="lower", cmap=cmap)
        ax.set_title(f"Unit {index}")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[len(indices) :]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_autocorr_and_fft(
    rate_maps: np.ndarray,
    grid_scores: np.ndarray,
    autocorrs: list[np.ndarray],
    fft_spectra: list[np.ndarray],
    top_units: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(len(top_units), 3, figsize=(12, 3.6 * len(top_units)))
    axes = np.atleast_2d(axes)
    for row, unit in enumerate(top_units):
        ax0, ax1, ax2 = axes[row]
        rate = ax0.imshow(rate_maps[unit], origin="lower", cmap="viridis")
        ax0.set_title(f"Unit {unit} firing map")
        ax0.set_xticks([])
        ax0.set_yticks([])
        fig.colorbar(rate, ax=ax0, fraction=0.046, pad=0.04)

        ac = ax1.imshow(autocorrs[unit], origin="lower", cmap="coolwarm")
        ax1.set_title(f"Autocorr (gridness={grid_scores[unit]:.3f})")
        ax1.set_xticks([])
        ax1.set_yticks([])
        fig.colorbar(ac, ax=ax1, fraction=0.046, pad=0.04)

        fft = ax2.imshow(fft_spectra[unit], origin="lower", cmap="magma")
        ax2.set_title("2D FFT power")
        ax2.set_xticks([])
        ax2.set_yticks([])
        fig.colorbar(fft, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_gridness_histogram(grid_scores: np.ndarray, output_path: Path, threshold: float = 0.37) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(grid_scores, bins=30, color="steelblue", edgecolor="black", alpha=0.8)
    ax.axvline(threshold, color="crimson", linestyle="--", linewidth=2, label=f"threshold={threshold}")
    ax.set_title("Gridness Score Distribution")
    ax.set_xlabel("Gridness score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_path_integration(results: list[PathIntegrationResult], output_path: Path) -> None:
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 4.5 * len(results)))
    axes = np.atleast_2d(axes)
    for row, result in enumerate(results):
        ax0, ax1 = axes[row]
        for idx in range(min(3, result.positions.shape[0])):
            ax0.plot(result.positions[idx, :, 0], result.positions[idx, :, 1], linewidth=2, alpha=0.8)
            ax0.plot(
                result.decoded_positions[idx, :, 0],
                result.decoded_positions[idx, :, 1],
                linestyle="--",
                linewidth=1.7,
                alpha=0.8,
            )
        ax0.set_title(f"{result.condition} | horizon={result.horizon}")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        ax0.set_xlim(0, 1)
        ax0.set_ylim(0, 1)
        ax0.set_aspect("equal")

        mean_error = result.errors.mean(axis=0)
        std_error = result.errors.std(axis=0)
        steps = np.arange(mean_error.shape[0])
        ax1.plot(steps, mean_error, color="black", linewidth=2)
        ax1.fill_between(steps, mean_error - std_error, mean_error + std_error, alpha=0.3)
        ax1.set_title(f"Decoding error | {result.condition}")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Euclidean error")
        ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_manifold(
    embeddings: np.ndarray,
    positions: np.ndarray,
    output_path: Path,
) -> dict[str, Any]:
    pca_coords, variance_ratio = pca_projection(embeddings, n_components=3)
    spectral_coords = spectral_projection(embeddings, n_components=3)

    fig = plt.figure(figsize=(14, 8))
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")

    sc1 = ax1.scatter(pca_coords[:, 0], pca_coords[:, 1], c=positions[:, 0], s=10, cmap="coolwarm")
    ax1.set_title("PCA colored by x")
    fig.colorbar(sc1, ax=ax1, shrink=0.8)

    sc2 = ax2.scatter(pca_coords[:, 0], pca_coords[:, 1], c=positions[:, 1], s=10, cmap="viridis")
    ax2.set_title("PCA colored by y")
    fig.colorbar(sc2, ax=ax2, shrink=0.8)

    sc3 = ax3.scatter(pca_coords[:, 0], pca_coords[:, 1], pca_coords[:, 2], c=positions[:, 0], s=8, cmap="coolwarm")
    ax3.set_title("3D PCA manifold")
    fig.colorbar(sc3, ax=ax3, shrink=0.6)

    sc4 = ax4.scatter(
        spectral_coords[:, 0],
        spectral_coords[:, 1],
        spectral_coords[:, 2],
        c=positions[:, 1],
        s=8,
        cmap="viridis",
    )
    ax4.set_title("3D spectral embedding")
    fig.colorbar(sc4, ax=ax4, shrink=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    return {"pca_variance_ratio": variance_ratio.tolist()}


def run_full_analysis(
    embedding_maps: np.ndarray,
    output_dir: Path,
    grid_threshold: float = 0.37,
) -> dict[str, Any]:
    num_units = embedding_maps.shape[0]
    autocorrs: list[np.ndarray] = []
    grid_scores = np.zeros(num_units, dtype=np.float32)
    fft_spectra: list[np.ndarray] = []
    fft_summaries = []

    for unit in range(num_units):
        grid_score, autocorr = gridness_score(embedding_maps[unit])
        grid_scores[unit] = grid_score
        autocorrs.append(autocorr)
        spectrum = fft_power_spectrum(embedding_maps[unit])
        fft_spectra.append(spectrum)
        fft_summaries.append(summarize_fft_peaks(spectrum))

    rng = np.random.default_rng(0)
    random_units = np.sort(rng.choice(num_units, size=min(8, num_units), replace=False))
    top_units = np.argsort(grid_scores)[-min(8, num_units) :][::-1]

    plot_unit_panel(embedding_maps, random_units, output_dir / "random_firing_maps.png", "Random grid-cell response maps")
    plot_autocorr_and_fft(
        rate_maps=embedding_maps,
        grid_scores=grid_scores,
        autocorrs=autocorrs,
        fft_spectra=fft_spectra,
        top_units=top_units,
        output_path=output_dir / "top_units_autocorr_fft.png",
    )
    plot_gridness_histogram(grid_scores, output_dir / "gridness_histogram.png", threshold=grid_threshold)

    summary = {
        "grid_threshold": grid_threshold,
        "mean_gridness": float(np.mean(grid_scores)),
        "fraction_above_threshold": float(np.mean(grid_scores > grid_threshold)),
        "top_units": top_units.tolist(),
        "top_gridness": grid_scores[top_units].tolist(),
        "fft_peaks_top_units": [fft_summaries[index] for index in top_units.tolist()],
    }
    with (output_dir / "grid_analysis_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary
