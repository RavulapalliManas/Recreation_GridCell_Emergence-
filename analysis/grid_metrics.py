from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, rotate


def spatial_autocorrelation(rate_map: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(rate_map, nan=0.0).astype(np.float32)
    clean = clean - clean.mean()
    fft_shape = (2 * clean.shape[0] - 1, 2 * clean.shape[1] - 1)
    spectrum = np.fft.fft2(clean, s=fft_shape)
    autocorr = np.fft.ifft2(spectrum * np.conjugate(spectrum)).real
    autocorr = np.fft.fftshift(autocorr)
    denom = np.max(np.abs(autocorr))
    if denom < 1e-8:
        return np.zeros_like(autocorr, dtype=np.float32)
    return (autocorr / denom).astype(np.float32)


def radial_profile(image: np.ndarray) -> np.ndarray:
    center_y = (image.shape[0] - 1) / 2.0
    center_x = (image.shape[1] - 1) / 2.0
    y, x = np.indices(image.shape)
    radius = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    radius_int = np.round(radius).astype(np.int32)
    sums = np.bincount(radius_int.ravel(), weights=image.ravel())
    counts = np.bincount(radius_int.ravel())
    return sums / np.maximum(counts, 1)


def estimate_annulus(autocorr: np.ndarray) -> tuple[float, float]:
    profile = radial_profile(autocorr)
    max_radius = min(len(profile) - 1, min(autocorr.shape) // 2 - 2)
    trough = None
    peak = None

    for radius in range(2, max_radius - 1):
        if profile[radius] < profile[radius - 1] and profile[radius] < profile[radius + 1]:
            trough = radius
            break
    if trough is None:
        trough = max(2, int(max_radius * 0.15))

    for radius in range(trough + 1, max_radius - 1):
        if profile[radius] > profile[radius - 1] and profile[radius] > profile[radius + 1]:
            peak = radius
            break
    if peak is None:
        peak = max(trough + 2, int(max_radius * 0.35))

    return float(trough), float(min(max_radius, peak * 1.25))


def masked_correlation(reference: np.ndarray, comparison: np.ndarray, mask: np.ndarray) -> float:
    a = reference[mask]
    b = comparison[mask]
    if a.size < 16:
        return 0.0
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    value = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(value) else float(value)


def gridness_score(rate_map: np.ndarray) -> tuple[float, np.ndarray]:
    smoothed = gaussian_filter(np.nan_to_num(rate_map, nan=0.0), sigma=1.0)
    autocorr = spatial_autocorrelation(smoothed)
    inner, outer = estimate_annulus(autocorr)
    center_y = (autocorr.shape[0] - 1) / 2.0
    center_x = (autocorr.shape[1] - 1) / 2.0
    y, x = np.indices(autocorr.shape)
    radius = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    mask = (radius >= inner) & (radius <= outer)

    rotated_corrs = {}
    for angle in (30, 60, 90, 120, 150):
        rotated = rotate(autocorr, angle=angle, reshape=False, order=1, mode="nearest")
        rotated_corrs[angle] = masked_correlation(autocorr, rotated, mask)

    score = min(rotated_corrs[60], rotated_corrs[120]) - max(
        rotated_corrs[30], rotated_corrs[90], rotated_corrs[150]
    )
    return float(score), autocorr


def fft_power_spectrum(rate_map: np.ndarray) -> np.ndarray:
    centered = np.nan_to_num(rate_map, nan=0.0).astype(np.float32)
    centered = centered - centered.mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    if power.max() > 0:
        power = power / power.max()
    return power.astype(np.float32)


def summarize_fft_peaks(power: np.ndarray, min_radius: float = 2.0, top_k: int = 6) -> dict[str, list[float]]:
    center_y = (power.shape[0] - 1) / 2.0
    center_x = (power.shape[1] - 1) / 2.0
    y, x = np.indices(power.shape)
    radius = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    masked = power.copy()
    masked[radius < min_radius] = 0.0

    flat_idx = np.argpartition(masked.ravel(), -top_k)[-top_k:]
    peak_coords = np.column_stack(np.unravel_index(flat_idx, power.shape))
    peak_values = masked.ravel()[flat_idx]

    angles = np.degrees(np.arctan2(peak_coords[:, 0] - center_y, peak_coords[:, 1] - center_x))
    radii = radius[peak_coords[:, 0], peak_coords[:, 1]]
    order = np.argsort(-peak_values)
    return {
        "peak_power": peak_values[order].tolist(),
        "peak_radius": radii[order].tolist(),
        "peak_angle_deg": angles[order].tolist(),
    }
