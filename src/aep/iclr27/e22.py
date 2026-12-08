"""Stored-data diagnostics for the E20/E21 FetchReach artifact family."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


BACKENDS = ("edgetpu", "hailo")
VARIANT_IDS = (
    "episode_head",
    "episode_tail",
    "even_episodes",
    "odd_episodes",
    "phase_early",
    "phase_middle",
    "phase_late",
    "fixed_random",
)


def coordinate_scale(reference: np.ndarray, *, floor: float = 1.0e-8) -> np.ndarray:
    """Return a finite per-coordinate scale for descriptive distance diagnostics."""

    values = np.asarray(reference, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("reference must be a two-dimensional panel with at least two rows")
    if not np.all(np.isfinite(values)):
        raise ValueError("reference contains non-finite values")
    if floor <= 0.0:
        raise ValueError("floor must be positive")
    scale = np.std(values, axis=0)
    return np.where(scale > floor, scale, 1.0)


def calibration_coverage(
    calibration: np.ndarray,
    measurement: np.ndarray,
    *,
    scale: np.ndarray,
    measurement_t: np.ndarray,
    early_t_max: int = 3,
) -> dict[str, float]:
    """Describe calibration support relative to an independent measurement panel."""

    calibration_values = np.asarray(calibration, dtype=np.float64)
    measurement_values = np.asarray(measurement, dtype=np.float64)
    coordinate_scales = np.asarray(scale, dtype=np.float64)
    timesteps = np.asarray(measurement_t, dtype=np.int64)
    if calibration_values.ndim != 2 or measurement_values.ndim != 2:
        raise ValueError("calibration and measurement panels must be two-dimensional")
    if calibration_values.shape[1] != measurement_values.shape[1]:
        raise ValueError("calibration and measurement dimensions differ")
    if coordinate_scales.shape != (measurement_values.shape[1],):
        raise ValueError("scale has the wrong shape")
    if timesteps.shape != (measurement_values.shape[0],):
        raise ValueError("measurement_t has the wrong shape")
    if not np.all(np.isfinite(calibration_values)) or not np.all(np.isfinite(measurement_values)):
        raise ValueError("coverage inputs contain non-finite values")
    if not np.all(np.isfinite(coordinate_scales)) or np.any(coordinate_scales <= 0.0):
        raise ValueError("scale must be finite and positive")

    standardized_calibration = calibration_values / coordinate_scales
    standardized_measurement = measurement_values / coordinate_scales
    nearest = np.min(cdist(standardized_measurement, standardized_calibration), axis=1)
    early_mask = timesteps <= early_t_max
    if not np.any(early_mask) or np.all(early_mask):
        raise ValueError("measurement panel must contain both early and non-early states")
    q01, q99 = np.quantile(calibration_values, [0.01, 0.99], axis=0)
    coordinate_covered = (measurement_values >= q01) & (measurement_values <= q99)
    mean_shift = np.linalg.norm(
        (np.mean(calibration_values, axis=0) - np.mean(measurement_values, axis=0))
        / coordinate_scales
    )
    return {
        "standardized_mean_shift_l2": float(mean_shift),
        "measurement_to_calibration_nn_mean": float(np.mean(nearest)),
        "measurement_to_calibration_nn_p90": float(np.quantile(nearest, 0.90)),
        "early_state_nn_mean": float(np.mean(nearest[early_mask])),
        "early_state_nn_p90": float(np.quantile(nearest[early_mask], 0.90)),
        "non_early_state_nn_mean": float(np.mean(nearest[~early_mask])),
        "q01_q99_coordinate_coverage": float(np.mean(coordinate_covered)),
    }


def effective_error_diagnostics(
    pi_fp32: np.ndarray,
    pi_backend: np.ndarray,
    *,
    measurement_t: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    tail_l2_threshold: float = 0.5,
    early_t_max: int = 3,
) -> dict[str, float | int]:
    """Summarize post-clipping backend error and localize its upper tail."""

    fp32 = np.asarray(pi_fp32, dtype=np.float64)
    backend = np.asarray(pi_backend, dtype=np.float64)
    timesteps = np.asarray(measurement_t, dtype=np.int64)
    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    if fp32.ndim != 2 or backend.shape != fp32.shape:
        raise ValueError("backend and FP32 actions must be aligned two-dimensional arrays")
    if timesteps.shape != (fp32.shape[0],):
        raise ValueError("measurement_t has the wrong shape")
    if low.shape != (fp32.shape[1],) or high.shape != low.shape or np.any(low >= high):
        raise ValueError("action bounds have the wrong shape or order")
    if tail_l2_threshold <= 0.0:
        raise ValueError("tail_l2_threshold must be positive")
    if not np.all(np.isfinite(fp32)) or not np.all(np.isfinite(backend)):
        raise ValueError("action panel contains non-finite values")

    effective = np.clip(backend, low, high) - np.clip(fp32, low, high)
    l2 = np.linalg.norm(effective, axis=1)
    absolute = np.abs(effective)
    tail_mask = l2 > tail_l2_threshold
    early_mask = timesteps <= early_t_max
    tail_count = int(np.sum(tail_mask))
    early_tail_count = int(np.sum(tail_mask & early_mask))
    non_early_tail_count = int(np.sum(tail_mask & ~early_mask))
    non_tail = l2[~tail_mask]
    return {
        "effective_l2_mean": float(np.mean(l2)),
        "effective_l2_p50": float(np.quantile(l2, 0.50)),
        "effective_l2_p90": float(np.quantile(l2, 0.90)),
        "effective_l2_p95": float(np.quantile(l2, 0.95)),
        "effective_l2_p99": float(np.quantile(l2, 0.99)),
        "effective_l2_max": float(np.max(l2)),
        "effective_component_abs_p99": float(np.quantile(absolute, 0.99)),
        "effective_component_abs_max": float(np.max(absolute)),
        "tail_l2_threshold": float(tail_l2_threshold),
        "tail_state_count": tail_count,
        "tail_state_fraction": float(np.mean(tail_mask)),
        "early_state_count": int(np.sum(early_mask)),
        "early_tail_state_count": early_tail_count,
        "non_early_tail_state_count": non_early_tail_count,
        "tail_state_t_max": int(np.max(timesteps[tail_mask])) if tail_count else -1,
        "tail_fraction_in_early_states": float(early_tail_count / tail_count)
        if tail_count
        else 0.0,
        "early_state_tail_fraction": float(np.mean(tail_mask[early_mask])),
        "non_early_state_tail_fraction": float(np.mean(tail_mask[~early_mask])),
        "non_tail_effective_l2_mean": float(np.mean(non_tail)) if non_tail.size else 0.0,
    }


def descriptive_spearman(
    rows: list[Mapping[str, float | int]],
    *,
    predictor: str,
    outcome: str,
) -> tuple[float, float]:
    """Compute a descriptive rank link while rejecting degenerate inputs."""

    if len(rows) < 3:
        raise ValueError("at least three rows are required")
    x = np.asarray([float(row[predictor]) for row in rows], dtype=np.float64)
    y = np.asarray([float(row[outcome]) for row in rows], dtype=np.float64)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan"), float("nan")
    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)
