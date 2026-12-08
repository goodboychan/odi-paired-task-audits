#!/usr/bin/env python3
"""Analyze paired MuJoCo measured-error injection outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.layer1.aep import spearman_correlation  # noqa: E402


DEFAULT_ROLLOUT_TABLE_PATH = (
    REPO_ROOT
    / "runs/walker2d_measured_error_injection_2026-06-16"
    / "walker2d_measured_error_injection_table.csv"
)
DEFAULT_PREDICTOR_TABLE_PATH = (
    REPO_ROOT
    / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16"
    / "clip_aep_projection_predictor_table.csv"
)
DEFAULT_PROJECTION_ARRAYS_PATH = (
    REPO_ROOT
    / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16"
    / "clip_aep_projection_arrays.npz"
)
DEFAULT_CONTROLS_PATH = (
    REPO_ROOT / "runs/walker2d_intervention_controls_2026-06-16/intervention_controls_arrays.npz"
)

DEFAULT_POPULATIONS = (
    "near_marginal_horizon_valid",
    "mildly_unstable_horizon_valid",
    "unstable_horizon_valid",
    "all_horizon_valid",
)
CONTRASTS = (
    "alignment_rotated",
    "shuffled_same_norm",
    "gaussian_matched_mse",
)
INTERVENTION_CONDITIONS = (
    "real",
    "alignment_rotated",
    "shuffled_same_norm",
    "gaussian_matched_mse",
)


@dataclass(frozen=True)
class PairDelta:
    backend_id: str
    population: str
    contrast_condition: str
    state_id: int
    episode_id: int
    injection_seed: int
    local_spectral_radius: float
    alignment_log10_real_over_rotated_g: float
    real_sequence_coherent_energy: float
    real_sequence_coherent_deviation_norm: float
    real_open_loop_action_mse: float
    event_delta: float
    fixed_tau_event_delta: float
    time_delta: float
    health_margin_delta: float
    return_drop_delta: float
    terminal_deviation_delta: float
    real_event: bool
    control_event: bool
    real_time_to_boundary: float
    control_time_to_boundary: float


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p05": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


def _safe_float(value: str) -> float:
    if value == "":
        return float("nan")
    return float(value)


def load_rollout_rows(
    path: Path,
    *,
    populations: tuple[str, ...] = DEFAULT_POPULATIONS,
) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "backend_id",
            "state_id",
            "episode_id",
            "injection_seed",
            "intervention_condition",
            "physics_boundary_event",
            "fixed_scalar_event_tau_0p10",
            "time_to_boundary",
            "min_health_boundary_margin",
            "return_drop",
            "terminal_deviation_norm",
            "complete_condition_set",
            "complete_pair_censoring_valid",
            "local_spectral_radius",
            "alignment_rotation_log10_real_over_rotated_g_energy",
            "effective_sequence_coherent_energy",
            "effective_sequence_coherent_deviation_norm",
            "open_loop_action_mse",
            "horizon_open_loop_action_mse_mean",
        }
        for population in populations:
            required.add(f"population_{population}")
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        rows: list[dict[str, Any]] = []
        for row in reader:
            parsed: dict[str, Any] = dict(row)
            parsed["state_id"] = int(row["state_id"])
            parsed["episode_id"] = int(row["episode_id"])
            parsed["injection_seed"] = int(row["injection_seed"])
            parsed["physics_boundary_event"] = _parse_bool(row["physics_boundary_event"])
            parsed["fixed_scalar_event_tau_0p10"] = _parse_bool(
                row["fixed_scalar_event_tau_0p10"]
            )
            parsed["complete_condition_set"] = _parse_bool(row["complete_condition_set"])
            parsed["complete_pair_censoring_valid"] = _parse_bool(
                row["complete_pair_censoring_valid"]
            )
            parsed["time_to_boundary"] = float(row["time_to_boundary"])
            parsed["min_health_boundary_margin"] = _safe_float(
                row["min_health_boundary_margin"]
            )
            parsed["return_drop"] = float(row["return_drop"])
            parsed["terminal_deviation_norm"] = float(row["terminal_deviation_norm"])
            parsed["local_spectral_radius"] = float(row["local_spectral_radius"])
            parsed["alignment_rotation_log10_real_over_rotated_g_energy"] = _safe_float(
                row["alignment_rotation_log10_real_over_rotated_g_energy"]
            )
            parsed["effective_sequence_coherent_energy"] = _safe_float(
                row["effective_sequence_coherent_energy"]
            )
            parsed["effective_sequence_coherent_deviation_norm"] = _safe_float(
                row["effective_sequence_coherent_deviation_norm"]
            )
            parsed["open_loop_action_mse"] = _safe_float(row["open_loop_action_mse"])
            parsed["horizon_open_loop_action_mse_mean"] = _safe_float(
                row["horizon_open_loop_action_mse_mean"]
            )
            for population in populations:
                parsed[f"population_{population}"] = _parse_bool(
                    row[f"population_{population}"]
                )
            rows.append(parsed)
    if not rows:
        raise ValueError(f"{path} has no rollout rows")
    return rows


def load_predictor_join_rows(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    required = {
        "backend_id",
        "state_id",
        "raw_sequence_coherent_energy",
        "raw_sequence_coherent_deviation_norm",
        "effective_sequence_coherent_energy",
        "effective_sequence_coherent_deviation_norm",
    }
    out: dict[tuple[str, int], dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        for row in reader:
            key = (str(row["backend_id"]), int(row["state_id"]))
            out[key] = {
                "raw_sequence_coherent_energy": _safe_float(
                    row["raw_sequence_coherent_energy"]
                ),
                "raw_sequence_coherent_deviation_norm": _safe_float(
                    row["raw_sequence_coherent_deviation_norm"]
                ),
                "predictor_effective_sequence_coherent_energy": _safe_float(
                    row["effective_sequence_coherent_energy"]
                ),
                "predictor_effective_sequence_coherent_deviation_norm": _safe_float(
                    row["effective_sequence_coherent_deviation_norm"]
                ),
            }
    if not out:
        raise ValueError(f"{path} has no predictor rows")
    return out


def load_max_action_error_by_backend_state(path: Path) -> dict[tuple[str, int], float]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    if "state_id" not in arrays:
        raise ValueError(f"{path} missing state_id")
    state_ids = np.asarray(arrays["state_id"], dtype=np.int64)
    out: dict[tuple[str, int], float] = {}
    for key, value in arrays.items():
        suffix = "_real_error"
        if not key.endswith(suffix):
            continue
        backend_id = key[: -len(suffix)]
        errors = np.asarray(value, dtype=float)
        if errors.shape[0] != state_ids.shape[0]:
            raise ValueError(f"{path} array {key} length does not match state_id")
        max_abs = np.max(np.abs(errors), axis=1)
        for state_id, max_value in zip(state_ids, max_abs):
            out[(backend_id, int(state_id))] = float(max_value)
    if not out:
        raise ValueError(f"{path} has no *_real_error arrays")
    return out


def load_control_condition_metrics(
    path: Path,
) -> dict[tuple[str, str, int], dict[str, float]]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    if "state_id" not in arrays:
        raise ValueError(f"{path} missing state_id")
    state_ids = np.asarray(arrays["state_id"], dtype=np.int64)
    out: dict[tuple[str, str, int], dict[str, float]] = {}
    for condition in INTERVENTION_CONDITIONS:
        error_suffix = f"_{condition}_error"
        for key, error_value in arrays.items():
            if not key.endswith(error_suffix):
                continue
            backend_id = key[: -len(error_suffix)]
            g_key = f"{backend_id}_{condition}_gramian_energy"
            top_key = f"{backend_id}_{condition}_top_alignment_cosine"
            if g_key not in arrays or top_key not in arrays:
                raise ValueError(f"{path} missing {g_key} or {top_key}")
            errors = np.asarray(error_value, dtype=float)
            if errors.shape[0] != state_ids.shape[0]:
                raise ValueError(f"{path} array {key} length does not match state_id")
            error_norm = np.linalg.norm(errors, axis=1)
            g_energy = np.asarray(arrays[g_key], dtype=float)
            top_cosine = np.asarray(arrays[top_key], dtype=float)
            for state_id, norm, g_value, top_value in zip(
                state_ids,
                error_norm,
                g_energy,
                top_cosine,
            ):
                out[(backend_id, condition, int(state_id))] = {
                    "condition_error_norm": float(norm),
                    "condition_gramian_energy": float(g_value),
                    "condition_top_alignment_cosine": float(top_value),
                }
    if not out:
        raise ValueError(f"{path} has no condition metrics")
    return out


def load_alignment_blind_dynamics_baselines(
    path: Path,
) -> dict[tuple[str, int], dict[str, float]]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    required = {"state_id", "action_jacobian", "action_gramian", "top_eigenvalue"}
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"{path} missing arrays: {missing}")
    state_ids = np.asarray(arrays["state_id"], dtype=np.int64)
    action_jacobians = np.asarray(arrays["action_jacobian"], dtype=float)
    gramians = np.asarray(arrays["action_gramian"], dtype=float)
    top_eigenvalues = np.asarray(arrays["top_eigenvalue"], dtype=float)
    if gramians.ndim != 3 or action_jacobians.ndim != 3:
        raise ValueError("action_gramian and action_jacobian must be rank-3 arrays")
    if gramians.shape[0] != state_ids.shape[0] or action_jacobians.shape[0] != state_ids.shape[0]:
        raise ValueError("projection arrays have inconsistent state count")
    action_dim = gramians.shape[1]
    trace_per_action_dim = np.trace(gramians, axis1=1, axis2=2) / max(action_dim, 1)
    out: dict[tuple[str, int], dict[str, float]] = {}
    suffix = "_effective_error"
    for key, value in arrays.items():
        if not key.endswith(suffix):
            continue
        backend_id = key[: -len(suffix)]
        errors = np.asarray(value, dtype=float)
        if errors.shape != (state_ids.shape[0], action_dim):
            raise ValueError(f"{path} array {key} shape does not match action dimension")
        error_energy = np.sum(errors * errors, axis=1)
        one_step_effect = np.einsum("noi,ni->no", action_jacobians, errors)
        one_step_energy = np.sum(one_step_effect * one_step_effect, axis=1)
        trace_isotropic = error_energy * trace_per_action_dim
        top_eigen_bound = error_energy * np.maximum(top_eigenvalues, 0.0)
        for state_id, one_step, isotropic, top_bound in zip(
            state_ids,
            one_step_energy,
            trace_isotropic,
            top_eigen_bound,
        ):
            out[(backend_id, int(state_id))] = {
                "one_step_state_deviation_energy": float(one_step),
                "trace_isotropic_single_pulse_aep": float(isotropic),
                "top_eigen_norm_bound_aep": float(top_bound),
            }
    if not out:
        raise ValueError(f"{path} has no *_effective_error arrays")
    return out


def augment_rows_with_predictor_sources(
    rows: list[dict[str, Any]],
    *,
    predictor_table_path: Path,
    projection_arrays_path: Path,
    controls_path: Path,
) -> None:
    predictor_rows = load_predictor_join_rows(predictor_table_path)
    max_error = load_max_action_error_by_backend_state(controls_path)
    control_metrics = load_control_condition_metrics(controls_path)
    dynamics_baselines = load_alignment_blind_dynamics_baselines(projection_arrays_path)
    for row in rows:
        key = (str(row["backend_id"]), int(row["state_id"]))
        predictor = predictor_rows.get(key)
        if predictor is None:
            raise ValueError(f"predictor table missing backend/state {key}")
        if key not in max_error:
            raise ValueError(f"control arrays missing backend/state {key}")
        row.update(predictor)
        row["max_action_error"] = max_error[key]
        condition_key = (
            str(row["backend_id"]),
            str(row["intervention_condition"]),
            int(row["state_id"]),
        )
        if condition_key not in control_metrics:
            raise ValueError(f"control arrays missing backend/condition/state {condition_key}")
        row.update(control_metrics[condition_key])
        if key not in dynamics_baselines:
            raise ValueError(f"projection arrays missing backend/state {key}")
        row.update(dynamics_baselines[key])


def paired_deltas(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    contrast_condition: str,
) -> list[PairDelta]:
    groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    population_key = f"population_{population}"
    for row in rows:
        if str(row["backend_id"]) != backend_id:
            continue
        if not bool(row.get(population_key, False)):
            continue
        if not bool(row["complete_condition_set"]) or not bool(row["complete_pair_censoring_valid"]):
            continue
        key = (int(row["state_id"]), int(row["injection_seed"]))
        groups.setdefault(key, {})[str(row["intervention_condition"])] = row

    deltas: list[PairDelta] = []
    for (state_id, injection_seed), conditions in sorted(groups.items()):
        if "real" not in conditions or contrast_condition not in conditions:
            continue
        real = conditions["real"]
        control = conditions[contrast_condition]
        deltas.append(
            PairDelta(
                backend_id=backend_id,
                population=population,
                contrast_condition=contrast_condition,
                state_id=state_id,
                episode_id=int(real["episode_id"]),
                injection_seed=injection_seed,
                local_spectral_radius=float(real["local_spectral_radius"]),
                alignment_log10_real_over_rotated_g=float(
                    real["alignment_rotation_log10_real_over_rotated_g_energy"]
                ),
                real_sequence_coherent_energy=float(real["effective_sequence_coherent_energy"]),
                real_sequence_coherent_deviation_norm=float(
                    real["effective_sequence_coherent_deviation_norm"]
                ),
                real_open_loop_action_mse=float(real["open_loop_action_mse"]),
                event_delta=float(real["physics_boundary_event"])
                - float(control["physics_boundary_event"]),
                fixed_tau_event_delta=float(real["fixed_scalar_event_tau_0p10"])
                - float(control["fixed_scalar_event_tau_0p10"]),
                time_delta=float(control["time_to_boundary"]) - float(real["time_to_boundary"]),
                health_margin_delta=float(control["min_health_boundary_margin"])
                - float(real["min_health_boundary_margin"]),
                return_drop_delta=float(real["return_drop"]) - float(control["return_drop"]),
                terminal_deviation_delta=float(real["terminal_deviation_norm"])
                - float(control["terminal_deviation_norm"]),
                real_event=bool(real["physics_boundary_event"]),
                control_event=bool(control["physics_boundary_event"]),
                real_time_to_boundary=float(real["time_to_boundary"]),
                control_time_to_boundary=float(control["time_to_boundary"]),
            )
        )
    return deltas


def _normal_two_sided_p_from_z(z_value: float) -> float:
    return float(math.erfc(abs(z_value) / math.sqrt(2.0)))


def mcnemar_exact_or_normal_p(real_events: np.ndarray, control_events: np.ndarray) -> dict[str, Any]:
    real = np.asarray(real_events, dtype=bool).reshape(-1)
    control = np.asarray(control_events, dtype=bool).reshape(-1)
    if real.shape != control.shape:
        raise ValueError("real and control event arrays must share shape")
    b = int(np.sum(real & ~control))
    c = int(np.sum(~real & control))
    discordant = b + c
    if discordant == 0:
        return {"discordant_real_only": b, "discordant_control_only": c, "p_value": 1.0, "method": "none"}
    try:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(b, c), discordant, 0.5, alternative="two-sided").pvalue)
        method = "exact_binomial_mcnemar"
    except Exception:
        z_value = (abs(b - c) - 1.0) / math.sqrt(discordant)
        p_value = _normal_two_sided_p_from_z(max(0.0, z_value))
        method = "normal_mcnemar_continuity"
    return {
        "discordant_real_only": b,
        "discordant_control_only": c,
        "p_value": p_value,
        "method": method,
    }


def sign_test_p(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    positive = int(np.sum(arr > 0.0))
    negative = int(np.sum(arr < 0.0))
    nonzero = positive + negative
    if nonzero == 0:
        return {"positive": positive, "negative": negative, "p_value": 1.0, "method": "none"}
    try:
        from scipy.stats import binomtest

        p_value = float(
            binomtest(min(positive, negative), nonzero, 0.5, alternative="two-sided").pvalue
        )
        method = "exact_binomial_sign"
    except Exception:
        z_value = (abs(positive - negative) - 1.0) / math.sqrt(nonzero)
        p_value = _normal_two_sided_p_from_z(max(0.0, z_value))
        method = "normal_sign_continuity"
    return {
        "positive": positive,
        "negative": negative,
        "p_value": p_value,
        "method": method,
    }


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    rng: np.random.Generator,
    reps: int,
    statistic: str = "mean",
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    cluster_ids = np.asarray(clusters).reshape(-1)
    mask = np.isfinite(arr)
    arr = arr[mask]
    cluster_ids = cluster_ids[mask]
    if arr.size == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "bootstrap_reps": 0.0}
    unique = np.unique(cluster_ids)
    cluster_to_indices = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    if statistic == "mean":
        estimate = float(np.mean(arr))
        stat_fn = np.mean
    elif statistic == "median":
        estimate = float(np.median(arr))
        stat_fn = np.median
    else:
        raise ValueError(f"unknown statistic: {statistic}")
    if reps <= 0 or unique.size == 0:
        return {
            "estimate": estimate,
            "ci_low": estimate,
            "ci_high": estimate,
            "bootstrap_reps": 0.0,
        }
    boot = np.empty(reps, dtype=float)
    for idx in range(reps):
        sampled_clusters = rng.choice(unique, size=unique.size, replace=True)
        sampled_indices = np.concatenate([cluster_to_indices[cluster] for cluster in sampled_clusters])
        boot[idx] = float(stat_fn(arr[sampled_indices]))
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(boot, alpha / 2.0)),
        "ci_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "bootstrap_reps": float(reps),
    }


def paired_contrast_summary(
    deltas: list[PairDelta],
    *,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if not deltas:
        empty_ci = {
            "estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "bootstrap_reps": 0.0,
        }
        return {
            "pair_count": 0,
            "event_delta": dict(empty_ci),
            "fixed_tau_event_delta": dict(empty_ci),
            "time_delta_restricted_mean": dict(empty_ci),
            "time_delta_median": dict(empty_ci),
            "health_margin_delta": dict(empty_ci),
            "return_drop_delta": _stats(np.asarray([], dtype=float)),
            "terminal_deviation_delta": _stats(np.asarray([], dtype=float)),
            "mcnemar": {
                "p_value": 1.0,
                "method": "no_pairs",
                "discordant_real_only": 0,
                "discordant_control_only": 0,
            },
            "time_delta_sign_test": {
                "p_value": 1.0,
                "method": "no_pairs",
                "positive": 0,
                "negative": 0,
                "ties": 0,
            },
            "event_delta_values": _stats(np.asarray([], dtype=float)),
            "time_delta_values": _stats(np.asarray([], dtype=float)),
        }
    event_delta = np.asarray([item.event_delta for item in deltas], dtype=float)
    fixed_tau_event_delta = np.asarray([item.fixed_tau_event_delta for item in deltas], dtype=float)
    time_delta = np.asarray([item.time_delta for item in deltas], dtype=float)
    health_margin_delta = np.asarray([item.health_margin_delta for item in deltas], dtype=float)
    return_drop_delta = np.asarray([item.return_drop_delta for item in deltas], dtype=float)
    terminal_deviation_delta = np.asarray(
        [item.terminal_deviation_delta for item in deltas],
        dtype=float,
    )
    clusters = np.asarray([item.episode_id for item in deltas], dtype=np.int64)
    real_events = np.asarray([item.real_event for item in deltas], dtype=bool)
    control_events = np.asarray([item.control_event for item in deltas], dtype=bool)
    rng = np.random.default_rng(bootstrap_seed)
    return {
        "pair_count": len(deltas),
        "event_delta": cluster_bootstrap_ci(
            event_delta,
            clusters,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "fixed_tau_event_delta": cluster_bootstrap_ci(
            fixed_tau_event_delta,
            clusters,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "time_delta_restricted_mean": cluster_bootstrap_ci(
            time_delta,
            clusters,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "time_delta_median": cluster_bootstrap_ci(
            time_delta,
            clusters,
            rng=rng,
            reps=bootstrap_reps,
            statistic="median",
        ),
        "health_margin_delta": cluster_bootstrap_ci(
            health_margin_delta,
            clusters,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "return_drop_delta": _stats(return_drop_delta),
        "terminal_deviation_delta": _stats(terminal_deviation_delta),
        "mcnemar": mcnemar_exact_or_normal_p(real_events, control_events),
        "time_delta_sign_test": sign_test_p(time_delta),
        "event_delta_values": _stats(event_delta),
        "time_delta_values": _stats(time_delta),
    }


def _quantile_bin_ids(values: np.ndarray, *, bin_count: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if bin_count <= 0:
        raise ValueError("bin_count must be positive")
    finite = np.isfinite(arr)
    bins = np.full(arr.shape, -1, dtype=np.int64)
    if np.sum(finite) == 0:
        return bins
    order = np.argsort(arr[finite], kind="mergesort")
    finite_indices = np.flatnonzero(finite)[order]
    splits = np.array_split(finite_indices, bin_count)
    for idx, split in enumerate(splits):
        bins[split] = idx
    return bins


def _log10_floor(values: np.ndarray, *, floor: float = 1.0e-24) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.log10(np.maximum(arr, floor))


def covariate_values(deltas: list[PairDelta], covariate: str) -> np.ndarray:
    if covariate == "alignment_log10_real_over_rotated_g":
        return np.asarray([item.alignment_log10_real_over_rotated_g for item in deltas], dtype=float)
    if covariate == "real_log10_sequence_coherent_energy":
        return _log10_floor(
            np.asarray([item.real_sequence_coherent_energy for item in deltas], dtype=float)
        )
    if covariate == "real_log10_sequence_coherent_deviation_norm":
        return _log10_floor(
            np.asarray(
                [item.real_sequence_coherent_deviation_norm for item in deltas],
                dtype=float,
            )
        )
    if covariate == "real_log10_open_loop_action_mse":
        return _log10_floor(np.asarray([item.real_open_loop_action_mse for item in deltas], dtype=float))
    if covariate == "local_spectral_radius":
        return np.asarray([item.local_spectral_radius for item in deltas], dtype=float)
    raise ValueError(f"unknown covariate: {covariate}")


def outcome_values(deltas: list[PairDelta], outcome: str) -> np.ndarray:
    if outcome == "event_delta":
        return np.asarray([item.event_delta for item in deltas], dtype=float)
    if outcome == "time_delta":
        return np.asarray([item.time_delta for item in deltas], dtype=float)
    if outcome == "terminal_deviation_delta":
        return np.asarray([item.terminal_deviation_delta for item in deltas], dtype=float)
    raise ValueError(f"unknown outcome: {outcome}")


def standardized_linear_fit(
    covariate: np.ndarray,
    outcome: np.ndarray,
    *,
    center: float | None = None,
    scale: float | None = None,
) -> dict[str, float]:
    x = np.asarray(covariate, dtype=float).reshape(-1)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return {
            "n": float(x.size),
            "intercept": float("nan"),
            "slope_per_sd": float("nan"),
            "r2": float("nan"),
            "x_mean": float("nan"),
            "x_sd": float("nan"),
        }
    x_mean = float(np.mean(x)) if center is None else float(center)
    x_sd = float(np.std(x)) if scale is None else float(scale)
    if x_sd <= 0.0 or not np.isfinite(x_sd):
        return {
            "n": float(x.size),
            "intercept": float("nan"),
            "slope_per_sd": float("nan"),
            "r2": float("nan"),
            "x_mean": x_mean,
            "x_sd": x_sd,
        }
    z = (x - x_mean) / x_sd
    design = np.column_stack([np.ones_like(z), z])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ beta
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum((y - pred) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return {
        "n": float(x.size),
        "intercept": float(beta[0]),
        "slope_per_sd": float(beta[1]),
        "r2": r2,
        "x_mean": x_mean,
        "x_sd": x_sd,
    }


def cluster_bootstrap_linear_slope(
    covariate: np.ndarray,
    outcome: np.ndarray,
    clusters: np.ndarray,
    *,
    rng: np.random.Generator,
    reps: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    x = np.asarray(covariate, dtype=float).reshape(-1)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    cluster_ids = np.asarray(clusters).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    cluster_ids = cluster_ids[mask]
    fit = standardized_linear_fit(x, y)
    if x.size < 2 or reps <= 0 or not np.isfinite(fit["slope_per_sd"]):
        return {
            **fit,
            "slope_ci_low": fit["slope_per_sd"],
            "slope_ci_high": fit["slope_per_sd"],
            "bootstrap_reps": 0.0,
        }
    unique = np.unique(cluster_ids)
    cluster_to_indices = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    boot = np.empty(reps, dtype=float)
    for idx in range(reps):
        sampled_clusters = rng.choice(unique, size=unique.size, replace=True)
        sampled_indices = np.concatenate([cluster_to_indices[cluster] for cluster in sampled_clusters])
        sampled_fit = standardized_linear_fit(
            x[sampled_indices],
            y[sampled_indices],
            center=fit["x_mean"],
            scale=fit["x_sd"],
        )
        boot[idx] = sampled_fit["slope_per_sd"]
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return {
            **fit,
            "slope_ci_low": float("nan"),
            "slope_ci_high": float("nan"),
            "bootstrap_reps": 0.0,
        }
    return {
        **fit,
        "slope_ci_low": float(np.quantile(boot, alpha / 2.0)),
        "slope_ci_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "bootstrap_reps": float(boot.size),
    }


def top_quartile_concentration(covariate: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    x = np.asarray(covariate, dtype=float).reshape(-1)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        return {
            "top_quartile_threshold": float("nan"),
            "top_quartile_count": 0.0,
            "top_quartile_mean": float("nan"),
            "bottom_75_mean": float("nan"),
            "positive_outcome_share_in_top_quartile": float("nan"),
        }
    threshold = float(np.quantile(x, 0.75))
    top = x >= threshold
    positive_total = float(np.sum(y > 0.0))
    positive_top = float(np.sum((y > 0.0) & top))
    return {
        "top_quartile_threshold": threshold,
        "top_quartile_count": float(np.sum(top)),
        "top_quartile_mean": float(np.mean(y[top])) if np.any(top) else float("nan"),
        "bottom_75_mean": float(np.mean(y[~top])) if np.any(~top) else float("nan"),
        "positive_outcome_share_in_top_quartile": positive_top / positive_total
        if positive_total > 0.0
        else float("nan"),
    }


def state_level_regression_summary(
    deltas: list[PairDelta],
    *,
    covariates: tuple[str, ...],
    outcomes: tuple[str, ...],
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not deltas:
        return rows
    clusters = np.asarray([item.episode_id for item in deltas], dtype=np.int64)
    for covariate_idx, covariate_name in enumerate(covariates):
        x = covariate_values(deltas, covariate_name)
        for outcome_idx, outcome_name in enumerate(outcomes):
            y = outcome_values(deltas, outcome_name)
            rng = np.random.default_rng(bootstrap_seed + 7919 * covariate_idx + 104729 * outcome_idx)
            regression = cluster_bootstrap_linear_slope(
                x,
                y,
                clusters,
                rng=rng,
                reps=bootstrap_reps,
            )
            finite = np.isfinite(x) & np.isfinite(y)
            concentration = top_quartile_concentration(x, y)
            rows.append(
                {
                    "covariate": covariate_name,
                    "outcome": outcome_name,
                    "pair_count": int(np.sum(finite)),
                    "slope_per_sd": regression["slope_per_sd"],
                    "slope_ci_low": regression["slope_ci_low"],
                    "slope_ci_high": regression["slope_ci_high"],
                    "intercept": regression["intercept"],
                    "r2": regression["r2"],
                    "spearman": spearman_correlation(x[finite], y[finite])
                    if np.sum(finite) >= 2
                    else float("nan"),
                    "x_mean": regression["x_mean"],
                    "x_sd": regression["x_sd"],
                    **concentration,
                }
            )
    return rows


def dose_response_summary(
    deltas: list[PairDelta],
    *,
    bin_count: int,
) -> dict[str, Any]:
    if not deltas:
        return {"pair_count": 0, "spearman": {}, "bins": []}
    covariate = np.asarray(
        [item.alignment_log10_real_over_rotated_g for item in deltas],
        dtype=float,
    )
    event_delta = np.asarray([item.event_delta for item in deltas], dtype=float)
    time_delta = np.asarray([item.time_delta for item in deltas], dtype=float)
    finite = np.isfinite(covariate)
    bins = _quantile_bin_ids(covariate, bin_count=bin_count)
    rows: list[dict[str, Any]] = []
    for bin_id in range(bin_count):
        mask = finite & (bins == bin_id)
        values = covariate[mask]
        rows.append(
            {
                "bin_id": bin_id + 1,
                "pair_count": int(np.sum(mask)),
                "covariate_low": float(np.min(values)) if values.size else 0.0,
                "covariate_high": float(np.max(values)) if values.size else 0.0,
                "covariate_p50": float(np.median(values)) if values.size else 0.0,
                "event_delta_mean": float(np.mean(event_delta[mask])) if np.any(mask) else 0.0,
                "time_delta_mean": float(np.mean(time_delta[mask])) if np.any(mask) else 0.0,
                "time_delta_p50": float(np.median(time_delta[mask])) if np.any(mask) else 0.0,
            }
        )
    return {
        "pair_count": int(np.sum(finite)),
        "spearman": {
            "covariate_vs_event_delta": spearman_correlation(covariate[finite], event_delta[finite])
            if np.sum(finite) >= 2
            else float("nan"),
            "covariate_vs_time_delta": spearman_correlation(covariate[finite], time_delta[finite])
            if np.sum(finite) >= 2
            else float("nan"),
        },
        "bins": rows,
    }


def _condition_groups(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
) -> dict[tuple[int, int], dict[str, dict[str, Any]]]:
    population_key = f"population_{population}"
    groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        if str(row["backend_id"]) != backend_id:
            continue
        if not bool(row.get(population_key, False)):
            continue
        if not bool(row["complete_condition_set"]) or not bool(row["complete_pair_censoring_valid"]):
            continue
        key = (int(row["state_id"]), int(row["injection_seed"]))
        groups.setdefault(key, {})[str(row["intervention_condition"])] = row
    return groups


def pairwise_condition_delta_summary(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    left_condition: str,
    right_condition: str,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    groups = _condition_groups(rows, backend_id=backend_id, population=population)
    event_delta: list[float] = []
    fixed_tau_delta: list[float] = []
    time_delta: list[float] = []
    mse_delta: list[float] = []
    clusters: list[int] = []
    left_events: list[bool] = []
    right_events: list[bool] = []
    for (_state_id, _seed), conditions in sorted(groups.items()):
        if left_condition not in conditions or right_condition not in conditions:
            continue
        left = conditions[left_condition]
        right = conditions[right_condition]
        event_delta.append(float(left["physics_boundary_event"]) - float(right["physics_boundary_event"]))
        fixed_tau_delta.append(
            float(left["fixed_scalar_event_tau_0p10"])
            - float(right["fixed_scalar_event_tau_0p10"])
        )
        time_delta.append(float(right["time_to_boundary"]) - float(left["time_to_boundary"]))
        mse_delta.append(float(left["open_loop_action_mse"]) - float(right["open_loop_action_mse"]))
        clusters.append(int(left["episode_id"]))
        left_events.append(bool(left["physics_boundary_event"]))
        right_events.append(bool(right["physics_boundary_event"]))

    clusters_arr = np.asarray(clusters, dtype=np.int64)
    event_arr = np.asarray(event_delta, dtype=float)
    time_arr = np.asarray(time_delta, dtype=float)
    fixed_arr = np.asarray(fixed_tau_delta, dtype=float)
    mse_arr = np.asarray(mse_delta, dtype=float)
    rng = np.random.default_rng(bootstrap_seed)
    return {
        "pair_count": int(event_arr.size),
        "left_condition": left_condition,
        "right_condition": right_condition,
        "event_delta": cluster_bootstrap_ci(
            event_arr,
            clusters_arr,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "fixed_tau_event_delta": cluster_bootstrap_ci(
            fixed_arr,
            clusters_arr,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "time_delta_restricted_mean": cluster_bootstrap_ci(
            time_arr,
            clusters_arr,
            rng=rng,
            reps=bootstrap_reps,
            statistic="mean",
        ),
        "time_delta_values": _stats(time_arr),
        "mse_delta_abs_max": float(np.max(np.abs(mse_arr))) if mse_arr.size else 0.0,
        "mse_delta_abs_mean": float(np.mean(np.abs(mse_arr))) if mse_arr.size else 0.0,
        "mcnemar": mcnemar_exact_or_normal_p(
            np.asarray(left_events, dtype=bool),
            np.asarray(right_events, dtype=bool),
        )
        if event_arr.size
        else {"discordant_real_only": 0, "discordant_control_only": 0, "p_value": 1.0, "method": "none"},
    }


def condition_outcome_summary(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    condition: str,
) -> dict[str, float]:
    groups = _condition_groups(rows, backend_id=backend_id, population=population)
    selected = [
        conditions[condition]
        for conditions in groups.values()
        if condition in conditions
    ]
    if not selected:
        return {
            "pair_count": 0.0,
            "event_fraction": 0.0,
            "time_to_boundary_mean": 0.0,
            "time_to_boundary_p50": 0.0,
            "open_loop_action_mse_mean": 0.0,
        }
    event = np.asarray([bool(row["physics_boundary_event"]) for row in selected], dtype=bool)
    time = np.asarray([float(row["time_to_boundary"]) for row in selected], dtype=float)
    mse = np.asarray([float(row["open_loop_action_mse"]) for row in selected], dtype=float)
    return {
        "pair_count": float(len(selected)),
        "event_fraction": float(np.mean(event)),
        "time_to_boundary_mean": float(np.mean(time)),
        "time_to_boundary_p50": float(np.median(time)),
        "open_loop_action_mse_mean": float(np.mean(mse)),
    }


def mechanism_control_summary_rows(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    """Return the norm-matched mechanism-control comparisons.

    The key argument is not that `alignment_rotated` is a weaker perturbation in
    ordinary norm. It has the same open-loop norm as `real` and `shuffled`, but
    it specifically removes energy in the nominal amplifying eigenspace.
    """

    conditions = {
        condition: condition_outcome_summary(
            rows,
            backend_id=backend_id,
            population=population,
            condition=condition,
        )
        for condition in (
            "real",
            "shuffled_same_norm",
            "alignment_rotated",
            "gaussian_matched_mse",
        )
    }
    contrasts = {
        "real_minus_shuffled": pairwise_condition_delta_summary(
            rows,
            backend_id=backend_id,
            population=population,
            left_condition="real",
            right_condition="shuffled_same_norm",
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 11,
        ),
        "shuffled_minus_rotated": pairwise_condition_delta_summary(
            rows,
            backend_id=backend_id,
            population=population,
            left_condition="shuffled_same_norm",
            right_condition="alignment_rotated",
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 23,
        ),
        "real_minus_rotated": pairwise_condition_delta_summary(
            rows,
            backend_id=backend_id,
            population=population,
            left_condition="real",
            right_condition="alignment_rotated",
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + 37,
        ),
    }
    base = {
        "backend_id": backend_id,
        "population": population,
        "pair_count": int(conditions["real"]["pair_count"]),
        "real_event_fraction": conditions["real"]["event_fraction"],
        "shuffled_event_fraction": conditions["shuffled_same_norm"]["event_fraction"],
        "rotated_event_fraction": conditions["alignment_rotated"]["event_fraction"],
        "gaussian_event_fraction": conditions["gaussian_matched_mse"]["event_fraction"],
        "real_time_mean": conditions["real"]["time_to_boundary_mean"],
        "shuffled_time_mean": conditions["shuffled_same_norm"]["time_to_boundary_mean"],
        "rotated_time_mean": conditions["alignment_rotated"]["time_to_boundary_mean"],
        "real_open_loop_mse_mean": conditions["real"]["open_loop_action_mse_mean"],
        "shuffled_open_loop_mse_mean": conditions["shuffled_same_norm"][
            "open_loop_action_mse_mean"
        ],
        "rotated_open_loop_mse_mean": conditions["alignment_rotated"][
            "open_loop_action_mse_mean"
        ],
    }
    out: list[dict[str, Any]] = []
    for contrast_name, contrast in contrasts.items():
        out.append(
            {
                **base,
                "contrast": contrast_name,
                "left_condition": contrast["left_condition"],
                "right_condition": contrast["right_condition"],
                "event_delta": contrast["event_delta"]["estimate"],
                "event_delta_ci_low": contrast["event_delta"]["ci_low"],
                "event_delta_ci_high": contrast["event_delta"]["ci_high"],
                "time_delta_mean": contrast["time_delta_restricted_mean"]["estimate"],
                "time_delta_ci_low": contrast["time_delta_restricted_mean"]["ci_low"],
                "time_delta_ci_high": contrast["time_delta_restricted_mean"]["ci_high"],
                "mse_delta_abs_max": contrast["mse_delta_abs_max"],
                "mse_delta_abs_mean": contrast["mse_delta_abs_mean"],
                "mcnemar_p_value": contrast["mcnemar"]["p_value"],
                "discordant_left_only": contrast["mcnemar"]["discordant_real_only"],
                "discordant_right_only": contrast["mcnemar"]["discordant_control_only"],
                "interpretation_role": (
                    "state_locality_control"
                    if contrast_name == "real_minus_shuffled"
                    else "directional_alignment_control"
                    if contrast_name == "shuffled_minus_rotated"
                    else "primary_directional_control"
                ),
            }
        )
    return out


def roc_auc_score_from_ranks(scores: np.ndarray, labels: np.ndarray) -> float:
    score = np.asarray(scores, dtype=float).reshape(-1)
    label = np.asarray(labels, dtype=bool).reshape(-1)
    mask = np.isfinite(score)
    score = score[mask]
    label = label[mask]
    pos = score[label]
    neg = score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    pos_rank_sum = float(np.sum(ranks[: pos.size]))
    return float((pos_rank_sum - pos.size * (pos.size + 1.0) / 2.0) / (pos.size * neg.size))


def pairwise_ordering_error(scores: np.ndarray, outcomes: np.ndarray) -> float:
    score = np.asarray(scores, dtype=float).reshape(-1)
    outcome = np.asarray(outcomes, dtype=float).reshape(-1)
    mask = np.isfinite(score) & np.isfinite(outcome)
    score = score[mask]
    outcome = outcome[mask]
    if score.size < 2:
        return float("nan")
    outcome_delta = outcome[:, None] - outcome[None, :]
    score_delta = score[:, None] - score[None, :]
    comparable = np.triu(outcome_delta != 0.0, k=1)
    comparable_count = int(np.sum(comparable))
    if comparable_count == 0:
        return float("nan")
    product = outcome_delta * score_delta
    errors = float(np.sum((product < 0.0) & comparable))
    ties = 0.5 * float(np.sum((product == 0.0) & comparable))
    return float((errors + ties) / comparable_count)


def _real_condition_rows(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
) -> list[dict[str, Any]]:
    population_key = f"population_{population}"
    return [
        row
        for row in rows
        if str(row["backend_id"]) == backend_id
        and str(row["intervention_condition"]) == "real"
        and bool(row.get(population_key, False))
        and bool(row["complete_condition_set"])
        and bool(row["complete_pair_censoring_valid"])
    ]


def predictor_scores(rows: list[dict[str, Any]], predictor: str) -> np.ndarray:
    if predictor == "log10_action_mse":
        return _log10_floor(np.asarray([float(row["open_loop_action_mse"]) for row in rows], dtype=float))
    if predictor == "log10_max_action_error":
        return _log10_floor(np.asarray([float(row["max_action_error"]) for row in rows], dtype=float))
    if predictor == "log10_raw_coherent_aep":
        return _log10_floor(
            np.asarray([float(row["raw_sequence_coherent_energy"]) for row in rows], dtype=float)
        )
    if predictor == "log10_effective_coherent_aep":
        return _log10_floor(
            np.asarray(
                [
                    float(
                        row.get(
                            "predictor_effective_sequence_coherent_energy",
                            row["effective_sequence_coherent_energy"],
                        )
                    )
                    for row in rows
                ],
                dtype=float,
            )
        )
    if predictor == "log10_one_step_state_deviation_energy":
        return _log10_floor(
            np.asarray([float(row["one_step_state_deviation_energy"]) for row in rows], dtype=float)
        )
    if predictor == "log10_trace_isotropic_single_pulse_aep":
        return _log10_floor(
            np.asarray(
                [float(row["trace_isotropic_single_pulse_aep"]) for row in rows],
                dtype=float,
            )
        )
    if predictor == "log10_top_eigen_norm_bound_aep":
        return _log10_floor(
            np.asarray([float(row["top_eigen_norm_bound_aep"]) for row in rows], dtype=float)
        )
    # Backward-compatible aliases used by older local progress notes/tests.
    if predictor == "log10_open_loop_action_mse":
        return predictor_scores(rows, "log10_action_mse")
    if predictor == "log10_horizon_open_loop_action_mse_mean":
        return _log10_floor(
            np.asarray([float(row["horizon_open_loop_action_mse_mean"]) for row in rows], dtype=float)
        )
    if predictor == "log10_effective_sequence_coherent_energy":
        return predictor_scores(rows, "log10_effective_coherent_aep")
    if predictor == "log10_effective_sequence_coherent_deviation_norm":
        return _log10_floor(
            np.asarray(
                [float(row["effective_sequence_coherent_deviation_norm"]) for row in rows],
                dtype=float,
            )
        )
    if predictor == "local_spectral_radius":
        return np.asarray([float(row["local_spectral_radius"]) for row in rows], dtype=float)
    raise ValueError(f"unknown predictor: {predictor}")


def predictor_outcome_values(rows: list[dict[str, Any]], outcome: str) -> np.ndarray:
    if outcome == "physics_boundary_event":
        return np.asarray([bool(row["physics_boundary_event"]) for row in rows], dtype=bool)
    if outcome == "time_risk":
        time = np.asarray([float(row["time_to_boundary"]) for row in rows], dtype=float)
        horizon = float(np.nanmax(time)) if time.size else 0.0
        return horizon - time
    if outcome == "terminal_deviation_norm":
        return np.asarray([float(row["terminal_deviation_norm"]) for row in rows], dtype=float)
    raise ValueError(f"unknown outcome: {outcome}")


def predictor_metric_rows(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    predictors: tuple[str, ...],
    outcomes: tuple[str, ...],
) -> list[dict[str, Any]]:
    selected = _real_condition_rows(rows, backend_id=backend_id, population=population)
    out: list[dict[str, Any]] = []
    for outcome_name in outcomes:
        y = predictor_outcome_values(selected, outcome_name)
        y_float = y.astype(float) if y.dtype == bool else np.asarray(y, dtype=float)
        for predictor_name in predictors:
            score = predictor_scores(selected, predictor_name)
            out.append(
                {
                    "backend_id": backend_id,
                    "population": population,
                    "condition": "real",
                    "predictor": predictor_name,
                    "outcome": outcome_name,
                    "row_count": len(selected),
                    "event_fraction": float(np.mean(y.astype(bool)))
                    if outcome_name == "physics_boundary_event" and len(selected)
                    else float("nan"),
                    "auc": roc_auc_score_from_ranks(score, y.astype(bool))
                    if outcome_name == "physics_boundary_event"
                    else float("nan"),
                    "spearman": spearman_correlation(score, y_float)
                    if len(selected) >= 2
                    else float("nan"),
                    "ordering_error": pairwise_ordering_error(score, y_float),
                }
            )
    return out


def predictor_improvement_rows(
    metric_rows: list[dict[str, Any]],
    *,
    populations: tuple[str, ...] = DEFAULT_POPULATIONS,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    aep_name = "log10_effective_coherent_aep"
    baselines = (
        "log10_action_mse",
        "log10_max_action_error",
        "log10_raw_coherent_aep",
        "log10_one_step_state_deviation_energy",
        "log10_trace_isotropic_single_pulse_aep",
        "log10_top_eigen_norm_bound_aep",
    )
    for backend_id in sorted({str(row["backend_id"]) for row in metric_rows}):
        for population in populations:
            for outcome_name in ("physics_boundary_event",):
                rows = [
                    row
                    for row in metric_rows
                    if row["backend_id"] == backend_id
                    and row["population"] == population
                    and row["outcome"] == outcome_name
                ]
                by_predictor = {row["predictor"]: row for row in rows}
                if aep_name not in by_predictor:
                    continue
                aep = by_predictor[aep_name]
                for baseline_name in baselines:
                    if baseline_name not in by_predictor:
                        continue
                    baseline = by_predictor[baseline_name]
                    baseline_error = float(baseline["ordering_error"])
                    aep_error = float(aep["ordering_error"])
                    ordering_reduction = (
                        (baseline_error - aep_error) / baseline_error
                        if baseline_error > 0.0 and np.isfinite(baseline_error)
                        else float("nan")
                    )
                    spearman_gain = float(aep["spearman"]) - float(baseline["spearman"])
                    auc_gain = (
                        float(aep["auc"]) - float(baseline["auc"])
                        if np.isfinite(float(aep["auc"])) and np.isfinite(float(baseline["auc"]))
                        else float("nan")
                    )
                    out.append(
                        {
                            "backend_id": backend_id,
                            "population": population,
                            "outcome": outcome_name,
                            "aep_predictor": aep_name,
                            "baseline_predictor": baseline_name,
                            "row_count": int(aep["row_count"]),
                            "aep_auc": aep["auc"],
                            "baseline_auc": baseline["auc"],
                            "auc_gain": auc_gain,
                            "aep_spearman": aep["spearman"],
                            "baseline_spearman": baseline["spearman"],
                            "spearman_gain": spearman_gain,
                            "aep_ordering_error": aep_error,
                            "baseline_ordering_error": baseline_error,
                            "ordering_error_reduction": ordering_reduction,
                            "primary_metric": "auc",
                            "success_rule": (
                                "AUC gain >= 0.05 OR event ordering-error reduction >= 25%; "
                                "Spearman is secondary for binary events"
                            ),
                            "passes_auc_gain_0p05": bool(auc_gain >= 0.05)
                            if np.isfinite(auc_gain)
                            else False,
                            "secondary_spearman_gain": spearman_gain,
                            "passes_ordering_error_reduction_25pct": bool(
                                ordering_reduction >= 0.25
                            )
                            if np.isfinite(ordering_reduction)
                            else False,
                            "passes_any_fixed_predictor_success": bool(
                                (np.isfinite(auc_gain) and auc_gain >= 0.05)
                                or (
                                    np.isfinite(ordering_reduction)
                                    and ordering_reduction >= 0.25
                                )
                            ),
                            "passes_any_preregistered_predictor_success": bool(
                                (np.isfinite(auc_gain) and auc_gain >= 0.05)
                                or (
                                    np.isfinite(ordering_reduction)
                                    and ordering_reduction >= 0.25
                                )
                            ),
                        }
                    )
    return out


def _rows_for_condition(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
    condition: str,
) -> list[dict[str, Any]]:
    groups = _condition_groups(rows, backend_id=backend_id, population=population)
    return [
        conditions[condition]
        for conditions in groups.values()
        if condition in conditions
    ]


def _row_stats(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    return _stats(np.asarray([float(row[key]) for row in rows], dtype=float))


def backend_effect_decomposition_rows(
    rows: list[dict[str, Any]],
    *,
    backend_id: str,
    population: str,
) -> list[dict[str, Any]]:
    real_rows = _rows_for_condition(
        rows,
        backend_id=backend_id,
        population=population,
        condition="real",
    )
    rotated_rows = _rows_for_condition(
        rows,
        backend_id=backend_id,
        population=population,
        condition="alignment_rotated",
    )
    if not real_rows or not rotated_rows:
        return []

    real_event = np.asarray([bool(row["physics_boundary_event"]) for row in real_rows], dtype=bool)
    rotated_event = np.asarray(
        [bool(row["physics_boundary_event"]) for row in rotated_rows],
        dtype=bool,
    )
    real_return = np.asarray([float(row["return_drop"]) for row in real_rows], dtype=float)
    rotated_return = np.asarray([float(row["return_drop"]) for row in rotated_rows], dtype=float)
    real_time = np.asarray([float(row["time_to_boundary"]) for row in real_rows], dtype=float)
    rotated_time = np.asarray([float(row["time_to_boundary"]) for row in rotated_rows], dtype=float)
    g_gap = np.asarray(
        [
            float(row["alignment_rotation_log10_real_over_rotated_g_energy"])
            for row in real_rows
        ],
        dtype=float,
    )
    real_g = _row_stats(real_rows, "condition_gramian_energy")
    rotated_g = _row_stats(rotated_rows, "condition_gramian_energy")
    real_top = _row_stats(real_rows, "condition_top_alignment_cosine")
    rotated_top = _row_stats(rotated_rows, "condition_top_alignment_cosine")
    real_norm = _row_stats(real_rows, "condition_error_norm")
    rotated_norm = _row_stats(rotated_rows, "condition_error_norm")
    real_aep = _row_stats(real_rows, "effective_sequence_coherent_energy")
    rotated_aep = _row_stats(rotated_rows, "effective_sequence_coherent_energy")
    event_delta = float(np.mean(real_event) - np.mean(rotated_event))
    real_event_fraction = float(np.mean(real_event))
    rotated_event_fraction = float(np.mean(rotated_event))
    return [
        {
            "backend_id": backend_id,
            "population": population,
            "pair_count": len(real_rows),
            "real_event_fraction": real_event_fraction,
            "rotated_event_fraction": rotated_event_fraction,
            "event_delta": event_delta,
            "rotated_residual_event_fraction": rotated_event_fraction / real_event_fraction
            if real_event_fraction > 0.0
            else float("nan"),
            "real_time_to_boundary_mean": float(np.mean(real_time)),
            "rotated_time_to_boundary_mean": float(np.mean(rotated_time)),
            "time_delta_mean": float(np.mean(rotated_time - real_time)),
            "real_return_drop_p50": float(np.median(real_return)),
            "rotated_return_drop_p50": float(np.median(rotated_return)),
            "return_drop_delta_p50": float(np.median(real_return - rotated_return)),
            "return_drop_delta_mean": float(np.mean(real_return - rotated_return)),
            "real_error_norm_p50": real_norm["p50"],
            "real_error_norm_p90": real_norm["p90"],
            "real_error_norm_p99": real_norm["p99"],
            "rotated_error_norm_p50": rotated_norm["p50"],
            "rotated_error_norm_p90": rotated_norm["p90"],
            "real_top_cos_p50": real_top["p50"],
            "real_top_cos_p90": real_top["p90"],
            "rotated_top_cos_p50": rotated_top["p50"],
            "rotated_top_cos_p90": rotated_top["p90"],
            "real_g_energy_p50": real_g["p50"],
            "real_g_energy_p90": real_g["p90"],
            "real_g_energy_p99": real_g["p99"],
            "rotated_g_energy_p50": rotated_g["p50"],
            "rotated_g_energy_p90": rotated_g["p90"],
            "rotated_g_energy_p99": rotated_g["p99"],
            "rotated_over_real_g_p50": rotated_g["p50"] / real_g["p50"]
            if real_g["p50"] > 0.0
            else float("nan"),
            "rotated_over_real_g_p90": rotated_g["p90"] / real_g["p90"]
            if real_g["p90"] > 0.0
            else float("nan"),
            "log10_real_over_rotated_g_p50": float(np.nanmedian(g_gap)),
            "log10_real_over_rotated_g_p90": float(np.nanquantile(g_gap, 0.90)),
            "real_effective_coherent_aep_p50": real_aep["p50"],
            "real_effective_coherent_aep_p90": real_aep["p90"],
            "real_effective_coherent_aep_p99": real_aep["p99"],
            "rotated_effective_coherent_aep_p50": rotated_aep["p50"],
            "rotated_effective_coherent_aep_p90": rotated_aep["p90"],
            "rotated_effective_coherent_aep_p99": rotated_aep["p99"],
        }
    ]


def cross_backend_effect_gap_rows(
    decomposition_rows: list[dict[str, Any]],
    *,
    populations: tuple[str, ...] = DEFAULT_POPULATIONS,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for population in populations:
        by_backend = {
            str(row["backend_id"]): row
            for row in decomposition_rows
            if row["population"] == population
        }
        if "edgetpu_int8" not in by_backend or "hailo_int8" not in by_backend:
            continue
        edge = by_backend["edgetpu_int8"]
        hailo = by_backend["hailo_int8"]
        edge_delta = float(edge["event_delta"])
        hailo_delta = float(hailo["event_delta"])
        real_top_ratio = (
            float(hailo["real_top_cos_p50"]) / float(edge["real_top_cos_p50"])
            if float(edge["real_top_cos_p50"]) > 0.0
            else float("nan")
        )
        real_g_p90_ratio = (
            float(hailo["real_g_energy_p90"]) / float(edge["real_g_energy_p90"])
            if float(edge["real_g_energy_p90"]) > 0.0
            else float("nan")
        )
        rotated_g_p90_ratio = (
            float(hailo["rotated_g_energy_p90"]) / float(edge["rotated_g_energy_p90"])
            if float(edge["rotated_g_energy_p90"]) > 0.0
            else float("nan")
        )
        explanation = "undetermined"
        if (
            float(hailo["real_event_fraction"]) >= 0.8 * float(edge["real_event_fraction"])
            and float(hailo["rotated_event_fraction"])
            > 2.0 * float(edge["rotated_event_fraction"])
        ):
            explanation = "weaker_hailo_delta_is_rotated_residual_risk_not_lower_real_risk"
        if (
            np.isfinite(real_top_ratio)
            and 0.75 <= real_top_ratio <= 1.25
            and np.isfinite(rotated_g_p90_ratio)
            and rotated_g_p90_ratio > 2.0
        ):
            explanation += "_with_similar_top_cos_but_larger_rotated_g_tail"
        out.append(
            {
                "population": population,
                "edge_event_delta": edge_delta,
                "hailo_event_delta": hailo_delta,
                "hailo_over_edge_event_delta": hailo_delta / edge_delta
                if edge_delta > 0.0
                else float("nan"),
                "edge_real_event_fraction": edge["real_event_fraction"],
                "hailo_real_event_fraction": hailo["real_event_fraction"],
                "edge_rotated_event_fraction": edge["rotated_event_fraction"],
                "hailo_rotated_event_fraction": hailo["rotated_event_fraction"],
                "edge_rotated_residual_event_fraction": edge[
                    "rotated_residual_event_fraction"
                ],
                "hailo_rotated_residual_event_fraction": hailo[
                    "rotated_residual_event_fraction"
                ],
                "hailo_over_edge_real_top_cos_p50": real_top_ratio,
                "hailo_over_edge_real_g_energy_p90": real_g_p90_ratio,
                "hailo_over_edge_rotated_g_energy_p90": rotated_g_p90_ratio,
                "edge_return_drop_delta_p50": edge["return_drop_delta_p50"],
                "hailo_return_drop_delta_p50": hailo["return_drop_delta_p50"],
                "interpretation": explanation,
            }
        )
    return out


def _backend_ids(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted({str(row["backend_id"]) for row in rows}))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    task_family = str(summary.get("task_family", "walker2d"))
    display_populations = tuple(summary.get("populations", DEFAULT_POPULATIONS))
    lines = [
        f"# {task_family.title()} Paired Injection Analysis",
        "",
        f"- created_utc: {summary['created_utc']}",
        f"- task_family: {task_family}",
        f"- populations: {', '.join(display_populations)}",
        f"- rollout_table: {summary['inputs']['rollout_table_path']}",
        f"- predictor_table: {summary['inputs']['predictor_table_path']}",
        f"- projection_arrays: {summary['inputs']['projection_arrays_path']}",
        f"- controls_arrays: {summary['inputs']['controls_path']}",
        f"- bootstrap_reps: {summary['bootstrap']['reps']}",
        f"- bootstrap_seed: {summary['bootstrap']['seed']}",
        "- event_delta sign: real event risk minus control event risk",
        "- time_delta sign: control time_to_boundary minus real time_to_boundary",
        "- predictor comparison: primary metric is boundary-event AUC; Spearman is secondary",
        "",
        "## Primary Contrast",
        "",
        "| backend | population | n | event delta | 95% CI | McNemar p | time mean delta | 95% CI | time median delta | sign p |",
        "|---|---|---:|---:|---|---:|---:|---|---:|---:|",
    ]
    for row in summary["contrast_rows"]:
        if row["contrast_condition"] != "alignment_rotated":
            continue
        if row["population"] not in display_populations:
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | {row['pair_count']} | "
            f"{row['event_delta_estimate']:.6f} | "
            f"[{row['event_delta_ci_low']:.6f}, {row['event_delta_ci_high']:.6f}] | "
            f"{row['mcnemar_p_value']:.3e} | "
            f"{row['time_delta_mean_estimate']:.6f} | "
            f"[{row['time_delta_mean_ci_low']:.6f}, {row['time_delta_mean_ci_high']:.6f}] | "
            f"{row['time_delta_median_estimate']:.6f} | "
            f"{row['time_delta_sign_p_value']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## Alignment G-Energy Dose Response",
            "",
            "| backend | population | bin | n | log10 G gap p50 | event delta | time mean delta | time p50 delta |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["dose_response_rows"]:
        if row["population"] not in display_populations:
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | {row['bin_id']} | "
            f"{row['pair_count']} | {row['covariate_p50']:.6f} | "
            f"{row['event_delta_mean']:.6f} | "
            f"{row['time_delta_mean']:.6f} | "
            f"{row['time_delta_p50']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## State-Level Continuous Regression",
            "",
            "| backend | population | covariate | outcome | n | slope / SD | 95% CI | Spearman | top-quartile share |",
            "|---|---|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for row in summary["state_level_regression_rows"]:
        if row["population"] not in display_populations:
            continue
        if row["covariate"] not in {
            "alignment_log10_real_over_rotated_g",
            "real_log10_sequence_coherent_energy",
            "real_log10_open_loop_action_mse",
        }:
            continue
        if row["outcome"] not in {"event_delta", "time_delta"}:
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | {row['covariate']} | "
            f"{row['outcome']} | {row['pair_count']} | "
            f"{row['slope_per_sd']:.6f} | "
            f"[{row['slope_ci_low']:.6f}, {row['slope_ci_high']:.6f}] | "
            f"{row['spearman']:.6f} | "
            f"{row['positive_outcome_share_in_top_quartile']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Norm-Matched Mechanism Control",
            "",
            "| backend | population | contrast | n | real event | shuffled event | rotated event | event delta | 95% CI | time delta | MSE max diff |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for row in summary["mechanism_control_rows"]:
        if row["population"] not in display_populations:
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | {row['contrast']} | "
            f"{row['pair_count']} | "
            f"{row['real_event_fraction']:.6f} | "
            f"{row['shuffled_event_fraction']:.6f} | "
            f"{row['rotated_event_fraction']:.6f} | "
            f"{row['event_delta']:.6f} | "
            f"[{row['event_delta_ci_low']:.6f}, {row['event_delta_ci_high']:.6f}] | "
            f"{row['time_delta_mean']:.6f} | "
            f"{row['mse_delta_abs_max']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## Backend Effect Decomposition",
            "",
            "This separates weaker Hailo event deltas into real-condition risk, rotated residual risk, top-eigenvector alignment, and full-Gramian energy tails.",
            "",
            "| backend | population | real event | rotated event | event delta | rotated/real event | real top-cos p50 | rotated top-cos p50 | real G p90 | rotated G p90 | return delta p50 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["backend_effect_decomposition_rows"]:
        if row["population"] not in display_populations:
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | "
            f"{row['real_event_fraction']:.6f} | "
            f"{row['rotated_event_fraction']:.6f} | "
            f"{row['event_delta']:.6f} | "
            f"{row['rotated_residual_event_fraction']:.6f} | "
            f"{row['real_top_cos_p50']:.6f} | "
            f"{row['rotated_top_cos_p50']:.6f} | "
            f"{row['real_g_energy_p90']:.6e} | "
            f"{row['rotated_g_energy_p90']:.6e} | "
            f"{row['return_drop_delta_p50']:.6f} |"
        )
    lines.extend(
        [
            "",
            "### Cross-Backend Effect Gap",
            "",
            "| population | Edge delta | Hailo delta | Hailo/Edge delta | Edge rotated/real event | Hailo rotated/real event | Hailo/Edge real top-cos p50 | Hailo/Edge rotated G p90 | interpretation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["cross_backend_effect_gap_rows"]:
        if row["population"] not in display_populations:
            continue
        lines.append(
            "| "
            f"{row['population']} | "
            f"{row['edge_event_delta']:.6f} | "
            f"{row['hailo_event_delta']:.6f} | "
            f"{row['hailo_over_edge_event_delta']:.6f} | "
            f"{row['edge_rotated_residual_event_fraction']:.6f} | "
            f"{row['hailo_rotated_residual_event_fraction']:.6f} | "
            f"{row['hailo_over_edge_real_top_cos_p50']:.6f} | "
            f"{row['hailo_over_edge_rotated_g_energy_p90']:.6f} | "
            f"{row['interpretation']} |"
        )
    lines.extend(
        [
            "",
            "## Return-Drop Sensitivity",
            "",
            "Mean/median return-drop is intentionally secondary here. MuJoCo locomotion return is often survival-time dominated, so boundary timing changes can be large while pre-boundary return stays near zero or changes sign. This supports the preregistered use of physics-boundary events and time-to-boundary as the primary deployment-risk outcomes.",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "## Boundary-Event Predictor Comparison",
            "",
            "Primary success is fixed before this run as `physics_boundary_event` AUC gain >= 0.05 or event ordering-error reduction >= 25%. Spearman is retained only as a secondary diagnostic for the binary outcome. Stronger baselines include one-step `||B e||^2`, trace-isotropic `tr(G)/d * ||e||^2`, and top-eigen norm-bound `lambda_max(G) * ||e||^2`, which know dynamics magnitude but not the measured error's amplifying-direction alignment.",
            "",
            "| backend | population | baseline | AEP AUC | baseline AUC | AUC gain | AEP order err | baseline order err | order err reduction | secondary Spearman gain | pass |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["predictor_improvement_rows"]:
        if row["population"] not in display_populations:
            continue
        if row["outcome"] != "physics_boundary_event":
            continue
        lines.append(
            "| "
            f"{row['backend_id']} | {row['population']} | "
            f"{row['baseline_predictor']} | "
            f"{row['aep_auc']:.6f} | "
            f"{row['baseline_auc']:.6f} | "
            f"{row['auc_gain']:.6f} | "
            f"{row['aep_ordering_error']:.6f} | "
            f"{row['baseline_ordering_error']:.6f} | "
            f"{row['ordering_error_reduction']:.6f} | "
            f"{row['secondary_spearman_gain']:.6f} | "
            f"{row['passes_any_fixed_predictor_success']} |"
        )
    if summary["rho_dose_response"]:
        lines.extend(
            [
                "",
                "## Rho Dose Response",
                "",
                "| backend | near event delta | mild event delta | near time mean | mild time mean |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for backend_id, row in summary["rho_dose_response"].items():
            lines.append(
                "| "
                f"{backend_id} | "
                f"{row['near_marginal_event_delta']:.6f} | "
                f"{row['mildly_unstable_event_delta']:.6f} | "
                f"{row['near_marginal_time_delta_mean']:.6f} | "
                f"{row['mildly_unstable_time_delta_mean']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- contrast table: {summary['outputs']['contrast_table_path']}",
            f"- dose-response table: {summary['outputs']['dose_response_table_path']}",
            f"- state-level regression table: {summary['outputs']['state_level_regression_table_path']}",
            f"- mechanism-control table: {summary['outputs']['mechanism_control_table_path']}",
            f"- predictor metric table: {summary['outputs']['predictor_metric_table_path']}",
            f"- predictor improvement table: {summary['outputs']['predictor_improvement_table_path']}",
            f"- backend effect decomposition table: {summary['outputs']['backend_effect_decomposition_table_path']}",
            f"- cross-backend effect gap table: {summary['outputs']['cross_backend_effect_gap_table_path']}",
            f"- summary json: {summary['outputs']['summary_path']}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze_rollout_table(
    *,
    rollout_table_path: Path,
    predictor_table_path: Path,
    projection_arrays_path: Path,
    controls_path: Path,
    output_dir: Path,
    bootstrap_reps: int,
    bootstrap_seed: int,
    dose_bin_count: int,
    task_family: str = "walker2d",
    populations: tuple[str, ...] = DEFAULT_POPULATIONS,
) -> dict[str, Any]:
    rows = load_rollout_rows(rollout_table_path, populations=populations)
    augment_rows_with_predictor_sources(
        rows,
        predictor_table_path=predictor_table_path,
        projection_arrays_path=projection_arrays_path,
        controls_path=controls_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    contrast_rows: list[dict[str, Any]] = []
    dose_response_rows: list[dict[str, Any]] = []
    state_level_regression_rows: list[dict[str, Any]] = []
    mechanism_control_rows: list[dict[str, Any]] = []
    predictor_metric_table_rows: list[dict[str, Any]] = []
    backend_effect_decomposition_table_rows: list[dict[str, Any]] = []
    nested: dict[str, dict[str, dict[str, Any]]] = {}

    for backend_id in _backend_ids(rows):
        nested[backend_id] = {}
        for population in populations:
            nested[backend_id][population] = {}
            effect_rows = backend_effect_decomposition_rows(
                rows,
                backend_id=backend_id,
                population=population,
            )
            nested[backend_id][population]["backend_effect_decomposition"] = effect_rows
            backend_effect_decomposition_table_rows.extend(effect_rows)
            mechanism_rows = mechanism_control_summary_rows(
                rows,
                backend_id=backend_id,
                population=population,
                bootstrap_reps=bootstrap_reps,
                bootstrap_seed=bootstrap_seed
                + 60611
                + len(mechanism_control_rows) * 1009,
            )
            nested[backend_id][population]["norm_matched_mechanism_control"] = mechanism_rows
            mechanism_control_rows.extend(mechanism_rows)
            predictor_rows = predictor_metric_rows(
                rows,
                backend_id=backend_id,
                population=population,
                predictors=(
                    "log10_action_mse",
                    "log10_max_action_error",
                    "log10_raw_coherent_aep",
                    "log10_one_step_state_deviation_energy",
                    "log10_trace_isotropic_single_pulse_aep",
                    "log10_top_eigen_norm_bound_aep",
                    "log10_effective_coherent_aep",
                ),
                outcomes=("physics_boundary_event",),
            )
            nested[backend_id][population]["predictor_metrics"] = predictor_rows
            predictor_metric_table_rows.extend(predictor_rows)
            for contrast_condition in CONTRASTS:
                deltas = paired_deltas(
                    rows,
                    backend_id=backend_id,
                    population=population,
                    contrast_condition=contrast_condition,
                )
                contrast = paired_contrast_summary(
                    deltas,
                    bootstrap_reps=bootstrap_reps,
                    bootstrap_seed=bootstrap_seed
                    + len(contrast_rows) * 1009
                    + len(deltas),
                )
                nested[backend_id][population][contrast_condition] = contrast
                contrast_rows.append(
                    {
                        "backend_id": backend_id,
                        "population": population,
                        "contrast": f"real_minus_{contrast_condition}",
                        "contrast_condition": contrast_condition,
                        "pair_count": int(contrast["pair_count"]),
                        "event_delta_estimate": contrast["event_delta"]["estimate"],
                        "event_delta_ci_low": contrast["event_delta"]["ci_low"],
                        "event_delta_ci_high": contrast["event_delta"]["ci_high"],
                        "fixed_tau_event_delta_estimate": contrast[
                            "fixed_tau_event_delta"
                        ]["estimate"],
                        "fixed_tau_event_delta_ci_low": contrast[
                            "fixed_tau_event_delta"
                        ]["ci_low"],
                        "fixed_tau_event_delta_ci_high": contrast[
                            "fixed_tau_event_delta"
                        ]["ci_high"],
                        "mcnemar_p_value": contrast["mcnemar"]["p_value"],
                        "mcnemar_method": contrast["mcnemar"]["method"],
                        "discordant_real_only": contrast["mcnemar"][
                            "discordant_real_only"
                        ],
                        "discordant_control_only": contrast["mcnemar"][
                            "discordant_control_only"
                        ],
                        "time_delta_mean_estimate": contrast[
                            "time_delta_restricted_mean"
                        ]["estimate"],
                        "time_delta_mean_ci_low": contrast[
                            "time_delta_restricted_mean"
                        ]["ci_low"],
                        "time_delta_mean_ci_high": contrast[
                            "time_delta_restricted_mean"
                        ]["ci_high"],
                        "time_delta_median_estimate": contrast["time_delta_median"][
                            "estimate"
                        ],
                        "time_delta_median_ci_low": contrast["time_delta_median"][
                            "ci_low"
                        ],
                        "time_delta_median_ci_high": contrast["time_delta_median"][
                            "ci_high"
                        ],
                        "health_margin_delta_estimate": contrast[
                            "health_margin_delta"
                        ]["estimate"],
                        "health_margin_delta_ci_low": contrast[
                            "health_margin_delta"
                        ]["ci_low"],
                        "health_margin_delta_ci_high": contrast[
                            "health_margin_delta"
                        ]["ci_high"],
                        "time_delta_sign_p_value": contrast["time_delta_sign_test"][
                            "p_value"
                        ],
                        "time_delta_sign_method": contrast["time_delta_sign_test"][
                            "method"
                        ],
                        "return_drop_delta_p50": contrast["return_drop_delta"]["p50"],
                        "return_drop_delta_p90": contrast["return_drop_delta"]["p90"],
                        "terminal_deviation_delta_p50": contrast[
                            "terminal_deviation_delta"
                        ]["p50"],
                        "terminal_deviation_delta_p90": contrast[
                            "terminal_deviation_delta"
                        ]["p90"],
                    }
                )

                if contrast_condition == "alignment_rotated":
                    dose = dose_response_summary(deltas, bin_count=dose_bin_count)
                    nested[backend_id][population]["alignment_rotation_dose_response"] = dose
                    for dose_row in dose["bins"]:
                        dose_response_rows.append(
                            {
                                "backend_id": backend_id,
                                "population": population,
                                **dose_row,
                                "spearman_covariate_vs_event_delta": dose[
                                    "spearman"
                                ].get("covariate_vs_event_delta", float("nan")),
                                "spearman_covariate_vs_time_delta": dose[
                                    "spearman"
                                ].get("covariate_vs_time_delta", float("nan")),
                            }
                        )
                    regression_rows = state_level_regression_summary(
                        deltas,
                        covariates=(
                            "alignment_log10_real_over_rotated_g",
                            "real_log10_sequence_coherent_energy",
                            "real_log10_sequence_coherent_deviation_norm",
                            "real_log10_open_loop_action_mse",
                            "local_spectral_radius",
                        ),
                        outcomes=(
                            "event_delta",
                            "time_delta",
                            "terminal_deviation_delta",
                        ),
                        bootstrap_reps=bootstrap_reps,
                        bootstrap_seed=bootstrap_seed
                        + 31337
                        + len(state_level_regression_rows) * 1009
                        + len(deltas),
                    )
                    nested[backend_id][population][
                        "state_level_continuous_regression"
                    ] = regression_rows
                    for regression_row in regression_rows:
                        state_level_regression_rows.append(
                            {
                                "backend_id": backend_id,
                                "population": population,
                                **regression_row,
                            }
                        )

    rho_dose_response: dict[str, Any] = {}
    if {
        "near_marginal_horizon_valid",
        "mildly_unstable_horizon_valid",
    }.issubset(set(populations)):
        for backend_id in _backend_ids(rows):
            near = nested[backend_id]["near_marginal_horizon_valid"]["alignment_rotated"]
            mild = nested[backend_id]["mildly_unstable_horizon_valid"]["alignment_rotated"]
            rho_dose_response[backend_id] = {
                "near_marginal_event_delta": near["event_delta"]["estimate"],
                "mildly_unstable_event_delta": mild["event_delta"]["estimate"],
                "event_delta_growth": mild["event_delta"]["estimate"] - near["event_delta"]["estimate"],
                "near_marginal_time_delta_mean": near["time_delta_restricted_mean"]["estimate"],
                "mildly_unstable_time_delta_mean": mild["time_delta_restricted_mean"]["estimate"],
                "time_delta_growth": mild["time_delta_restricted_mean"]["estimate"]
                - near["time_delta_restricted_mean"]["estimate"],
                "expected_order": (
                    mild["event_delta"]["estimate"] >= near["event_delta"]["estimate"]
                    and mild["time_delta_restricted_mean"]["estimate"]
                    >= near["time_delta_restricted_mean"]["estimate"]
                ),
            }

    output_stem = f"{task_family}_paired_analysis"
    contrast_table = output_dir / f"{task_family}_paired_contrast_table.csv"
    dose_table = output_dir / f"{task_family}_alignment_dose_response_table.csv"
    regression_table = output_dir / f"{task_family}_state_level_regression_table.csv"
    mechanism_table = output_dir / f"{task_family}_norm_matched_mechanism_control_table.csv"
    predictor_metric_table = output_dir / f"{task_family}_boundary_event_predictor_metric_table.csv"
    predictor_improvement_table = (
        output_dir / f"{task_family}_boundary_event_predictor_improvement_table.csv"
    )
    backend_effect_decomposition_table = (
        output_dir / f"{task_family}_backend_effect_decomposition_table.csv"
    )
    cross_backend_effect_gap_table = output_dir / f"{task_family}_cross_backend_effect_gap_table.csv"
    predictor_improvement_table_rows = predictor_improvement_rows(
        predictor_metric_table_rows,
        populations=populations,
    )
    cross_backend_effect_gap_table_rows = cross_backend_effect_gap_rows(
        backend_effect_decomposition_table_rows,
        populations=populations,
    )
    _write_csv(contrast_table, contrast_rows)
    _write_csv(dose_table, dose_response_rows)
    _write_csv(regression_table, state_level_regression_rows)
    _write_csv(mechanism_table, mechanism_control_rows)
    _write_csv(predictor_metric_table, predictor_metric_table_rows)
    _write_csv(predictor_improvement_table, predictor_improvement_table_rows)
    _write_csv(backend_effect_decomposition_table, backend_effect_decomposition_table_rows)
    _write_csv(cross_backend_effect_gap_table, cross_backend_effect_gap_table_rows)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": f"{task_family}_paired_injection_analysis_complete",
        "task_family": task_family,
        "populations": list(populations),
        "inputs": {
            "rollout_table_path": rollout_table_path,
            "rollout_table_hash": _sha256_file(rollout_table_path),
            "predictor_table_path": predictor_table_path,
            "predictor_table_hash": _sha256_file(predictor_table_path),
            "projection_arrays_path": projection_arrays_path,
            "projection_arrays_hash": _sha256_file(projection_arrays_path),
            "controls_path": controls_path,
            "controls_hash": _sha256_file(controls_path),
        },
        "bootstrap": {
            "reps": int(bootstrap_reps),
            "seed": int(bootstrap_seed),
            "cluster": "episode_id",
            "reason": "episode-level cluster bootstrap preserves within-trajectory dependence",
        },
        "estimands": {
            "event_delta": "P(real physics boundary event) - P(control physics boundary event)",
            "time_delta": "restricted time_to_boundary(control) - restricted time_to_boundary(real), H-censored",
            "health_margin_delta": (
                "minimum signed health margin(control) - minimum signed health margin(real); "
                "positive values mean the real field consumes more health margin"
            ),
            "fixed_tau_event_delta": "scalar tau=0.10 sensitivity only",
            "primary_contrast": "real_minus_alignment_rotated",
            "secondary_contrasts": [
                "real_minus_shuffled_same_norm",
                "real_minus_gaussian_matched_mse",
            ],
        },
        "predictor_preregistration": {
            "primary_outcome": "physics_boundary_event",
            "primary_metric": "AUC",
            "primary_contrast": "log10_effective_coherent_aep minus open-loop predictors",
            "predictors": [
                "log10_action_mse",
                "log10_max_action_error",
                "log10_raw_coherent_aep",
                "log10_one_step_state_deviation_energy",
                "log10_trace_isotropic_single_pulse_aep",
                "log10_top_eigen_norm_bound_aep",
                "log10_effective_coherent_aep",
            ],
            "success_rule": (
                "effective coherent AEP passes if AUC gain >= 0.05 over a baseline "
                "or event ordering-error reduction >= 25%; Spearman is secondary"
            ),
        },
        "contrast_rows": contrast_rows,
        "dose_response_rows": dose_response_rows,
        "state_level_regression_rows": state_level_regression_rows,
        "mechanism_control_rows": mechanism_control_rows,
        "predictor_metric_rows": predictor_metric_table_rows,
        "predictor_improvement_rows": predictor_improvement_table_rows,
        "backend_effect_decomposition_rows": backend_effect_decomposition_table_rows,
        "cross_backend_effect_gap_rows": cross_backend_effect_gap_table_rows,
        "rho_dose_response": rho_dose_response,
        "nested": nested,
        "outputs": {
            "contrast_table_path": contrast_table,
            "contrast_table_hash": _sha256_file(contrast_table),
            "dose_response_table_path": dose_table,
            "dose_response_table_hash": _sha256_file(dose_table),
            "state_level_regression_table_path": regression_table,
            "state_level_regression_table_hash": _sha256_file(regression_table),
            "mechanism_control_table_path": mechanism_table,
            "mechanism_control_table_hash": _sha256_file(mechanism_table),
            "predictor_metric_table_path": predictor_metric_table,
            "predictor_metric_table_hash": _sha256_file(predictor_metric_table),
            "predictor_improvement_table_path": predictor_improvement_table,
            "predictor_improvement_table_hash": _sha256_file(predictor_improvement_table),
            "backend_effect_decomposition_table_path": backend_effect_decomposition_table,
            "backend_effect_decomposition_table_hash": _sha256_file(
                backend_effect_decomposition_table
            ),
            "cross_backend_effect_gap_table_path": cross_backend_effect_gap_table,
            "cross_backend_effect_gap_table_hash": _sha256_file(
                cross_backend_effect_gap_table
            ),
            "summary_path": output_dir / f"{output_stem}_summary.json",
            "summary_markdown_path": output_dir / f"{output_stem}_summary.md",
        },
    }
    summary_path = output_dir / f"{output_stem}_summary.json"
    markdown_path = output_dir / f"{output_stem}_summary.md"
    _write_markdown(markdown_path, summary)
    summary["outputs"]["summary_markdown_hash"] = _sha256_file(markdown_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    # Do not embed summary_hash in the JSON itself; that would make the stored
    # value stale after the final write. Return it for the caller instead.
    summary["outputs"]["summary_hash"] = _sha256_file(summary_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-table-path", type=Path, default=DEFAULT_ROLLOUT_TABLE_PATH)
    parser.add_argument("--predictor-table-path", type=Path, default=DEFAULT_PREDICTOR_TABLE_PATH)
    parser.add_argument("--projection-arrays-path", type=Path, default=DEFAULT_PROJECTION_ARRAYS_PATH)
    parser.add_argument("--controls-path", type=Path, default=DEFAULT_CONTROLS_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs/walker2d_paired_analysis_2026-06-16",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=5103)
    parser.add_argument("--dose-bin-count", type=int, default=3)
    parser.add_argument("--task-family", default="walker2d")
    parser.add_argument(
        "--population",
        action="append",
        default=[],
        help="Population column suffix to analyze. Repeatable. Defaults to Walker2d populations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.bootstrap_reps < 0:
        parser.error("--bootstrap-reps must be non-negative")
    if args.dose_bin_count <= 0:
        parser.error("--dose-bin-count must be positive")
    populations = tuple(args.population) if args.population else DEFAULT_POPULATIONS
    summary = analyze_rollout_table(
        rollout_table_path=args.rollout_table_path,
        predictor_table_path=args.predictor_table_path,
        projection_arrays_path=args.projection_arrays_path,
        controls_path=args.controls_path,
        output_dir=args.output_dir,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        dose_bin_count=args.dose_bin_count,
        task_family=str(args.task_family),
        populations=populations,
    )
    primary_rows = [
        row
        for row in summary["contrast_rows"]
        if row["contrast_condition"] == "alignment_rotated"
        and row["population"] in set(populations)
    ]
    print(json.dumps(primary_rows, indent=2, sort_keys=True))
    print(f"wrote {summary['outputs']['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
