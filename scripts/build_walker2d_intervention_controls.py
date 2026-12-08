#!/usr/bin/env python3
"""Build nominal-index MuJoCo intervention error controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

INTERVENTION_CONDITIONS = (
    "real",
    "alignment_rotated",
    "shuffled_same_norm",
    "gaussian_matched_mse",
)
CLIP_CLEAN_TOP_COSINE_MAX = 0.3
CLIP_HIGH_ANGLE_TOP_COSINE_MAX = 0.5
CLIP_ARTIFACT_TOP_COSINE_MIN = 0.8
MIN_DIRECTIONAL_ACTION_DIM = 2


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


def condition_rng_key(
    *,
    experiment_seed: int,
    backend_id: str,
    state_id: int | str,
    injection_seed: int,
    intervention_condition: str,
) -> str:
    payload = {
        "experiment_seed": int(experiment_seed),
        "backend_id": str(backend_id),
        "state_id": str(state_id),
        "injection_seed": int(injection_seed),
        "intervention_condition": str(intervention_condition),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _rng_from_key(key: str) -> np.random.Generator:
    digest = key.split(":", 1)[-1]
    seed = int(digest[:16], 16) % (2**63 - 1)
    return np.random.default_rng(seed)


def _canonical_eigh(gramian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (np.asarray(gramian, dtype=np.float64) + np.asarray(gramian, dtype=np.float64).T)
    values, vectors = np.linalg.eigh(sym)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    for col in range(vectors.shape[1]):
        nonzero = np.flatnonzero(np.abs(vectors[:, col]) > 1.0e-12)
        if nonzero.size and vectors[nonzero[0], col] < 0.0:
            vectors[:, col] *= -1.0
    return values, vectors


def alignment_rotate_with_nominal_gramian(error: np.ndarray, gramian: np.ndarray) -> np.ndarray:
    """Rotate an error using the nominal-index Gramian eigenspace.

    The transform is intentionally offline and nominal-indexed: it never uses
    the perturbed rollout state. Coefficients in the nominal Gramian eigenbasis
    are permuted so larger-magnitude coefficients are assigned to lower-gain
    eigendirections while the per-state L2 norm and coefficient multiset are
    preserved exactly.
    """

    vector = np.asarray(error, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("error must be a vector")
    if vector.size < 2:
        return -vector.copy()
    _values, basis = _canonical_eigh(gramian)
    coeff = basis.T @ vector
    source_order = np.argsort(np.abs(coeff))[::-1]
    target_order = np.arange(vector.size - 1, -1, -1)
    rotated_coeff = np.zeros_like(coeff)
    for target, source in zip(target_order, source_order):
        rotated_coeff[target] = coeff[source]
    return basis @ rotated_coeff


def _deranged_sources(indices: np.ndarray, key: str) -> np.ndarray:
    candidates = np.asarray(indices, dtype=np.int64)
    if candidates.size <= 1:
        return candidates.copy()
    rng = _rng_from_key(key)
    for _attempt in range(128):
        proposed = rng.permutation(candidates)
        if not np.any(proposed == candidates):
            return proposed
    return np.roll(candidates, 1)


def shuffled_same_norm_errors(
    errors: np.ndarray,
    *,
    state_ids: np.ndarray,
    key: str,
    norm_floor: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """State-locality-breaking shuffle with per-state norm preservation."""

    field = np.asarray(errors, dtype=np.float64)
    ids = np.asarray(state_ids, dtype=np.int64)
    if field.ndim != 2:
        raise ValueError("errors must have shape [state, action_dim]")
    if ids.shape != (field.shape[0],):
        raise ValueError("state_ids shape does not match errors")

    norms = np.linalg.norm(field, axis=1)
    source_indices = np.arange(field.shape[0], dtype=np.int64)
    candidates = np.flatnonzero(norms > norm_floor)
    if candidates.size > 1:
        source_indices[candidates] = _deranged_sources(candidates, key)

    shuffled = np.zeros_like(field)
    source_norms = norms[source_indices]
    scale = np.divide(norms, source_norms, out=np.zeros_like(norms), where=source_norms > norm_floor)
    shuffled = field[source_indices] * scale[:, None]
    shuffled[norms <= norm_floor] = 0.0
    return shuffled, ids[source_indices]


def gaussian_matched_mse_errors(
    errors: np.ndarray,
    *,
    key: str,
    norm_floor: float = 1.0e-12,
) -> np.ndarray:
    field = np.asarray(errors, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError("errors must have shape [state, action_dim]")
    rng = _rng_from_key(key)
    draws = rng.normal(size=field.shape)
    draw_norms = np.linalg.norm(draws, axis=1)
    target_norms = np.linalg.norm(field, axis=1)
    scale = np.divide(
        target_norms,
        draw_norms,
        out=np.zeros_like(target_norms),
        where=draw_norms > norm_floor,
    )
    matched = draws * scale[:, None]
    matched[target_norms <= norm_floor] = 0.0
    return matched


def gramian_energy(errors: np.ndarray, gramians: np.ndarray) -> np.ndarray:
    return np.einsum("ni,nij,nj->n", errors, gramians, errors)


def top_alignment_cosine(errors: np.ndarray, gramians: np.ndarray, norm_floor: float = 1.0e-12) -> np.ndarray:
    top_vectors = np.zeros_like(errors, dtype=np.float64)
    for idx, gramian in enumerate(gramians):
        _values, basis = _canonical_eigh(gramian)
        top_vectors[idx] = basis[:, 0]
    norms = np.linalg.norm(errors, axis=1)
    projection = np.abs(np.einsum("ni,ni->n", errors, top_vectors))
    return np.divide(projection, norms, out=np.zeros_like(norms), where=norms > norm_floor)


def alignment_rotation_energy_contrast(
    *,
    real_gramian_energy: np.ndarray,
    rotated_gramian_energy: np.ndarray,
    energy_floor: float = 1.0e-24,
) -> dict[str, np.ndarray]:
    real = np.asarray(real_gramian_energy, dtype=np.float64)
    rotated = np.asarray(rotated_gramian_energy, dtype=np.float64)
    if real.shape != rotated.shape:
        raise ValueError("real and rotated Gramian energies must have the same shape")
    if energy_floor <= 0.0:
        raise ValueError("energy_floor must be positive")
    survival = np.divide(rotated, real, out=np.ones_like(real), where=real > energy_floor)
    reduction = 1.0 - survival
    log10_real_over_rotated = np.log10(
        (np.maximum(real, energy_floor)) / (np.maximum(rotated, energy_floor))
    )
    return {
        "rotated_over_real_g_energy": survival,
        "g_energy_reduction_fraction": reduction,
        "log10_real_over_rotated_g_energy": log10_real_over_rotated,
    }


def contrast_detectability_summary(
    *,
    real_gramian_energy: np.ndarray,
    rotated_gramian_energy: np.ndarray,
    strata: dict[str, np.ndarray],
    energy_floor: float = 1.0e-24,
) -> dict[str, Any]:
    """Summarize whether real-vs-rotated contrast survives clipping by stratum."""

    real = np.asarray(real_gramian_energy, dtype=np.float64)
    rotated = np.asarray(rotated_gramian_energy, dtype=np.float64)
    if real.shape != rotated.shape:
        raise ValueError("real and rotated Gramian energies must have the same shape")
    if energy_floor <= 0.0:
        raise ValueError("energy_floor must be positive")

    ratio = np.divide(rotated, real, out=np.ones_like(real), where=real > energy_floor)
    log10_real_over_rotated = np.log10(
        np.maximum(real, energy_floor) / np.maximum(rotated, energy_floor)
    )
    result: dict[str, Any] = {}
    for name, mask in strata.items():
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != real.shape:
            raise ValueError(f"stratum {name} mask has shape {selected.shape}, expected {real.shape}")
        eligible = selected & (real > energy_floor)
        selected_ratio = ratio[eligible]
        selected_log10 = log10_real_over_rotated[eligible]
        result[name] = {
            "state_count": int(np.sum(selected)),
            "eligible_state_count": int(np.sum(eligible)),
            "eligible_fraction": (
                float(np.sum(eligible) / np.sum(selected)) if np.sum(selected) else 0.0
            ),
            "rotated_over_real_g_energy": _stats(selected_ratio),
            "log10_real_over_rotated_g_energy": _stats(selected_log10),
            "fraction_rotated_lt_0p1": (
                float(np.mean(selected_ratio < 0.1)) if selected_ratio.size else 0.0
            ),
            "fraction_rotated_lt_0p5": (
                float(np.mean(selected_ratio < 0.5)) if selected_ratio.size else 0.0
            ),
            "fraction_rotated_gt_0p9": (
                float(np.mean(selected_ratio > 0.9)) if selected_ratio.size else 0.0
            ),
        }
    return result


def build_backend_controls(
    *,
    backend_id: str,
    effective_error: np.ndarray,
    gramians: np.ndarray,
    state_ids: np.ndarray,
    experiment_seed: int,
    injection_seed: int,
    norm_floor: float = 1.0e-12,
) -> dict[str, Any]:
    errors = np.asarray(effective_error, dtype=np.float64)
    if errors.ndim != 2:
        raise ValueError("effective_error must have shape [state, action_dim]")
    if gramians.shape != (errors.shape[0], errors.shape[1], errors.shape[1]):
        raise ValueError("gramians shape must be [state, action_dim, action_dim]")
    if state_ids.shape != (errors.shape[0],):
        raise ValueError("state_ids shape does not match errors")

    global_shuffle_key = condition_rng_key(
        experiment_seed=experiment_seed,
        backend_id=backend_id,
        state_id="global_derangement",
        injection_seed=injection_seed,
        intervention_condition="shuffled_same_norm",
    )
    global_gaussian_key = condition_rng_key(
        experiment_seed=experiment_seed,
        backend_id=backend_id,
        state_id="global_gaussian",
        injection_seed=injection_seed,
        intervention_condition="gaussian_matched_mse",
    )

    controls: dict[str, np.ndarray] = {
        "real": errors.copy(),
        "alignment_rotated": np.vstack(
            [
                alignment_rotate_with_nominal_gramian(error, gramian)
                for error, gramian in zip(errors, gramians)
            ]
        ),
    }
    controls["shuffled_same_norm"], shuffled_source_state_id = shuffled_same_norm_errors(
        errors,
        state_ids=state_ids,
        key=global_shuffle_key,
        norm_floor=norm_floor,
    )
    controls["gaussian_matched_mse"] = gaussian_matched_mse_errors(
        errors,
        key=global_gaussian_key,
        norm_floor=norm_floor,
    )

    row_keys: dict[str, np.ndarray] = {}
    source_state_ids: dict[str, np.ndarray] = {}
    for condition in INTERVENTION_CONDITIONS:
        row_keys[condition] = np.asarray(
            [
                condition_rng_key(
                    experiment_seed=experiment_seed,
                    backend_id=backend_id,
                    state_id=int(state_id),
                    injection_seed=injection_seed,
                    intervention_condition=condition,
                )
                for state_id in state_ids
            ],
            dtype="<U71",
        )
        if condition == "shuffled_same_norm":
            source_state_ids[condition] = shuffled_source_state_id.astype(np.int64)
        elif condition == "gaussian_matched_mse":
            source_state_ids[condition] = np.full(state_ids.shape, -1, dtype=np.int64)
        else:
            source_state_ids[condition] = state_ids.astype(np.int64)

    return {
        "backend_id": backend_id,
        "controls": controls,
        "condition_rng_keys": row_keys,
        "control_source_state_ids": source_state_ids,
        "global_control_keys": {
            "shuffled_same_norm": global_shuffle_key,
            "gaussian_matched_mse": global_gaussian_key,
        },
    }


def classify_rollout_censoring(
    *,
    physics_boundary_crossed: np.ndarray,
    environment_terminated: np.ndarray,
    horizon: int,
) -> dict[str, Any]:
    boundary = np.asarray(physics_boundary_crossed, dtype=bool).reshape(-1)
    env_term = np.asarray(environment_terminated, dtype=bool).reshape(-1)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if boundary.shape != (horizon,) or env_term.shape != (horizon,):
        raise ValueError("physics_boundary_crossed and environment_terminated must have shape [horizon]")

    boundary_steps = np.flatnonzero(boundary) + 1
    env_steps = np.flatnonzero(env_term) + 1
    first_boundary = int(boundary_steps[0]) if boundary_steps.size else None
    first_env = int(env_steps[0]) if env_steps.size else None

    if first_boundary is not None and (first_env is None or first_boundary <= first_env):
        return {
            "physics_boundary_event": True,
            "time_to_boundary": first_boundary,
            "censored_at_horizon": False,
            "termination_reason": "physics_boundary",
            "environment_termination": False,
            "paired_censoring_valid": True,
        }
    if first_env is not None:
        return {
            "physics_boundary_event": False,
            "time_to_boundary": first_env,
            "censored_at_horizon": False,
            "termination_reason": "environment_termination",
            "environment_termination": True,
            "paired_censoring_valid": False,
        }
    return {
        "physics_boundary_event": False,
        "time_to_boundary": int(horizon),
        "censored_at_horizon": True,
        "termination_reason": "completed",
        "environment_termination": False,
        "paired_censoring_valid": True,
    }


def complete_pair_censoring_valid(outcomes: list[dict[str, Any]]) -> bool:
    required = {str(outcome.get("intervention_condition", "")) for outcome in outcomes}
    if required and required != set(INTERVENTION_CONDITIONS):
        return False
    return all(bool(outcome.get("paired_censoring_valid", False)) for outcome in outcomes)


def _backend_ids_from_arrays(arrays: dict[str, np.ndarray], error_kind: str) -> list[str]:
    suffix = f"_{error_kind}_error"
    return sorted(key[: -len(suffix)] for key in arrays if key.endswith(suffix))


def _clip_angle_stratum(cosine: float, *, saturation_heavy: bool) -> str:
    if not saturation_heavy:
        return "saturation_light"
    if cosine <= CLIP_CLEAN_TOP_COSINE_MAX:
        return "clean_heavy"
    if cosine >= CLIP_ARTIFACT_TOP_COSINE_MIN:
        return "artifact_heavy"
    return "ambiguous_heavy"


def _contrast_strata_from_arrays(
    arrays: dict[str, np.ndarray],
    state_count: int,
    *,
    backend_id: str | None = None,
) -> dict[str, np.ndarray]:
    valid = np.asarray(
        arrays.get("valid_window_mask", np.ones(state_count, dtype=bool)),
        dtype=bool,
    )
    margin_bin = np.asarray(arrays.get("margin_bin", np.full(state_count, "", dtype="<U16"))).astype(str)
    margin_subbin = np.asarray(
        arrays.get("margin_subbin", np.full(state_count, "", dtype="<U20"))
    ).astype(str)
    if "saturation_dim_count" in arrays:
        saturation_dim_count = np.asarray(arrays["saturation_dim_count"], dtype=np.int64)
    elif "nominal_saturated_dim" in arrays:
        saturation_dim_count = np.sum(np.asarray(arrays["nominal_saturated_dim"], dtype=bool), axis=1)
    else:
        saturation_dim_count = np.zeros(state_count, dtype=np.int64)
    if "nominal_saturated_dim" in arrays:
        action_dim = int(np.asarray(arrays["nominal_saturated_dim"]).shape[1])
    else:
        action_dim = 0
    effective_dim_le1 = (
        saturation_dim_count >= max(action_dim - 1, 0)
        if action_dim > 0
        else np.zeros(state_count, dtype=bool)
    )
    directional_valid = valid & ~effective_dim_le1
    saturation_light = saturation_dim_count == 0
    saturation_heavy = saturation_dim_count > 0
    high_angle_heavy = np.zeros(state_count, dtype=bool)
    clean_heavy = np.zeros(state_count, dtype=bool)
    artifact_heavy = np.zeros(state_count, dtype=bool)
    ambiguous_heavy = np.zeros(state_count, dtype=bool)
    if backend_id is not None and f"{backend_id}_clip_killed_top_cosine" in arrays:
        clip_killed_top_cosine = np.asarray(
            arrays[f"{backend_id}_clip_killed_top_cosine"],
            dtype=np.float64,
        )
        high_angle_heavy = saturation_heavy & (
            clip_killed_top_cosine <= CLIP_HIGH_ANGLE_TOP_COSINE_MAX
        )
        clean_heavy = saturation_heavy & (clip_killed_top_cosine <= CLIP_CLEAN_TOP_COSINE_MAX)
        artifact_heavy = saturation_heavy & (
            clip_killed_top_cosine >= CLIP_ARTIFACT_TOP_COSINE_MIN
        )
        ambiguous_heavy = saturation_heavy & ~(clean_heavy | artifact_heavy)
    near = margin_bin == "near_marginal"
    mildly_unstable = margin_subbin == "mildly_unstable"
    unstable = margin_bin == "unstable"
    return {
        "valid": valid,
        "directional_valid": directional_valid,
        "saturation_light": valid & saturation_light,
        "saturation_heavy": valid & saturation_heavy,
        "effective_action_dim_le1": valid & effective_dim_le1,
        "near_marginal": valid & near,
        "near_marginal_directional_valid": directional_valid & near,
        "near_marginal_saturation_light": valid & near & saturation_light,
        "near_marginal_saturation_heavy": valid & near & saturation_heavy,
        "near_marginal_high_angle_heavy": valid & near & high_angle_heavy,
        "near_marginal_high_angle_heavy_directional": (
            directional_valid & near & high_angle_heavy
        ),
        "near_marginal_clean_heavy": valid & near & clean_heavy,
        "near_marginal_clean_heavy_directional": directional_valid & near & clean_heavy,
        "near_marginal_artifact_heavy": valid & near & artifact_heavy,
        "near_marginal_ambiguous_heavy": valid & near & ambiguous_heavy,
        "near_marginal_effective_action_dim_le1": valid & near & effective_dim_le1,
        "mildly_unstable_directional_valid": directional_valid & mildly_unstable,
        "mildly_unstable_high_angle_heavy": valid & mildly_unstable & high_angle_heavy,
        "mildly_unstable_high_angle_heavy_directional": (
            directional_valid & mildly_unstable & high_angle_heavy
        ),
        "mildly_unstable_clean_heavy": valid & mildly_unstable & clean_heavy,
        "mildly_unstable_clean_heavy_directional": (
            directional_valid & mildly_unstable & clean_heavy
        ),
        "mildly_unstable_artifact_heavy": valid & mildly_unstable & artifact_heavy,
        "mildly_unstable": valid & mildly_unstable,
        "unstable": valid & unstable,
    }


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# MuJoCo Intervention Controls",
        "",
        f"- created_utc: {summary['created_utc']}",
        f"- arrays_path: {summary['inputs']['arrays_path']}",
        f"- error_kind: {summary['error_kind']}",
        f"- experiment_seed: {summary['experiment_seed']}",
        f"- injection_seed: {summary['injection_seed']}",
        "- alignment reference: nominal-index action_gramian from predictor arrays",
        "- shuffled_same_norm: same-backend state-locality shuffle, norm matched per target state",
        "- censoring policy: boundary, environment termination, and horizon censoring are separate",
        "",
        "## Condition Summary",
        "",
        "| backend | condition | norm max abs diff | G energy p50 | G energy p90 | top cosine p50 | top cosine p90 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for backend_id, conditions in summary["backends"].items():
        for condition in INTERVENTION_CONDITIONS:
            row = conditions[condition]
            lines.append(
                "| "
                f"{backend_id} | {condition} | "
                f"{row['norm_max_abs_diff_vs_real']:.6e} | "
                f"{row['gramian_energy']['p50']:.6e} | "
                f"{row['gramian_energy']['p90']:.6e} | "
                f"{row['top_alignment_cosine']['p50']:.6f} | "
                f"{row['top_alignment_cosine']['p90']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Alignment Rotation G-Energy Contrast",
            "",
            "| backend | rotated/real G p50 | rotated/real G p90 | reduction p50 | log10 real/rotated p50 | log10 real/rotated p90 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for backend_id, conditions in summary["backends"].items():
        contrast = conditions["alignment_rotation_contrast"]
        lines.append(
            "| "
            f"{backend_id} | "
            f"{contrast['rotated_over_real_g_energy']['p50']:.6e} | "
            f"{contrast['rotated_over_real_g_energy']['p90']:.6e} | "
            f"{contrast['g_energy_reduction_fraction']['p50']:.6f} | "
            f"{contrast['log10_real_over_rotated_g_energy']['p50']:.6f} | "
            f"{contrast['log10_real_over_rotated_g_energy']['p90']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Post-Clip Contrast Detectability",
            "",
            "| backend | stratum | eligible n | rotated/real G p50 | rotated/real G p90 | frac <0.1 | frac <0.5 | frac >0.9 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for backend_id, conditions in summary["backends"].items():
        detectability = conditions.get("contrast_detectability", {})
        for stratum in (
            "valid",
            "directional_valid",
            "effective_action_dim_le1",
            "near_marginal",
            "near_marginal_directional_valid",
            "near_marginal_saturation_light",
            "near_marginal_saturation_heavy",
            "near_marginal_high_angle_heavy",
            "near_marginal_high_angle_heavy_directional",
            "near_marginal_clean_heavy",
            "near_marginal_clean_heavy_directional",
            "near_marginal_artifact_heavy",
            "near_marginal_ambiguous_heavy",
            "near_marginal_effective_action_dim_le1",
            "mildly_unstable_directional_valid",
            "mildly_unstable_high_angle_heavy",
            "mildly_unstable_high_angle_heavy_directional",
            "mildly_unstable_clean_heavy",
            "mildly_unstable_clean_heavy_directional",
            "mildly_unstable_artifact_heavy",
            "mildly_unstable",
            "unstable",
        ):
            row = detectability.get(stratum)
            if not row:
                continue
            ratio = row["rotated_over_real_g_energy"]
            lines.append(
                "| "
                f"{backend_id} | {stratum} | "
                f"{row['eligible_state_count']} | "
                f"{ratio['p50']:.6e} | "
                f"{ratio['p90']:.6e} | "
                f"{row['fraction_rotated_lt_0p1']:.6f} | "
                f"{row['fraction_rotated_lt_0p5']:.6f} | "
                f"{row['fraction_rotated_gt_0p9']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Runner Contract",
            "",
            "- The rollout runner must inject these controls by nominal `state_id` and timestep.",
            "- It must not recompute alignment rotations from perturbed rollout states.",
            "- It must exclude or separately report pairs with non-boundary environment termination before H.",
            "- It must keep complete condition sets for each `backend_id x state_id x injection_seed`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_intervention_controls(
    *,
    arrays_path: Path,
    output_dir: Path,
    backend_ids: tuple[str, ...],
    experiment_seed: int,
    injection_seed: int,
    error_kind: str,
    norm_floor: float,
) -> dict[str, Any]:
    with np.load(arrays_path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    state_ids = np.asarray(arrays["state_id"], dtype=np.int64)
    gramians = np.asarray(arrays["action_gramian"], dtype=np.float64)
    if gramians.ndim != 3:
        raise ValueError("action_gramian must have shape [state, action_dim, action_dim]")
    if not backend_ids:
        backend_ids = tuple(_backend_ids_from_arrays(arrays, error_kind))
    if not backend_ids:
        raise ValueError(f"no backend arrays ending in _{error_kind}_error found")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_arrays: dict[str, np.ndarray] = {
        "state_id": state_ids,
        "episode_id": np.asarray(arrays.get("episode_id", np.zeros_like(state_ids)), dtype=np.int64),
        "t": np.asarray(arrays.get("t", np.arange(state_ids.shape[0])), dtype=np.int64),
        "valid_window_mask": np.asarray(arrays.get("valid_window_mask", np.ones_like(state_ids, dtype=bool))),
        "margin_bin": np.asarray(arrays.get("margin_bin", np.full(state_ids.shape, "", dtype="<U16"))),
        "margin_subbin": np.asarray(arrays.get("margin_subbin", np.full(state_ids.shape, "", dtype="<U20"))),
        "action_gramian": gramians,
    }
    for passthrough_key in (
        "saturation_dim_count",
        "nominal_saturated_dim",
        "local_spectral_radius",
        "top_eigenvalue",
    ):
        if passthrough_key in arrays:
            output_arrays[passthrough_key] = np.asarray(arrays[passthrough_key])
    rows: list[dict[str, Any]] = []
    backend_summary: dict[str, Any] = {}
    for backend_id in backend_ids:
        error_key = f"{backend_id}_{error_kind}_error"
        if error_key not in arrays:
            raise ValueError(f"{arrays_path} missing {error_key}")
        contrast_strata = _contrast_strata_from_arrays(
            arrays,
            state_ids.shape[0],
            backend_id=backend_id,
        )
        real_error = np.asarray(arrays[error_key], dtype=np.float64)
        built = build_backend_controls(
            backend_id=backend_id,
            effective_error=real_error,
            gramians=gramians,
            state_ids=state_ids,
            experiment_seed=experiment_seed,
            injection_seed=injection_seed,
            norm_floor=norm_floor,
        )
        backend_summary[backend_id] = {}
        real_norm = np.linalg.norm(real_error, axis=1)
        condition_g_energy: dict[str, np.ndarray] = {}
        if "saturation_dim_count" in arrays:
            saturation_dim_count = np.asarray(arrays["saturation_dim_count"], dtype=np.int64)
        elif "nominal_saturated_dim" in arrays:
            saturation_dim_count = np.sum(
                np.asarray(arrays["nominal_saturated_dim"], dtype=bool),
                axis=1,
            )
        else:
            saturation_dim_count = np.zeros(state_ids.shape[0], dtype=np.int64)
        if "nominal_saturated_dim" in arrays:
            action_dim = int(np.asarray(arrays["nominal_saturated_dim"]).shape[1])
            effective_action_dim = action_dim - saturation_dim_count
        else:
            effective_action_dim = np.full(state_ids.shape[0], -1, dtype=np.int64)
        directional_identified = effective_action_dim >= MIN_DIRECTIONAL_ACTION_DIM
        valid_window = np.asarray(
            arrays.get("valid_window_mask", np.ones_like(state_ids, dtype=bool)),
            dtype=bool,
        )
        clip_killed_top_cosine = np.asarray(
            arrays.get(
                f"{backend_id}_clip_killed_top_cosine",
                np.zeros(state_ids.shape[0], dtype=np.float64),
            ),
            dtype=np.float64,
        )
        margin_bin = np.asarray(arrays.get("margin_bin", np.full(state_ids.shape, "", dtype="<U16"))).astype(str)
        high_angle_heavy_directional = (
            valid_window
            & (margin_bin == "near_marginal")
            & (saturation_dim_count > 0)
            & (clip_killed_top_cosine <= CLIP_HIGH_ANGLE_TOP_COSINE_MAX)
            & directional_identified
        )
        output_arrays["effective_action_dim"] = effective_action_dim
        output_arrays["directional_identified"] = directional_identified
        output_arrays[
            f"{backend_id}_hopper_task_generality_primary_candidate"
        ] = high_angle_heavy_directional
        for passthrough_key in (
            f"{backend_id}_clip_killed_dim_count",
            f"{backend_id}_clip_killed_top_cosine",
            f"{backend_id}_clip_killed_top_principal_angle_rad",
        ):
            if passthrough_key in arrays:
                output_arrays[passthrough_key] = np.asarray(arrays[passthrough_key])
        for condition, errors in built["controls"].items():
            output_arrays[f"{backend_id}_{condition}_error"] = errors
            output_arrays[f"{backend_id}_{condition}_condition_rng_key"] = built[
                "condition_rng_keys"
            ][condition]
            output_arrays[f"{backend_id}_{condition}_control_source_state_id"] = built[
                "control_source_state_ids"
            ][condition]
            g_energy = gramian_energy(errors, gramians)
            condition_g_energy[condition] = g_energy
            top_cos = top_alignment_cosine(errors, gramians, norm_floor=norm_floor)
            output_arrays[f"{backend_id}_{condition}_gramian_energy"] = g_energy
            output_arrays[f"{backend_id}_{condition}_top_alignment_cosine"] = top_cos
            condition_norm = np.linalg.norm(errors, axis=1)
            backend_summary[backend_id][condition] = {
                "gramian_energy": _stats(g_energy),
                "top_alignment_cosine": _stats(top_cos),
                "norm_max_abs_diff_vs_real": float(np.max(np.abs(condition_norm - real_norm))),
                "control_source": (
                    "same_state"
                    if condition in {"real", "alignment_rotated"}
                    else "same_backend_deranged_state"
                    if condition == "shuffled_same_norm"
                    else "deterministic_gaussian"
                ),
                "uses_nominal_action_gramian": bool(condition == "alignment_rotated"),
            }
            for idx, state_id in enumerate(state_ids):
                rows.append(
                    {
                        "backend_id": backend_id,
                        "state_id": int(state_id),
                        "injection_seed": int(injection_seed),
                        "pair_id": f"{backend_id}:{int(state_id)}:{int(injection_seed)}",
                        "intervention_condition": condition,
                        "condition_rng_key": str(built["condition_rng_keys"][condition][idx]),
                        "control_source_state_id": int(
                            built["control_source_state_ids"][condition][idx]
                        ),
                        "nominal_gramian_state_id": int(state_id),
                        "uses_nominal_action_gramian": bool(condition == "alignment_rotated"),
                        "error_norm": float(condition_norm[idx]),
                        "gramian_energy": float(g_energy[idx]),
                        "top_alignment_cosine": float(top_cos[idx]),
                        "saturation_dim_count": int(saturation_dim_count[idx]),
                        "effective_action_dim": int(effective_action_dim[idx]),
                        "directional_identified": bool(directional_identified[idx]),
                        "high_angle_heavy_directional": bool(
                            high_angle_heavy_directional[idx]
                        ),
                        "hopper_task_generality_primary_candidate": bool(
                            high_angle_heavy_directional[idx]
                        ),
                        "clip_killed_top_cosine": float(clip_killed_top_cosine[idx]),
                        "clip_angle_stratum": _clip_angle_stratum(
                            float(clip_killed_top_cosine[idx]),
                            saturation_heavy=bool(saturation_dim_count[idx] > 0),
                        ),
                    }
                )
        alignment_contrast = alignment_rotation_energy_contrast(
            real_gramian_energy=condition_g_energy["real"],
            rotated_gramian_energy=condition_g_energy["alignment_rotated"],
            energy_floor=norm_floor * norm_floor,
        )
        for key, value in alignment_contrast.items():
            output_arrays[f"{backend_id}_alignment_rotation_{key}"] = value
        backend_summary[backend_id]["alignment_rotation_contrast"] = {
            key: _stats(value) for key, value in alignment_contrast.items()
        }
        backend_summary[backend_id]["contrast_detectability"] = contrast_detectability_summary(
            real_gramian_energy=condition_g_energy["real"],
            rotated_gramian_energy=condition_g_energy["alignment_rotated"],
            strata=contrast_strata,
            energy_floor=norm_floor * norm_floor,
        )

    arrays_out = output_dir / "intervention_controls_arrays.npz"
    np.savez(arrays_out, **output_arrays)
    table_out = output_dir / "intervention_controls_table.csv"
    with table_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "nominal_index_intervention_controls_built",
        "inputs": {
            "arrays_path": arrays_path,
            "arrays_hash": _sha256_file(arrays_path),
        },
        "outputs": {
            "arrays_path": arrays_out,
            "arrays_hash": _sha256_file(arrays_out),
            "table_path": table_out,
            "table_hash": _sha256_file(table_out),
        },
        "experiment_seed": int(experiment_seed),
        "injection_seed": int(injection_seed),
        "error_kind": error_kind,
        "norm_floor": float(norm_floor),
        "conditions": list(INTERVENTION_CONDITIONS),
        "alignment_rotated_definition": {
            "reference": "nominal-index action_gramian from predictor arrays",
            "forbidden": "do not recompute G_t from perturbed rollout states",
            "transform": (
                "permute nominal-Gramian eigenbasis coefficients so larger "
                "coefficients move to lower-gain eigendirections"
            ),
            "preserves": ["per-state L2 norm", "coefficient multiset"],
        },
        "alignment_rotation_dose_response": {
            "covariate": "log10_real_over_rotated_g_energy",
            "survival_ratio": "rotated_over_real_g_energy",
            "reduction_fraction": "1 - rotated_over_real_g_energy",
            "analysis_role": (
                "pre-rollout continuous covariate for paired real-minus-"
                "alignment_rotated outcome deltas"
            ),
            "expected_direction": (
                "larger log10(real_G/rotated_G), or larger G-energy reduction, "
                "should correspond to larger real-vs-rotated divergence gaps"
            ),
        },
        "contrast_detectability_definition": {
            "purpose": (
                "effective clipped error guarantees injection fidelity, but not "
                "post-clip real-vs-rotated separability. These strata quantify "
                "whether alignment_rotated still reduces nominal G-energy after clipping."
            ),
            "primary_ratio": "alignment_rotated_G_energy / real_G_energy",
            "strong_contrast_fraction": "fraction_rotated_lt_0p1",
            "moderate_contrast_fraction": "fraction_rotated_lt_0p5",
            "weak_or_no_contrast_fraction": "fraction_rotated_gt_0p9",
            "clip_angle_strata": {
                "hopper_task_generality_primary": (
                    "near_marginal, saturation-heavy, "
                    "clip_killed_top_cosine <= "
                    f"{CLIP_HIGH_ANGLE_TOP_COSINE_MAX}, and "
                    f"effective_action_dim >= {MIN_DIRECTIONAL_ACTION_DIM}; "
                    "equivalent to killed/top-G principal angle >= 60 degrees. "
                    "This is fixed before Hopper injection."
                ),
                "clean_heavy": (
                    "saturation-heavy and clip_killed_top_cosine <= "
                    f"{CLIP_CLEAN_TOP_COSINE_MAX}; equivalent to killed/top-G "
                    "principal angle >= 72.54 degrees"
                ),
                "artifact_heavy": (
                    "saturation-heavy and clip_killed_top_cosine >= "
                    f"{CLIP_ARTIFACT_TOP_COSINE_MIN}; equivalent to killed/top-G "
                    "principal angle <= 36.87 degrees"
                ),
                "ambiguous_heavy": "saturation-heavy states between the two thresholds",
            },
            "directional_identification": {
                "minimum_effective_action_dim": MIN_DIRECTIONAL_ACTION_DIM,
                "primary_exclusion": (
                    "states with effective_action_dim <= 1 are excluded from "
                    "primary directional-alignment analysis and reported separately"
                ),
                "reason": (
                    "after clipping, a one-dimensional action subspace makes "
                    "directional alignment weakly identified and can inflate "
                    "real-vs-rotated contrast"
                ),
            },
        },
        "shuffled_same_norm_definition": {
            "shuffle_unit": "state_id within the same backend",
            "scope": "same-backend global derangement over non-tiny error states",
            "breaks": "state-locality of the deterministic backend error field",
            "preserves": ["target-state error norm", "same-backend direction distribution"],
        },
        "censoring_policy": {
            "time_to_boundary": "first physics-boundary crossing step in 1..H, otherwise H",
            "environment_termination": (
                "non-boundary early termination, NaN, or simulator failure is "
                "recorded separately and makes the pair invalid for primary paired deltas"
            ),
            "paired_delta_requirement": (
                "all four conditions in a backend_id x state_id x injection_seed pair "
                "must share the same censoring mechanism: physics boundary or H-censoring"
            ),
        },
        "backends": backend_summary,
    }
    summary_out = output_dir / "intervention_controls_summary.json"
    with summary_out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")
    _write_markdown(output_dir / "intervention_controls_summary.md", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arrays-path",
        type=Path,
        default=REPO_ROOT
        / "runs"
        / "walker2d_clip_aep_projection_diagnostic_2026-06-16"
        / "clip_aep_projection_arrays.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "walker2d_intervention_controls_2026-06-16",
    )
    parser.add_argument("--backend-id", action="append", default=[])
    parser.add_argument("--experiment-seed", type=int, default=5102)
    parser.add_argument("--injection-seed", type=int, default=0)
    parser.add_argument("--error-kind", choices=["effective", "raw"], default="effective")
    parser.add_argument("--norm-floor", type=float, default=1.0e-12)
    args = parser.parse_args()
    summary = build_intervention_controls(
        arrays_path=args.arrays_path,
        output_dir=args.output_dir,
        backend_ids=tuple(args.backend_id),
        experiment_seed=args.experiment_seed,
        injection_seed=args.injection_seed,
        error_kind=args.error_kind,
        norm_floor=args.norm_floor,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
