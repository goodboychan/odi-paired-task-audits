#!/usr/bin/env python3
"""Build paper-facing CLAE core figures from checked experiment outputs.

The script emits SVG directly so the figure pack does not need matplotlib. It
does depend on the repo's numpy figure-generation environment. Predictor-only
AUC panels use state-cluster intervals over nominal states; paired
intervention-effect panels use trajectory-cluster intervals when the
episode-level audit is available.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_walker2d_measured_error_injection import (  # noqa: E402
    augment_rows_with_predictor_sources,
    load_rollout_rows,
    predictor_outcome_values,
    predictor_scores,
    roc_auc_score_from_ranks,
)


BACKEND_LABELS = {
    "edgetpu_int8": "EdgeTPU",
    "hailo_int8": "Hailo",
}
TENSORRT_LABEL = "TensorRT mixed INT8"

PREDICTOR_LABELS = {
    "log10_action_mse": "Action MSE",
    "log10_max_action_error": "Max action",
    "log10_one_step_state_deviation_energy": "One-step",
    "log10_trace_isotropic_single_pulse_aep": "Trace isotropic",
    "log10_top_eigen_norm_bound_aep": "Top-eig bound",
    "log10_effective_coherent_aep": "CLAE",
}


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    task_label: str
    seed_label: str
    population: str
    predictor_csv: Path
    mechanism_csv: Path
    geometry_csv: Path
    rollout_csv: Path
    projection_predictor_csv: Path
    projection_arrays_npz: Path
    controls_arrays_npz: Path


DATASETS = (
    DatasetSpec(
        key="walker2d_5100",
        task_label="Walker2d",
        seed_label="5100",
        population="near_marginal_horizon_valid",
        predictor_csv=REPO_ROOT
        / "runs/walker2d_paired_analysis_2026-06-16/"
        / "walker2d_boundary_event_predictor_metric_table.csv",
        mechanism_csv=REPO_ROOT
        / "runs/walker2d_paired_analysis_2026-06-16/"
        / "walker2d_norm_matched_mechanism_control_table.csv",
        geometry_csv=REPO_ROOT
        / "runs/walker2d_paired_analysis_2026-06-16/"
        / "walker2d_backend_effect_decomposition_table.csv",
        rollout_csv=REPO_ROOT
        / "runs/walker2d_measured_error_injection_2026-06-16/"
        / "walker2d_measured_error_injection_table.csv",
        projection_predictor_csv=REPO_ROOT
        / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16/"
        / "clip_aep_projection_predictor_table.csv",
        projection_arrays_npz=REPO_ROOT
        / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16/"
        / "clip_aep_projection_arrays.npz",
        controls_arrays_npz=REPO_ROOT
        / "runs/walker2d_intervention_controls_2026-06-16/"
        / "intervention_controls_arrays.npz",
    ),
    DatasetSpec(
        key="hopper_6100",
        task_label="Hopper",
        seed_label="6100",
        population="hopper_task_generality_primary",
        predictor_csv=REPO_ROOT
        / "runs/replication/hopper_seed_6100/paired_analysis/"
        / "hopper_boundary_event_predictor_metric_table.csv",
        mechanism_csv=REPO_ROOT
        / "runs/replication/hopper_seed_6100/paired_analysis/"
        / "hopper_norm_matched_mechanism_control_table.csv",
        geometry_csv=REPO_ROOT
        / "runs/replication/hopper_seed_6100/paired_analysis/"
        / "hopper_backend_effect_decomposition_table.csv",
        rollout_csv=REPO_ROOT
        / "runs/replication/hopper_seed_6100/measured_error_injection/"
        / "hopper_measured_error_injection_table.csv",
        projection_predictor_csv=REPO_ROOT
        / "runs/replication/hopper_seed_6100/clip_aep_projection/"
        / "clip_aep_projection_predictor_table.csv",
        projection_arrays_npz=REPO_ROOT
        / "runs/replication/hopper_seed_6100/clip_aep_projection/"
        / "clip_aep_projection_arrays.npz",
        controls_arrays_npz=REPO_ROOT
        / "runs/replication/hopper_seed_6100/intervention_controls/"
        / "intervention_controls_arrays.npz",
    ),
)

ANT_STRESS_DATASET = DatasetSpec(
    key="ant_sac_8600",
    task_label="Ant",
    seed_label="8600",
    population="near_marginal_horizon_valid",
    predictor_csv=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/paired_analysis/"
    / "ant_boundary_event_predictor_metric_table.csv",
    mechanism_csv=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/paired_analysis/"
    / "ant_norm_matched_mechanism_control_table.csv",
    geometry_csv=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/paired_analysis/"
    / "ant_backend_effect_decomposition_table.csv",
    rollout_csv=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/measured_error_injection/"
    / "ant_measured_error_injection_table.csv",
    projection_predictor_csv=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/clip_aep_projection/"
    / "clip_aep_projection_predictor_table.csv",
    projection_arrays_npz=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/clip_aep_projection/"
    / "clip_aep_projection_arrays.npz",
    controls_arrays_npz=REPO_ROOT
    / "runs/replication/ant_no_contact_sac_seed8600/intervention_controls/"
    / "intervention_controls_arrays.npz",
)
BREADTH_DATASETS = DATASETS + (ANT_STRESS_DATASET,)

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 74000
BOOTSTRAP_ALPHA = 0.05
DOSE_RESPONSE_POPULATION = "all_horizon_valid"
DOSE_RESPONSE_WINDOW_FRACTION = 0.25
DOSE_RESPONSE_POINT_COUNT = 15

LAYER1_SUMMARY = (
    REPO_ROOT / "runs/layer1_lqr_directional_diagnostic/summary.json"
)
REPLICATION_MATRIX_SUMMARY = (
    REPO_ROOT
    / "runs/mujoco_replication_matrix_2026-06-17/"
    / "mujoco_replication_matrix_summary.json"
)
REPLICATION_MATRIX_CONFIG = REPO_ROOT / "configs/mujoco_replication_matrix.yaml"
ANT_GATE0_SUMMARY = (
    REPO_ROOT / "runs/replication/ant_no_contact_sac_seed8600/gate0_probe/gate0_summary.json"
)
TRAJECTORY_BOOTSTRAP_TABLE = (
    REPO_ROOT
    / "runs/review_robustness_audits_2026-06-17/"
    / "trajectory_level_bootstrap_event_delta_table.csv"
)
WALKER2D_5400_CONTRAST_TABLE = (
    REPO_ROOT
    / "runs/replication/walker2d_seed_5400/paired_analysis/"
    / "walker2d_paired_contrast_table.csv"
)
WALKER2D_5700_CONTRAST_TABLE = (
    REPO_ROOT
    / "runs/iclr27/E5/walker2d_5700_expansion/paired_analysis/"
    / "walker2d_paired_contrast_table.csv"
)
WALKER2D_5800_CONTRAST_TABLE = (
    REPO_ROOT
    / "docs/walker2d_injection_replication/2026-06-28_attempt-137/"
    / "seed5800_paired_contrast_table.csv"
)
WALKER2D_5100_5400_APPLIED_NORM_TABLE = (
    REPO_ROOT
    / "docs/actual_applied_delta/2026-06-27_attempt-124/"
    / "actual_applied_delta_real_comparison_summary.csv"
)
WALKER2D_5700_5800_APPLIED_NORM_TABLE = (
    REPO_ROOT
    / "docs/actual_applied_delta/2026-06-28_attempt-138/"
    / "actual_applied_delta_real_comparison_summary.csv"
)
WALKER2D_5700_PRECISION_APPLIED_NORM_TABLE = (
    REPO_ROOT
    / "docs/iclr27/E5/2026-07-07_attempt-228/actual_applied_delta/"
    / "actual_applied_delta_real_comparison_summary.csv"
)
WALKER2D_5700_PRECISION_MECHANISM_CONTROL_TABLE = (
    REPO_ROOT
    / "docs/iclr27/E5/2026-07-07_attempt-228/"
    / "walker2d_5700_precision_norm_matched_mechanism_control_table.csv"
)
PAPER_WALKER2D_5700_MECHANISM_CONTROL_TABLE = (
    REPO_ROOT / "paper/figures/table_app_walker2d_5700_mechanism_controls.csv"
)
CROSS_BACKEND_DISCRIMINATION_TABLE = (
    REPO_ROOT
    / "docs/iclr27/E3b/2026-07-07_attempt-238/"
    / "cross_backend_discrimination_table.csv"
)
CROSS_BACKEND_DISCRIMINATION_POOLED_TABLE = (
    REPO_ROOT
    / "docs/iclr27/E3b/2026-07-07_attempt-238/"
    / "cross_backend_discrimination_pooled.csv"
)
PAPER_CROSS_BACKEND_DISCRIMINATION_TABLE = (
    REPO_ROOT / "paper/figures/table_app_cross_backend_discrimination.csv"
)
PAPER_CROSS_BACKEND_DISCRIMINATION_POOLED_TABLE = (
    REPO_ROOT / "paper/figures/table_app_cross_backend_discrimination_pooled.csv"
)
LINEARIZATION_FIDELITY_SUMMARY_TABLE = (
    REPO_ROOT
    / "docs/iclr27/E6/2026-07-07_attempt-235/"
    / "linearization_fidelity_summary.csv"
)
PAPER_LINEARIZATION_FIDELITY_SUMMARY_TABLE = (
    REPO_ROOT / "paper/figures/table_app_linearization_fidelity.csv"
)
ELIGIBLE_REPLICATION_TABLE = (
    REPO_ROOT / "paper/figures/table_7_eligible_replication_summary.csv"
)
CONTROL_LADDER_SUMMARY = (
    REPO_ROOT
    / "docs/iclr27/reviewer_diagnostics/2026-07-31_attempt-326/"
    / "control_ladder_summary.csv"
)


PALETTE = {
    "blue": "#4477AA",
    "cyan": "#66CCEE",
    "green": "#228833",
    "yellow": "#CCBB44",
    "red": "#EE6677",
    "purple": "#AA3377",
    "gray": "#777777",
    "light_gray": "#E6E8EB",
    "dark": "#20242A",
    "grid": "#CDD2D8",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fnum(row: dict[str, str], key: str) -> float:
    value = row[key]
    if value == "":
        return float("nan")
    return float(value)


def fmt(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "NA"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:.{digits}f}%"


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def svg_text(
    x: float,
    y: float,
    text: object,
    *,
    size: int = 14,
    weight: int | str = 400,
    fill: str = PALETTE["dark"],
    anchor: str = "start",
    rotate: float | None = None,
) -> str:
    transform = ""
    if rotate is not None:
        transform = f' transform="rotate({rotate:.2f} {x:.2f} {y:.2f})"'
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"'
        f'{transform}>{escape(text)}</text>'
    )


def svg_rect(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str,
    stroke: str = "none",
    rx: float = 0,
    opacity: float = 1.0,
) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
        f'height="{height:.2f}" rx="{rx:.2f}" fill="{fill}" '
        f'stroke="{stroke}" opacity="{opacity:.3f}" />'
    )


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = PALETTE["grid"],
    width: float = 1,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
        f'y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width:.2f}"'
        f'{dash_attr} />'
    )


def svg_polyline(
    points: Sequence[tuple[float, float]],
    *,
    stroke: str,
    width: float = 2,
    fill: str = "none",
    opacity: float = 1.0,
) -> str:
    point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{point_text}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{width:.2f}" opacity="{opacity:.3f}" />'
    )


def svg_polygon(
    points: Sequence[tuple[float, float]],
    *,
    fill: str,
    opacity: float = 1.0,
    stroke: str = "none",
) -> str:
    point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polygon points="{point_text}" fill="{fill}" stroke="{stroke}" '
        f'opacity="{opacity:.3f}" />'
    )


def svg_circle(
    cx: float,
    cy: float,
    r: float,
    *,
    fill: str,
    stroke: str = "#FFFFFF",
    stroke_width: float = 1.0,
) -> str:
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
    )


def svg_header(width: int, height: int) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        "<style>"
        "text{font-family:Inter,Arial,sans-serif}"
        ".small{font-size:12px}"
        "</style>",
        svg_rect(0, 0, width, height, fill="#FFFFFF"),
    ]


def write_svg(path: Path, width: int, height: int, body: Iterable[str]) -> None:
    lines = svg_header(width, height)
    lines.extend(body)
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def y_map(value: float, y_min: float, y_max: float, top: float, bottom: float) -> float:
    if y_max <= y_min:
        return bottom
    value = min(max(value, y_min), y_max)
    return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)


def x_map(value: float, x_min: float, x_max: float, left: float, right: float) -> float:
    if x_max <= x_min:
        return left
    value = min(max(value, x_min), x_max)
    return left + (value - x_min) / (x_max - x_min) * (right - left)


def draw_axes(
    body: list[str],
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    y_min: float,
    y_max: float,
    ticks: Sequence[float],
    label: str,
    chance: float | None = None,
) -> None:
    body.append(svg_line(x, y + height, x + width, y + height, stroke=PALETTE["dark"]))
    body.append(svg_line(x, y, x, y + height, stroke=PALETTE["dark"]))
    for tick in ticks:
        ty = y_map(tick, y_min, y_max, y, y + height)
        body.append(svg_line(x, ty, x + width, ty, stroke=PALETTE["grid"], width=0.8))
        body.append(svg_text(x - 8, ty + 4, fmt(tick, 2), size=11, anchor="end"))
    if chance is not None:
        cy = y_map(chance, y_min, y_max, y, y + height)
        body.append(svg_line(x, cy, x + width, cy, stroke=PALETTE["red"], width=1.2, dash="5 5"))
        body.append(svg_text(x + width + 8, cy + 4, "chance", size=11, fill=PALETTE["red"]))
    body.append(svg_text(x - 54, y + height / 2, label, size=12, anchor="middle", rotate=-90))


def draw_error_bar(
    body: list[str],
    *,
    x: float,
    low: float,
    high: float,
    y_min: float,
    y_max: float,
    top: float,
    bottom: float,
    color: str = PALETTE["dark"],
    cap_width: float = 12,
) -> None:
    if not (math.isfinite(low) and math.isfinite(high)):
        return
    y_low = y_map(low, y_min, y_max, top, bottom)
    y_high = y_map(high, y_min, y_max, top, bottom)
    body.append(svg_line(x, y_low, x, y_high, stroke=color, width=1.4))
    body.append(svg_line(x - cap_width / 2, y_low, x + cap_width / 2, y_low, stroke=color, width=1.4))
    body.append(svg_line(x - cap_width / 2, y_high, x + cap_width / 2, y_high, stroke=color, width=1.4))


def label_for(spec: DatasetSpec, backend_id: str) -> str:
    return f"{spec.task_label}\n{BACKEND_LABELS[backend_id]}"


_AUGMENTED_ROWS_CACHE: dict[tuple[str, tuple[str, ...]], list[dict]] = {}


def augmented_rollout_rows(
    spec: DatasetSpec, populations: tuple[str, ...] | None = None
) -> list[dict]:
    if populations is None:
        populations = (spec.population,)
    cache_key = (spec.key, tuple(populations))
    if cache_key not in _AUGMENTED_ROWS_CACHE:
        rows = load_rollout_rows(spec.rollout_csv, populations=tuple(populations))
        augment_rows_with_predictor_sources(
            rows,
            predictor_table_path=spec.projection_predictor_csv,
            projection_arrays_path=spec.projection_arrays_npz,
            controls_path=spec.controls_arrays_npz,
        )
        _AUGMENTED_ROWS_CACHE[cache_key] = rows
    return _AUGMENTED_ROWS_CACHE[cache_key]


def condition_rows(
    spec: DatasetSpec, backend_id: str, condition: str
) -> list[dict]:
    population_key = f"population_{spec.population}"
    return [
        row
        for row in augmented_rollout_rows(spec)
        if str(row["backend_id"]) == backend_id
        and str(row["intervention_condition"]) == condition
        and bool(row.get(population_key, False))
        and bool(row["complete_condition_set"])
        and bool(row["complete_pair_censoring_valid"])
    ]


def real_condition_rows(spec: DatasetSpec, backend_id: str) -> list[dict]:
    return condition_rows(spec, backend_id, "real")


def _bootstrap_indices(
    clusters: np.ndarray, *, rng: np.random.Generator
) -> tuple[np.ndarray, dict[object, np.ndarray]]:
    cluster_ids = np.asarray(clusters).reshape(-1)
    unique = np.unique(cluster_ids)
    groups = {cluster: np.flatnonzero(cluster_ids == cluster) for cluster in unique}
    return unique, groups


def cluster_bootstrap_stat(
    *,
    values_len: int,
    clusters: np.ndarray,
    statistic_fn,
    seed: int,
    reps: int = BOOTSTRAP_REPS,
    alpha: float = BOOTSTRAP_ALPHA,
) -> dict[str, float]:
    base_idx = np.arange(values_len)
    estimate = float(statistic_fn(base_idx))
    if reps <= 0 or values_len == 0:
        return {
            "estimate": estimate,
            "ci_low": estimate,
            "ci_high": estimate,
            "bootstrap_reps": 0.0,
        }
    rng = np.random.default_rng(seed)
    unique, groups = _bootstrap_indices(clusters, rng=rng)
    boot: list[float] = []
    for _ in range(reps):
        sampled = rng.choice(unique, size=unique.size, replace=True)
        sampled_idx = np.concatenate([groups[cluster] for cluster in sampled])
        value = float(statistic_fn(sampled_idx))
        if math.isfinite(value):
            boot.append(value)
    if not boot:
        return {
            "estimate": estimate,
            "ci_low": estimate,
            "ci_high": estimate,
            "bootstrap_reps": 0.0,
        }
    boot_arr = np.asarray(boot, dtype=float)
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(boot_arr, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_arr, 1.0 - alpha / 2.0)),
        "bootstrap_reps": float(boot_arr.size),
    }


def auc_summary(
    spec: DatasetSpec, backend_id: str, predictor: str, *, seed_offset: int
) -> dict[str, float]:
    rows = real_condition_rows(spec, backend_id)
    scores = predictor_scores(rows, predictor)
    events = predictor_outcome_values(rows, "physics_boundary_event")
    clusters = np.asarray([int(row["state_id"]) for row in rows], dtype=np.int64)

    def statistic(indices: np.ndarray) -> float:
        return roc_auc_score_from_ranks(scores[indices], events[indices])

    out = cluster_bootstrap_stat(
        values_len=len(rows),
        clusters=clusters,
        statistic_fn=statistic,
        seed=BOOTSTRAP_SEED + seed_offset,
    )
    out["row_count"] = float(len(rows))
    return out


def event_fraction_summary(
    spec: DatasetSpec,
    backend_id: str,
    condition: str,
    *,
    seed_offset: int,
    cluster_by: str = "state_id",
) -> dict[str, float]:
    rows = condition_rows(spec, backend_id, condition)
    events = np.asarray([bool(row["physics_boundary_event"]) for row in rows], dtype=float)
    clusters = np.asarray([int(row[cluster_by]) for row in rows], dtype=np.int64)

    def statistic(indices: np.ndarray) -> float:
        if indices.size == 0:
            return float("nan")
        return float(np.mean(events[indices]))

    out = cluster_bootstrap_stat(
        values_len=len(rows),
        clusters=clusters,
        statistic_fn=statistic,
        seed=BOOTSTRAP_SEED + seed_offset,
    )
    out["row_count"] = float(len(rows))
    out["cluster_by"] = cluster_by
    return out


def predictor_rows(spec: DatasetSpec) -> list[dict[str, str]]:
    rows = []
    for row in read_csv(spec.predictor_csv):
        if row["population"] == spec.population and row["condition"] == "real":
            rows.append(row)
    return rows


def predictor_auc(
    spec: DatasetSpec, backend_id: str, predictor: str
) -> float:
    for row in predictor_rows(spec):
        if row["backend_id"] == backend_id and row["predictor"] == predictor:
            return fnum(row, "auc")
    raise KeyError((spec.key, backend_id, predictor))


def action_dim(spec: DatasetSpec) -> int:
    dims = {
        "hopper_6100": 3,
        "walker2d_5100": 6,
        "ant_sac_8600": 8,
    }
    return dims[spec.key]


def auc_gain_summary(
    spec: DatasetSpec,
    backend_id: str,
    numerator: str,
    denominator: str,
    *,
    seed_offset: int,
) -> dict[str, float]:
    rows = real_condition_rows(spec, backend_id)
    numerator_scores = predictor_scores(rows, numerator)
    denominator_scores = predictor_scores(rows, denominator)
    events = predictor_outcome_values(rows, "physics_boundary_event")
    clusters = np.asarray([int(row["state_id"]) for row in rows], dtype=np.int64)

    def statistic(indices: np.ndarray) -> float:
        return float(
            roc_auc_score_from_ranks(numerator_scores[indices], events[indices])
            - roc_auc_score_from_ranks(denominator_scores[indices], events[indices])
        )

    out = cluster_bootstrap_stat(
        values_len=len(rows),
        clusters=clusters,
        statistic_fn=statistic,
        seed=BOOTSTRAP_SEED + seed_offset,
    )
    out["row_count"] = float(len(rows))
    return out


def mechanism_summary(spec: DatasetSpec, backend_id: str) -> dict[str, float]:
    for row in read_csv(spec.mechanism_csv):
        if (
            row["backend_id"] == backend_id
            and row["population"] == spec.population
            and row["contrast"] == "real_minus_rotated"
        ):
            return {
                "pair_count": fnum(row, "pair_count"),
                "real": fnum(row, "real_event_fraction"),
                "shuffled": fnum(row, "shuffled_event_fraction"),
                "rotated": fnum(row, "rotated_event_fraction"),
                "gaussian": fnum(row, "gaussian_event_fraction"),
                "real_minus_rotated": fnum(row, "event_delta"),
            }
    raise KeyError((spec.key, backend_id, "mechanism"))


def mechanism_contrast(
    spec: DatasetSpec, backend_id: str, contrast: str
) -> float:
    return mechanism_contrast_summary(spec, backend_id, contrast)["estimate"]


def mechanism_contrast_summary(
    spec: DatasetSpec,
    backend_id: str,
    contrast: str,
    *,
    population: str | None = None,
) -> dict[str, float]:
    target_population = spec.population if population is None else population
    trajectory_summary = trajectory_contrast_summary(
        spec,
        backend_id,
        contrast,
        population=target_population,
    )
    if trajectory_summary is not None:
        return trajectory_summary
    for row in read_csv(spec.mechanism_csv):
        if (
            row["backend_id"] == backend_id
            and row["population"] == target_population
            and row["contrast"] == contrast
        ):
            return {
                "estimate": fnum(row, "event_delta"),
                "ci_low": fnum(row, "event_delta_ci_low"),
                "ci_high": fnum(row, "event_delta_ci_high"),
                "pair_count": fnum(row, "pair_count"),
            }
    raise KeyError((spec.key, backend_id, contrast))


def trajectory_contrast_summary(
    spec: DatasetSpec,
    backend_id: str,
    contrast: str,
    *,
    population: str,
) -> dict[str, float] | None:
    """Return episode-cluster CI for main Walker2d/Hopper paired contrasts.

    Ant has only one nominal episode in the limited stress panel, so its
    trajectory interval is intentionally not used for paper-facing summaries.
    """

    if spec.key not in {"walker2d_5100", "hopper_6100"}:
        return None
    if not TRAJECTORY_BOOTSTRAP_TABLE.exists():
        return None
    task_seed = f"{spec.task_label}-{spec.seed_label}"
    for row in read_csv(TRAJECTORY_BOOTSTRAP_TABLE):
        if (
            row["task_seed"] == task_seed
            and row["backend_id"] == backend_id
            and row["population"] == population
            and row["contrast"] == contrast
        ):
            return {
                "estimate": fnum(row, "event_delta"),
                "ci_low": fnum(row, "trajectory_boot_ci_low"),
                "ci_high": fnum(row, "trajectory_boot_ci_high"),
                "pair_count": fnum(row, "pair_count"),
                "episode_count": fnum(row, "episode_count"),
                "ci_source": "trajectory_cluster",
            }
    return None


def walker2d_replication_forest_rows() -> list[dict[str, float | str]]:
    if ELIGIBLE_REPLICATION_TABLE.exists():
        applied_rows = {
            (
                row["task_seed"].replace("Walker2d-", ""),
                row["backend_id"],
                row["population"],
            ): fnum(row, "condition_over_real_mean_ratio")
            for table in (
                WALKER2D_5100_5400_APPLIED_NORM_TABLE,
                WALKER2D_5700_5800_APPLIED_NORM_TABLE,
                WALKER2D_5700_PRECISION_APPLIED_NORM_TABLE,
            )
            for row in read_csv(table)
            if row["comparison"] == "alignment_rotated_vs_real"
        }
        backend_ids = {label: backend_id for backend_id, label in BACKEND_LABELS.items()}
        rows: list[dict[str, float | str]] = []
        for seed in ("5100", "5400", "5700", "5800"):
            for row in read_csv(ELIGIBLE_REPLICATION_TABLE):
                if (
                    row["task_seed"] != f"Walker2d-{seed}"
                    or row["population"] != "near_marginal_horizon_valid"
                ):
                    continue
                backend_id = backend_ids[row["backend"]]
                ci_low, ci_high = row["trajectory_ci"].strip("[]").split(", ")
                rows.append(
                    {
                        "seed": seed,
                        "backend_id": backend_id,
                        "backend_label": row["backend"],
                        "estimate": float(row["real_minus_rotated"]),
                        "ci_low": float(ci_low),
                        "ci_high": float(ci_high),
                        "pair_count": float(row["pairs"]),
                        "episode_count": float(row["episodes"]),
                        "ci_source": "trajectory_cluster",
                        "applied_norm_ratio": applied_rows[
                            (seed, backend_id, "near_marginal_horizon_valid")
                        ],
                    }
                )
        if len(rows) == 8:
            return rows

    contrast_sources: tuple[tuple[str, Path, str, str, str, str, str], ...] = (
        (
            "5100",
            TRAJECTORY_BOOTSTRAP_TABLE,
            "real_minus_rotated",
            "event_delta",
            "trajectory_boot_ci_low",
            "trajectory_boot_ci_high",
            "pair_count",
        ),
        (
            "5400",
            WALKER2D_5400_CONTRAST_TABLE,
            "real_minus_alignment_rotated",
            "event_delta_estimate",
            "event_delta_ci_low",
            "event_delta_ci_high",
            "pair_count",
        ),
        (
            "5700",
            WALKER2D_5700_CONTRAST_TABLE,
            "real_minus_alignment_rotated",
            "event_delta_estimate",
            "event_delta_ci_low",
            "event_delta_ci_high",
            "pair_count",
        ),
        (
            "5800",
            WALKER2D_5800_CONTRAST_TABLE,
            "real_minus_alignment_rotated",
            "event_delta_estimate",
            "event_delta_ci_low",
            "event_delta_ci_high",
            "pair_count",
        ),
    )
    applied_rows = {
        (
            row["task_seed"].replace("Walker2d-", ""),
            row["backend_id"],
            row["population"],
        ): fnum(row, "condition_over_real_mean_ratio")
        for table in (
            WALKER2D_5100_5400_APPLIED_NORM_TABLE,
            WALKER2D_5700_5800_APPLIED_NORM_TABLE,
            WALKER2D_5700_PRECISION_APPLIED_NORM_TABLE,
        )
        for row in read_csv(table)
        if row["comparison"] == "alignment_rotated_vs_real"
    }
    rows: list[dict[str, float | str]] = []
    for seed, path, contrast, estimate_col, low_col, high_col, n_col in contrast_sources:
        for backend_id in BACKEND_LABELS:
            match = None
            for row in read_csv(path):
                if (
                    row.get("backend_id") == backend_id
                    and row.get("population") == "near_marginal_horizon_valid"
                    and row.get("contrast") == contrast
                    and row.get("task_seed", f"Walker2d-{seed}") == f"Walker2d-{seed}"
                ):
                    match = row
                    break
            if match is None:
                raise KeyError((seed, backend_id, path))
            rows.append(
                {
                    "seed": seed,
                    "backend_id": backend_id,
                    "backend_label": BACKEND_LABELS[backend_id],
                    "estimate": fnum(match, estimate_col),
                    "ci_low": fnum(match, low_col),
                    "ci_high": fnum(match, high_col),
                    "pair_count": fnum(match, n_col),
                    "applied_norm_ratio": applied_rows[
                        (seed, backend_id, "near_marginal_horizon_valid")
                    ],
                }
            )
    return rows


def geometry_summary(spec: DatasetSpec, backend_id: str) -> dict[str, float]:
    for row in read_csv(spec.geometry_csv):
        if row["backend_id"] == backend_id and row["population"] == spec.population:
            return {
                "pair_count": fnum(row, "pair_count"),
                "real_event": fnum(row, "real_event_fraction"),
                "rotated_event": fnum(row, "rotated_event_fraction"),
                "event_delta": fnum(row, "event_delta"),
                "real_top_cos_p50": fnum(row, "real_top_cos_p50"),
                "rotated_top_cos_p50": fnum(row, "rotated_top_cos_p50"),
                "real_g_p90": fnum(row, "real_g_energy_p90"),
                "rotated_g_p90": fnum(row, "rotated_g_energy_p90"),
                "log10_g_ratio_p90": fnum(row, "log10_real_over_rotated_g_p90"),
                "rotated_residual_event": fnum(row, "rotated_residual_event_fraction"),
            }
    raise KeyError((spec.key, backend_id, "geometry"))


def wrap_lines(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def draw_multiline_label(
    body: list[str],
    x: float,
    y: float,
    text: str,
    *,
    size: int = 11,
    anchor: str = "middle",
    line_height: float = 13,
) -> None:
    lines = text.split("\n")
    for i, line in enumerate(lines):
        body.append(svg_text(x, y + i * line_height, line, size=size, anchor=anchor))


def build_open_loop_auc_figure(output_dir: Path) -> dict:
    groups: list[tuple[str, DatasetSpec, str]] = []
    for spec in DATASETS:
        for backend_id in BACKEND_LABELS:
            groups.append((label_for(spec, backend_id), spec, backend_id))
    series = (
        ("log10_action_mse", "Action MSE", PALETTE["gray"]),
        ("log10_max_action_error", "Max action", PALETTE["cyan"]),
    )
    values: dict[str, dict[str, dict[str, float]]] = {}
    for label, spec, backend_id in groups:
        values[label] = {
            predictor: auc_summary(
                spec,
                backend_id,
                predictor,
                seed_offset=101 * len(values) + 17 * series_idx,
            )
            for series_idx, (predictor, _, _) in enumerate(series)
        }

    width, height = 980, 470
    left, top, chart_w, chart_h = 88, 118, 800, 230
    y_min, y_max = 0.45, 1.0
    body: list[str] = [
        svg_text(34, 38, "A. Open-loop action error is an incomplete closed-loop screen", size=20, weight=700),
        svg_text(34, 62, "Trajectory-separation-alert AUC from raw action-error metrics; whiskers are 95% state-cluster bootstrap CIs.", size=13, fill="#4A4F57"),
    ]
    draw_axes(
        body,
        x=left,
        y=top,
        width=chart_w,
        height=chart_h,
        y_min=y_min,
        y_max=y_max,
        ticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        label="AUC",
        chance=0.5,
    )
    group_w = chart_w / len(groups)
    bar_w = min(34, group_w / 4)
    for group_idx, (label, _, _) in enumerate(groups):
        center = left + group_idx * group_w + group_w / 2
        for series_idx, (predictor, _, color) in enumerate(series):
            summary = values[label][predictor]
            value = summary["estimate"]
            bar_x = center + (series_idx - 0.5) * (bar_w + 4) - bar_w / 2
            bar_y = y_map(value, y_min, y_max, top, top + chart_h)
            body.append(svg_rect(bar_x, bar_y, bar_w, top + chart_h - bar_y, fill=color))
            draw_error_bar(
                body,
                x=bar_x + bar_w / 2,
                low=summary["ci_low"],
                high=summary["ci_high"],
                y_min=y_min,
                y_max=y_max,
                top=top,
                bottom=top + chart_h,
            )
            high_y = y_map(summary["ci_high"], y_min, y_max, top, top + chart_h)
            label_y = max(top + 14, high_y - 8)
            body.append(svg_text(bar_x + bar_w / 2, label_y, fmt(value, 2), size=10, anchor="middle"))
        draw_multiline_label(body, center, top + chart_h + 22, label, size=11)
    legend_x = left + chart_w - 260
    legend_y = 78
    for i, (_, label, color) in enumerate(series):
        body.append(svg_rect(legend_x + i * 130, legend_y, 14, 14, fill=color))
        body.append(svg_text(legend_x + i * 130 + 20, legend_y + 12, label, size=12))
    path = output_dir / "figure_1_open_loop_auc.svg"
    write_svg(path, width, height, body)
    return {"path": rel(path), "values": values}


def build_mechanism_figure(output_dir: Path, layer1: dict) -> dict:
    rows = walker2d_replication_forest_rows()
    control_rows = read_csv(CONTROL_LADDER_SUMMARY)
    control_lookup = {
        (row["backend_id"], row["condition"]): row for row in control_rows
    }

    width, height = 1140, 825
    left, top, chart_w = 190, 126, 500
    row_gap = 34
    axis_y = top + row_gap * len(rows) + 8
    x_min, x_max = -0.02, 0.32
    backend_colors = {
        "edgetpu_int8": PALETTE["blue"],
        "hailo_int8": PALETTE["green"],
    }
    body: list[str] = [
        svg_text(34, 38, "A. Multi-seed anti-alignment contrast", size=20, weight=700),
        svg_text(34, 62, "H=20 near-marginal injection", size=13, fill="#4A4F57"),
    ]
    body.append(svg_text(40, 102, "seed / backend", size=11, weight=700))
    body.append(svg_text(742, 92, "windows/", size=11, weight=700, anchor="end"))
    body.append(svg_text(742, 106, "episodes", size=11, weight=700, anchor="end"))
    body.append(svg_text(840, 92, "rotated/real", size=11, weight=700, anchor="middle"))
    body.append(svg_text(840, 106, "applied norm", size=11, weight=700, anchor="middle"))
    body.append(svg_text(956, 92, "trajectory-separation", size=11, weight=700))
    body.append(svg_text(956, 106, "alert delta [95% CI]", size=11, weight=700))
    for tick in (0.0, 0.1, 0.2, 0.3):
        tx = x_map(tick, x_min, x_max, left, left + chart_w)
        body.append(svg_line(tx, top - 16, tx, axis_y, stroke=PALETTE["grid"], width=0.8))
        body.append(svg_text(tx, axis_y + 18, fmt(tick, 1), size=11, anchor="middle"))
    zero_x = x_map(0.0, x_min, x_max, left, left + chart_w)
    body.append(svg_line(zero_x, top - 18, zero_x, axis_y, stroke=PALETTE["dark"], width=1.2))
    body.append(svg_line(left, axis_y, left + chart_w, axis_y, stroke=PALETTE["dark"]))
    body.append(svg_text(left + chart_w / 2, axis_y + 40, "paired alert delta: measured - alignment-rotated", size=12, anchor="middle"))
    for row_idx, row in enumerate(rows):
        y = top + row_idx * row_gap
        if row_idx % 2 == 0:
            body.append(svg_rect(30, y - 17, 1084, 30, fill="#F7F8FA", opacity=0.75))
        if row_idx > 0 and rows[row_idx - 1]["seed"] != row["seed"]:
            body.append(svg_line(34, y - 21, 1110, y - 21, stroke=PALETTE["grid"], width=0.8))
        label = f"Walker2d-{row['seed']} {row['backend_label']}"
        color = backend_colors[str(row["backend_id"])]
        body.append(svg_text(left - 12, y + 4, label, size=12, anchor="end"))
        low_x = x_map(float(row["ci_low"]), x_min, x_max, left, left + chart_w)
        high_x = x_map(float(row["ci_high"]), x_min, x_max, left, left + chart_w)
        point_x = x_map(float(row["estimate"]), x_min, x_max, left, left + chart_w)
        body.append(svg_line(low_x, y, high_x, y, stroke=color, width=2.2))
        body.append(svg_line(low_x, y - 6, low_x, y + 6, stroke=color, width=1.4))
        body.append(svg_line(high_x, y - 6, high_x, y + 6, stroke=color, width=1.4))
        body.append(svg_circle(point_x, y, 5.3, fill=color, stroke="#FFFFFF", stroke_width=1.4))
        if "episode_count" in row:
            count_label = f"{int(round(float(row['pair_count'])))}/{int(round(float(row['episode_count'])))}"
        else:
            count_label = str(int(round(float(row["pair_count"]))))
        body.append(svg_text(742, y + 4, count_label, size=12, anchor="end"))
        body.append(svg_text(840, y + 4, fmt(float(row["applied_norm_ratio"]), 3), size=12, anchor="middle"))
        body.append(
            svg_text(
                956,
                y + 4,
                f"{fmt(float(row['estimate']), 3)} [{fmt(float(row['ci_low']), 3)}, {fmt(float(row['ci_high']), 3)}]",
                size=12,
            )
        )

    legend_x, legend_y = 34, 86
    for i, (backend_id, label) in enumerate(BACKEND_LABELS.items()):
        lx = legend_x + i * 104
        body.append(svg_circle(lx, legend_y, 5.0, fill=backend_colors[backend_id]))
        body.append(svg_text(lx + 12, legend_y + 4, label, size=12))

    body.append(svg_line(34, 468, 1110, 468, stroke=PALETTE["grid"], width=1.0))
    body.append(
        svg_text(
            34,
            494,
            "B. Walker2d-5100 nine-condition control ladder",
            size=18,
            weight=700,
        )
    )
    body.append(
        svg_text(
            34,
            514,
            "same Walker2d-5100 starts",
            size=12,
            fill="#4A4F57",
        )
    )
    ladder_left, ladder_right = 150, 806
    ladder_top, ladder_bottom = 542, 758
    ladder_x_min, ladder_x_max = math.log10(0.12), math.log10(5.6)
    ladder_y_min, ladder_y_max = 0.08, 0.46
    condition_codes = {
        "alignment_rotated": "A-",
        "gaussian_matched_mse": "G",
        "uniform_matched_norm": "U",
        "random_eigenbasis_permutation": "R",
        "temporal_shuffle": "T",
        "shuffled_same_norm": "S",
        "real": "M",
        "sign_flip": "F",
        "gramian_aligned_synthetic": "A+",
    }
    condition_labels = {
        "alignment_rotated": "Anti-aligned",
        "gaussian_matched_mse": "Gaussian",
        "uniform_matched_norm": "Uniform",
        "random_eigenbasis_permutation": "Random permutation",
        "temporal_shuffle": "Temporal shuffle",
        "shuffled_same_norm": "State shuffle",
        "real": "Measured",
        "sign_flip": "Sign flip",
        "gramian_aligned_synthetic": "Gramian-aligned",
    }
    condition_order = tuple(condition_codes)
    for tick in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        tx = x_map(
            math.log10(tick),
            ladder_x_min,
            ladder_x_max,
            ladder_left,
            ladder_right,
        )
        body.append(
            svg_line(
                tx,
                ladder_top,
                tx,
                ladder_bottom,
                stroke=PALETTE["grid"],
                width=0.7,
            )
        )
        body.append(
            svg_text(tx, ladder_bottom + 17, f"{tick:g}", size=9, anchor="middle")
        )
    for tick in (0.1, 0.2, 0.3, 0.4):
        ty = y_map(
            tick,
            ladder_y_min,
            ladder_y_max,
            ladder_top,
            ladder_bottom,
        )
        body.append(
            svg_line(
                ladder_left,
                ty,
                ladder_right,
                ty,
                stroke=PALETTE["grid"],
                width=0.7,
            )
        )
        body.append(
            svg_text(ladder_left - 8, ty + 3, f"{tick:.1f}", size=9, anchor="end")
        )
    body.append(
        svg_line(
            ladder_left,
            ladder_bottom,
            ladder_right,
            ladder_bottom,
            stroke=PALETTE["dark"],
        )
    )
    body.append(
        svg_line(
            ladder_left,
            ladder_top,
            ladder_left,
            ladder_bottom,
            stroke=PALETTE["dark"],
        )
    )
    for backend_index, backend_id in enumerate(BACKEND_LABELS):
        color = backend_colors[backend_id]
        ordered = sorted(
            (control_lookup[(backend_id, condition)] for condition in condition_order),
            key=lambda row: float(row["median_clae_ratio_vs_real"]),
        )
        guide_points = [
            (
                x_map(
                    math.log10(float(row["median_clae_ratio_vs_real"])),
                    ladder_x_min,
                    ladder_x_max,
                    ladder_left,
                    ladder_right,
                ),
                y_map(
                    float(row["event_fraction"]),
                    ladder_y_min,
                    ladder_y_max,
                    ladder_top,
                    ladder_bottom,
                ),
            )
            for row in ordered
        ]
        body.append(
            svg_polyline(
                guide_points,
                stroke=color,
                width=1.0,
                opacity=0.40,
            )
        )
        for row in ordered:
            condition = str(row["condition"])
            point_x = x_map(
                math.log10(float(row["median_clae_ratio_vs_real"])),
                ladder_x_min,
                ladder_x_max,
                ladder_left,
                ladder_right,
            )
            point_x += -3.0 if backend_index == 0 else 3.0
            low_y = y_map(
                float(row["event_ci_low"]),
                ladder_y_min,
                ladder_y_max,
                ladder_top,
                ladder_bottom,
            )
            high_y = y_map(
                float(row["event_ci_high"]),
                ladder_y_min,
                ladder_y_max,
                ladder_top,
                ladder_bottom,
            )
            point_y = y_map(
                float(row["event_fraction"]),
                ladder_y_min,
                ladder_y_max,
                ladder_top,
                ladder_bottom,
            )
            body.append(svg_line(point_x, low_y, point_x, high_y, stroke=color, width=1.4))
            body.append(
                svg_circle(
                    point_x,
                    point_y,
                    5.2,
                    fill=color,
                    stroke="#FFFFFF",
                    stroke_width=1.0,
                )
            )
            body.append(
                svg_text(
                    point_x,
                    point_y + 2.2,
                    condition_codes[condition],
                    size=5,
                    weight=700,
                    fill="#FFFFFF",
                    anchor="middle",
                )
            )
    body.append(
        svg_text(
            (ladder_left + ladder_right) / 2,
            801,
            "median coherent CLAE relative to measured field",
            size=10,
            anchor="middle",
        )
    )
    body.append(
        svg_text(
            36,
            (ladder_top + ladder_bottom) / 2,
            "alert fraction",
            size=10,
            anchor="middle",
            rotate=-90,
        )
    )
    legend_x = 842
    for index, backend_id in enumerate(BACKEND_LABELS):
        y = 545 + index * 20
        body.append(svg_circle(legend_x, y, 4.5, fill=backend_colors[backend_id]))
        body.append(svg_text(legend_x + 11, y + 4, BACKEND_LABELS[backend_id], size=10))
    body.append(svg_text(842, 596, "Condition codes", size=11, weight=700))
    for index, condition in enumerate(condition_order):
        body.append(
            svg_text(
                842,
                616 + index * 17,
                f"{condition_codes[condition]}  {condition_labels[condition]}",
                size=9,
                weight=700 if condition == "real" else 400,
            )
        )
    path = output_dir / "figure_2_mechanism_controls_layer1.svg"
    write_svg(path, width, height, body)
    return {
        "path": rel(path),
        "forest_rows": rows,
        "control_ladder": control_rows,
        "layer1": layer1,
    }


def build_predictor_auc_figure(output_dir: Path) -> dict:
    groups: list[tuple[str, DatasetSpec, str]] = []
    for spec in DATASETS:
        for backend_id in BACKEND_LABELS:
            groups.append((label_for(spec, backend_id), spec, backend_id))
    predictors = (
        ("log10_action_mse", PALETTE["gray"]),
        ("log10_one_step_state_deviation_energy", PALETTE["cyan"]),
        ("log10_trace_isotropic_single_pulse_aep", PALETTE["yellow"]),
        ("log10_top_eigen_norm_bound_aep", PALETTE["purple"]),
        ("log10_effective_coherent_aep", PALETTE["green"]),
    )
    values: dict[str, dict[str, dict[str, float]]] = {}
    for label, spec, backend_id in groups:
        values[label] = {
            predictor: auc_summary(
                spec,
                backend_id,
                predictor,
                seed_offset=2000 + 101 * len(values) + 17 * predictor_idx,
            )
            for predictor_idx, (predictor, _) in enumerate(predictors)
        }

    width, height = 1220, 560
    left, top, chart_w, chart_h = 84, 94, 1010, 312
    y_min, y_max = 0.45, 1.0
    body: list[str] = [
        svg_text(34, 38, "C. Coherent CLAE improves ranking over open-loop metrics", size=20, weight=700),
        svg_text(34, 62, "Coherent CLAE is pre-rollout; whiskers are 95% state-cluster bootstrap CIs.", size=13, fill="#4A4F57"),
    ]
    draw_axes(
        body,
        x=left,
        y=top,
        width=chart_w,
        height=chart_h,
        y_min=y_min,
        y_max=y_max,
        ticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        label="AUC",
        chance=0.5,
    )
    group_w = chart_w / len(groups)
    bar_w = min(24, group_w / 7)
    for group_idx, (label, _, _) in enumerate(groups):
        center = left + group_idx * group_w + group_w / 2
        for series_idx, (predictor, color) in enumerate(predictors):
            summary = values[label][predictor]
            value = summary["estimate"]
            bar_x = center + (series_idx - 2) * (bar_w + 3) - bar_w / 2
            bar_y = y_map(value, y_min, y_max, top, top + chart_h)
            body.append(svg_rect(bar_x, bar_y, bar_w, top + chart_h - bar_y, fill=color))
            draw_error_bar(
                body,
                x=bar_x + bar_w / 2,
                low=summary["ci_low"],
                high=summary["ci_high"],
                y_min=y_min,
                y_max=y_max,
                top=top,
                bottom=top + chart_h,
                cap_width=9,
            )
            if predictor == "log10_effective_coherent_aep":
                body.append(svg_text(bar_x + bar_w / 2, bar_y - 6, fmt(value, 2), size=10, anchor="middle", weight=700))
        draw_multiline_label(body, center, top + chart_h + 22, label, size=11)
    legend_y = 438
    legend_items = [(PREDICTOR_LABELS[p], color) for p, color in predictors]
    for i, (label, color) in enumerate(legend_items):
        lx = left + (i % 3) * 250
        ly = legend_y + (i // 3) * 28
        body.append(svg_rect(lx, ly, 14, 14, fill=color))
        body.append(svg_text(lx + 20, ly + 12, label, size=12))

    # The Trace-isotropic and CLAE intervals overlap only narrowly on the main
    # y-scale. A compact zoom makes the title's "can overlap" qualification
    # visible without changing the primary axis.
    zoom_group = "Walker2d\nEdgeTPU"
    trace_ci = values[zoom_group]["log10_trace_isotropic_single_pulse_aep"]
    aep_ci = values[zoom_group]["log10_effective_coherent_aep"]
    overlap_low = max(trace_ci["ci_low"], aep_ci["ci_low"])
    overlap_high = min(trace_ci["ci_high"], aep_ci["ci_high"])
    inset_x, inset_y, inset_w, inset_h = 844, 444, 326, 96
    axis_x0, axis_x1 = inset_x + 104, inset_x + inset_w - 20
    zoom_min, zoom_max = 0.86, 0.935

    def zx(value: float) -> float:
        return x_map(value, zoom_min, zoom_max, axis_x0, axis_x1)

    body.append(svg_rect(inset_x, inset_y, inset_w, inset_h, fill="#FFFFFF", stroke=PALETTE["grid"]))
    body.append(svg_text(inset_x + 10, inset_y + 17, "Zoom: Walker2d EdgeTPU CI overlap", size=11, weight=700))
    body.append(svg_line(axis_x0, inset_y + 74, axis_x1, inset_y + 74, stroke=PALETTE["grid"], width=0.8))
    for tick in (0.87, 0.90, 0.93):
        tx = zx(tick)
        body.append(svg_line(tx, inset_y + 70, tx, inset_y + 78, stroke=PALETTE["grid"], width=0.8))
        body.append(svg_text(tx, inset_y + 90, fmt(tick, 2), size=9, anchor="middle", fill="#4A4F57"))
    if overlap_high > overlap_low:
        ox0 = zx(overlap_low)
        ox1 = zx(overlap_high)
        body.append(
            f'<rect x="{ox0:.2f}" y="{inset_y + 32:.2f}" width="{max(1.5, ox1 - ox0):.2f}" '
            f'height="32.00" fill="#DDE8D8" fill-opacity="0.75" />'
        )
        body.append(svg_text((ox0 + ox1) / 2, inset_y + 31, "overlap", size=9, anchor="middle", fill=PALETTE["green"]))
    for row_idx, (label, summary, color) in enumerate(
        (
            ("Trace", trace_ci, PALETTE["yellow"]),
            ("CLAE", aep_ci, PALETTE["green"]),
        )
    ):
        yy = inset_y + 44 + row_idx * 22
        low_x = zx(summary["ci_low"])
        high_x = zx(summary["ci_high"])
        est_x = zx(summary["estimate"])
        body.append(svg_text(inset_x + 10, yy + 4, label, size=10, fill="#20242A"))
        body.append(svg_line(low_x, yy, high_x, yy, stroke=color, width=3.0))
        body.append(svg_line(low_x, yy - 6, low_x, yy + 6, stroke=PALETTE["dark"], width=1.1))
        body.append(svg_line(high_x, yy - 6, high_x, yy + 6, stroke=PALETTE["dark"], width=1.1))
        body.append(svg_circle(est_x, yy, 3.3, fill=color, stroke=PALETTE["dark"], stroke_width=0.7))
    path = output_dir / "figure_3_clae_vs_baselines_auc.svg"
    write_svg(path, width, height, body)
    return {"path": rel(path), "values": values}


def _amendment(config: dict, amendment_id: str) -> dict:
    for amendment in config.get("amendments", []):
        if amendment.get("amendment_id") == amendment_id:
            return amendment
    raise KeyError(f"Missing amendment: {amendment_id}")


def build_seed_task_rows() -> list[dict[str, str]]:
    config = read_yaml(REPLICATION_MATRIX_CONFIG)
    gate0_conditional = _amendment(config, "2026-06-16_gate0_conditional_claim")
    seed_expansion = _amendment(config, "2026-06-17_clean_gate0_seed_expansion")
    seed_outcomes = gate0_conditional["seed_outcomes"]
    expanded_outcomes = seed_expansion["completed_new_seed_outcomes"]
    rows: list[dict[str, str]] = []
    for seed_id in (
        "walker2d_seed_5100",
        "walker2d_seed_5200",
        "walker2d_seed_5300",
        "walker2d_seed_5400",
    ):
        outcome = seed_outcomes[seed_id]
        mechanism_status = outcome["mechanism"]
        predictor_status = outcome["predictor"]
        claim_role = "Gate-0 conditional seed matrix"
        if seed_id == "walker2d_seed_5200":
            mechanism_status = "within_backend_diagnostic_positive"
            claim_role = "Cross-backend no-go diagnostic"
        rows.append(
            {
                "task": "Walker2d-v5",
                "seed": seed_id.rsplit("_", 1)[-1],
                "margin_regime": outcome["margin_regime"],
                "gate0": "strong_pass" if seed_id == "walker2d_seed_5100" else outcome["gate0"],
                "mechanism": mechanism_status,
                "predictor": predictor_status,
                "claim_role": claim_role,
            }
        )
    for seed_id in ("walker2d_seed_5500", "walker2d_seed_5600"):
        outcome = expanded_outcomes[seed_id]
        rows.append(
            {
                "task": "Walker2d-v5",
                "seed": seed_id.rsplit("_", 1)[-1],
                "margin_regime": outcome["margin_regime"],
                "gate0": outcome["gate0"],
                "mechanism": "not_run_gate0_no_go",
                "predictor": "not_run_gate0_no_go",
                "claim_role": "Gate-0 pass-rate estimate",
            }
        )
    rows.append(
        {
            "task": "Hopper-v5",
            "seed": "6100",
            "margin_regime": "near_marginal_clean_heavy_primary",
            "gate0": "strong_pass",
            "mechanism": "positive",
            "predictor": "positive",
            "claim_role": "Saturation-stress breadth point",
        }
    )
    for seed_id in ("hopper_seed_6200", "hopper_seed_6300"):
        outcome = expanded_outcomes[seed_id]
        rows.append(
            {
                "task": "Hopper-v5",
                "seed": seed_id.rsplit("_", 1)[-1],
                "margin_regime": outcome["margin_regime"],
                "gate0": outcome["gate0"],
                "mechanism": "not_run_gate0_no_go",
                "predictor": "not_run_gate0_no_go",
                "claim_role": "Gate-0 pass-rate estimate",
            }
        )
    rows.append(
        {
            "task": "Ant-v5",
            "seed": "8600",
            "margin_regime": "near_marginal_limited_stress",
            "gate0": "go_comparable_pair",
            "mechanism": "positive_limited_stress",
            "predictor": "auxiliary_only",
            "claim_role": "8D breadth stress point",
        }
    )
    rows.append(
        {
            "task": "Walker/Hopper summary",
            "seed": "9 policies",
            "margin_regime": "near-marginal common",
            "gate0": "2 strong / 1 weak / 6 no-go",
            "mechanism": "3/3 eligible positive",
            "predictor": "3/3 eligible positive",
            "claim_role": "Gate-0 is an identifiability screen",
        }
    )
    return rows


def status_color(value: str) -> str:
    if value in {"pass", "positive", "strong_pass", "positive_limited_stress", "within_backend_diagnostic_positive"}:
        return "#D8F0DF"
    if value in {"weak_pass", "go_comparable_pair", "auxiliary_only"}:
        return "#FFF2C2"
    if value.startswith("no_go") or value.startswith("not_run"):
        return "#F7D7D7"
    if "near_marginal" in value:
        return "#DDEBFF"
    return "#F0F1F3"


def build_seed_task_matrix(output_dir: Path) -> dict:
    rows = build_seed_task_rows()
    csv_path = output_dir / "table_4_seed_task_matrix.csv"
    md_path = output_dir / "table_4_seed_task_matrix.md"
    fieldnames = ("task", "seed", "margin_regime", "gate0", "mechanism", "predictor", "claim_role")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_markdown_table(md_path, rows, fieldnames)

    width, height = 1320, 600
    col_w = [138, 82, 220, 190, 170, 158, 310]
    x0, y0, row_h = 24, 78, 38
    body: list[str] = [
        svg_text(28, 36, "D. Seed/task replication matrix", size=20, weight=700),
        svg_text(28, 58, "Gate-0 is an identifiability screen; Ant is a separate 8D limited stress point, not part of the pass-rate denominator.", size=13, fill="#4A4F57"),
    ]
    headers = ("Task", "Seed", "Margin", "Gate 0", "Mechanism", "Predictor", "Role")
    x = x0
    for header, width_i in zip(headers, col_w):
        body.append(svg_rect(x, y0, width_i, row_h, fill="#333942"))
        body.append(svg_text(x + 8, y0 + 28, header, size=12, weight=700, fill="#FFFFFF"))
        x += width_i
    for r, row in enumerate(rows):
        y = y0 + row_h * (r + 1)
        vals = [row[name] for name in fieldnames]
        x = x0
        for value, width_i, name in zip(vals, col_w, fieldnames):
            if row["task"] == "Walker/Hopper summary":
                fill = "#EEF2F8"
            else:
                fill = status_color(value) if name in {"margin_regime", "gate0", "mechanism", "predictor"} else "#FFFFFF"
            body.append(svg_rect(x, y, width_i, row_h, fill=fill, stroke="#D7DBE0"))
            short = value.replace("near_marginal_clean_heavy_primary", "near-marginal clean-heavy")
            short = short.replace("near_marginal_limited_stress", "near-marginal stress")
            short = short.replace("near_marginal_unstable", "near-marginal/unstable")
            short = short.replace("strong_pass", "strong pass")
            short = short.replace("go_comparable_pair", "go pair")
            short = short.replace("no_go_cross_silicon_direction", "no-go direction")
            short = short.replace("positive_limited_stress", "positive stress")
            short = short.replace("within_backend_diagnostic_positive", "within-backend diagnostic")
            short = short.replace("auxiliary_only", "aux only")
            short = short.replace("not_run_gate0_no_go", "not eligible")
            short = short.replace("Gate-0 conditional seed matrix", "Gate-0 conditional")
            short = short.replace("Cross-backend no-go diagnostic", "No-go diagnostic")
            short = short.replace("Gate-0 pass-rate estimate", "Pass-rate estimate")
            short = short.replace("Saturation-stress breadth point", "Saturation stress")
            short = short.replace("8D breadth stress point", "8D stress")
            short = short.replace("Gate-0 is an identifiability screen", "Identifiability screen")
            for i, line in enumerate(wrap_lines(short, max(8, int(width_i / 8)))[0:2]):
                body.append(svg_text(x + 8, y + 16 + i * 13, line, size=10.5, weight=700 if row["task"] == "Walker/Hopper summary" else 400))
            x += width_i
    svg_path = output_dir / "figure_4_seed_task_matrix.svg"
    write_svg(svg_path, width, height, body)
    return {"path": rel(svg_path), "csv": rel(csv_path), "markdown": rel(md_path), "rows": rows}


def backend_geometry_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for spec in DATASETS:
        for backend_id, backend_label in BACKEND_LABELS.items():
            mech = mechanism_summary(spec, backend_id)
            geom = geometry_summary(spec, backend_id)
            real_rotated = mechanism_contrast_summary(spec, backend_id, "real_minus_rotated")
            real_shuffled = mechanism_contrast_summary(spec, backend_id, "real_minus_shuffled")
            shuffled_rotated = mechanism_contrast_summary(
                spec, backend_id, "shuffled_minus_rotated"
            )
            rows.append(
                {
                    "task_seed": f"{spec.task_label}-{spec.seed_label}",
                    "backend": backend_label,
                    "n": str(int(mech["pair_count"])),
                    "real_event": fmt(mech["real"], 3),
                    "shuffled_event": fmt(mech["shuffled"], 3),
                    "rotated_event": fmt(mech["rotated"], 3),
                    "real_minus_rotated": fmt(real_rotated["estimate"], 3),
                    "real_minus_rotated_ci": f"[{fmt(real_rotated['ci_low'], 3)}, {fmt(real_rotated['ci_high'], 3)}]",
                    "real_minus_shuffled": fmt(real_shuffled["estimate"], 3),
                    "real_minus_shuffled_ci": f"[{fmt(real_shuffled['ci_low'], 3)}, {fmt(real_shuffled['ci_high'], 3)}]",
                    "shuffled_minus_rotated": fmt(shuffled_rotated["estimate"], 3),
                    "shuffled_minus_rotated_ci": f"[{fmt(shuffled_rotated['ci_low'], 3)}, {fmt(shuffled_rotated['ci_high'], 3)}]",
                    "real_top_cos_p50": fmt(geom["real_top_cos_p50"], 3),
                    "rotated_top_cos_p50": fmt(geom["rotated_top_cos_p50"], 3),
                    "log10_g_ratio_p90": fmt(geom["log10_g_ratio_p90"], 2),
                    "interpretation": geometry_interpretation(spec.key, backend_id),
                    "scope": "main",
                    "figure_role": "bar",
                    "backend_spectrum_note": "",
                }
            )
    for backend_id, backend_label in BACKEND_LABELS.items():
        spec = ANT_STRESS_DATASET
        mech = mechanism_summary(spec, backend_id)
        geom = geometry_summary(spec, backend_id)
        real_rotated = mechanism_contrast_summary(spec, backend_id, "real_minus_rotated")
        real_shuffled = mechanism_contrast_summary(spec, backend_id, "real_minus_shuffled")
        shuffled_rotated = mechanism_contrast_summary(
            spec, backend_id, "shuffled_minus_rotated"
        )
        rows.append(
            {
                "task_seed": f"{spec.task_label}-{spec.seed_label}",
                "backend": backend_label,
                "n": str(int(mech["pair_count"])),
                "real_event": fmt(mech["real"], 3),
                "shuffled_event": fmt(mech["shuffled"], 3),
                "rotated_event": fmt(mech["rotated"], 3),
                "real_minus_rotated": fmt(real_rotated["estimate"], 3),
                "real_minus_rotated_ci": f"[{fmt(real_rotated['ci_low'], 3)}, {fmt(real_rotated['ci_high'], 3)}]",
                "real_minus_shuffled": fmt(real_shuffled["estimate"], 3),
                "real_minus_shuffled_ci": f"[{fmt(real_shuffled['ci_low'], 3)}, {fmt(real_shuffled['ci_high'], 3)}]",
                "shuffled_minus_rotated": fmt(shuffled_rotated["estimate"], 3),
                "shuffled_minus_rotated_ci": f"[{fmt(shuffled_rotated['ci_low'], 3)}, {fmt(shuffled_rotated['ci_high'], 3)}]",
                "real_top_cos_p50": fmt(geom["real_top_cos_p50"], 3),
                "rotated_top_cos_p50": fmt(geom["rotated_top_cos_p50"], 3),
                "log10_g_ratio_p90": fmt(geom["log10_g_ratio_p90"], 2),
                "interpretation": geometry_interpretation(spec.key, backend_id),
                "scope": "limited_stress",
                "figure_role": "table_only",
                "backend_spectrum_note": "",
            }
        )
    gate0 = read_json(ANT_GATE0_SUMMARY)
    pair_rows = {
        tuple(row["backend_pair"]): row
        for row in gate0["pairs"]
    }
    trt_vs_edge = float(pair_rows[("tensorrt_int8", "edgetpu_int8")]["median_norm_ratio"])
    trt_vs_hailo = float(pair_rows[("tensorrt_int8", "hailo_int8")]["median_norm_ratio"])
    rows.append(
        {
            "task_seed": "Ant-8600",
            "backend": TENSORRT_LABEL,
            "n": str(int(gate0["state_count"])),
            "real_event": "NA",
            "shuffled_event": "NA",
            "rotated_event": "NA",
            "real_minus_rotated": "NA",
            "real_minus_rotated_ci": "NA",
            "real_minus_shuffled": "NA",
            "real_minus_shuffled_ci": "NA",
            "shuffled_minus_rotated": "NA",
            "shuffled_minus_rotated_ci": "NA",
            "real_top_cos_p50": "NA",
            "rotated_top_cos_p50": "NA",
            "log10_g_ratio_p90": "NA",
            "interpretation": "Near-FP32 low-error backend; no injection claim",
            "scope": "backend_spectrum",
            "figure_role": "note_only",
            "backend_spectrum_note": (
                f"median ||e_TRT||/||e_EdgeTPU||={trt_vs_edge:.2e}; "
                f"median ||e_TRT||/||e_Hailo||={trt_vs_hailo:.2e}"
            ),
        }
    )
    return rows


def geometry_interpretation(dataset_key: str, backend_id: str) -> str:
    if dataset_key == "ant_sac_8600" and backend_id == "edgetpu_int8":
        return "8D stress; mechanism sign but EdgeTPU ceiling"
    if dataset_key == "ant_sac_8600" and backend_id == "hailo_int8":
        return "8D stress; alignment control positive"
    if dataset_key == "hopper_6100" and backend_id == "hailo_int8":
        return "Alignment evidence; state-locality weak"
    if dataset_key == "hopper_6100" and backend_id == "edgetpu_int8":
        return "Alignment strong; shuffled more risky"
    if dataset_key == "walker2d_5100" and backend_id == "hailo_int8":
        return "State-locality small; weaker coupling"
    return "Strong directional contrast"


def dose_response_rows(
    spec: DatasetSpec,
    backend_id: str,
    *,
    population: str = DOSE_RESPONSE_POPULATION,
) -> list[dict]:
    population_key = f"population_{population}"
    return [
        row
        for row in augmented_rollout_rows(spec, populations=(population,))
        if str(row["backend_id"]) == backend_id
        and str(row["intervention_condition"]) == "real"
        and bool(row.get(population_key, False))
        and bool(row["complete_condition_set"])
        and bool(row["complete_pair_censoring_valid"])
        and math.isfinite(float(row["local_spectral_radius"]))
    ]


def dose_response_curve(
    spec: DatasetSpec,
    backend_id: str,
    *,
    seed_offset: int,
    population: str = DOSE_RESPONSE_POPULATION,
) -> dict[str, object]:
    rows = sorted(
        dose_response_rows(spec, backend_id, population=population),
        key=lambda row: float(row["local_spectral_radius"]),
    )
    if len(rows) < 40:
        return {
            "task": spec.task_label,
            "backend_id": backend_id,
            "backend": BACKEND_LABELS[backend_id],
            "population": population,
            "row_count": len(rows),
            "window_size": 0,
            "points": [],
        }

    window_size = max(80, int(round(len(rows) * DOSE_RESPONSE_WINDOW_FRACTION)))
    window_size = min(window_size, len(rows))
    half_window = window_size // 2
    min_center = half_window
    max_center = len(rows) - (window_size - half_window)
    centers = np.linspace(min_center, max_center, DOSE_RESPONSE_POINT_COUNT)
    centers = sorted({int(round(center)) for center in centers})

    points: list[dict[str, float]] = []
    for point_idx, center in enumerate(centers):
        lo = max(0, center - half_window)
        hi = min(len(rows), lo + window_size)
        lo = max(0, hi - window_size)
        window_rows = rows[lo:hi]
        events = predictor_outcome_values(window_rows, "physics_boundary_event")
        event_count = int(np.sum(events))
        nonevent_count = int(events.size - event_count)
        if event_count < 3 or nonevent_count < 3:
            continue
        aep_scores = predictor_scores(window_rows, "log10_effective_coherent_aep")
        mse_scores = predictor_scores(window_rows, "log10_action_mse")
        clusters = np.asarray([int(row["state_id"]) for row in window_rows], dtype=np.int64)
        rho = np.asarray([float(row["local_spectral_radius"]) for row in window_rows], dtype=float)

        def statistic(indices: np.ndarray) -> float:
            clae_auc_value = roc_auc_score_from_ranks(aep_scores[indices], events[indices])
            mse_auc = roc_auc_score_from_ranks(mse_scores[indices], events[indices])
            return float(clae_auc_value - mse_auc)

        summary = cluster_bootstrap_stat(
            values_len=len(window_rows),
            clusters=clusters,
            statistic_fn=statistic,
            seed=BOOTSTRAP_SEED + seed_offset + point_idx,
        )
        clae_auc_value = roc_auc_score_from_ranks(aep_scores, events)
        mse_auc = roc_auc_score_from_ranks(mse_scores, events)
        points.append(
            {
                "rho_center": float(np.median(rho)),
                "rho_low": float(np.min(rho)),
                "rho_high": float(np.max(rho)),
                "clae_auc": float(clae_auc_value),
                "action_mse_auc": float(mse_auc),
                "auc_gain": float(clae_auc_value - mse_auc),
                "auc_gain_ci_low": float(summary["ci_low"]),
                "auc_gain_ci_high": float(summary["ci_high"]),
                "event_fraction": float(np.mean(events)),
                "row_count": float(len(window_rows)),
                "event_count": float(event_count),
                "nonevent_count": float(nonevent_count),
            }
        )

    return {
        "task": spec.task_label,
        "backend_id": backend_id,
        "backend": BACKEND_LABELS[backend_id],
        "population": population,
        "row_count": len(rows),
        "window_size": window_size,
        "window_fraction": DOSE_RESPONSE_WINDOW_FRACTION,
        "points": points,
    }


def draw_rho_panel(
    body: list[str],
    *,
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
    title: str,
    subtitle: str,
    curves: Sequence[dict[str, object]],
    x_ticks: Sequence[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    body.append(svg_text(panel_x, panel_y - 38, title, size=15, weight=700))
    body.append(svg_text(panel_x, panel_y - 18, subtitle, size=11, fill="#4A4F57"))
    body.append(svg_line(panel_x, panel_y + panel_h, panel_x + panel_w, panel_y + panel_h, stroke=PALETTE["dark"]))
    body.append(svg_line(panel_x, panel_y, panel_x, panel_y + panel_h, stroke=PALETTE["dark"]))
    for tick in (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4):
        if tick < y_min or tick > y_max:
            continue
        ty = y_map(tick, y_min, y_max, panel_y, panel_y + panel_h)
        body.append(svg_line(panel_x, ty, panel_x + panel_w, ty, stroke=PALETTE["grid"], width=0.8))
        body.append(svg_text(panel_x - 8, ty + 4, fmt(tick, 2), size=10, anchor="end"))
    zero_y = y_map(0.0, y_min, y_max, panel_y, panel_y + panel_h)
    body.append(svg_line(panel_x, zero_y, panel_x + panel_w, zero_y, stroke=PALETTE["dark"], width=1.1, dash="4 4"))
    for tick in x_ticks:
        if tick < x_min or tick > x_max:
            continue
        tx = x_map(tick, x_min, x_max, panel_x, panel_x + panel_w)
        body.append(svg_line(tx, panel_y, tx, panel_y + panel_h, stroke=PALETTE["grid"], width=0.8))
        body.append(svg_text(tx, panel_y + panel_h + 18, fmt(tick, 2), size=10, anchor="middle"))
    if x_min <= 1.05 <= x_max:
        tx = x_map(1.05, x_min, x_max, panel_x, panel_x + panel_w)
        body.append(svg_line(tx, panel_y, tx, panel_y + panel_h, stroke=PALETTE["red"], width=1.0, dash="6 5"))
        body.append(svg_text(tx + 5, panel_y + 13, "rho=1.05", size=10, fill=PALETTE["red"]))
    body.append(svg_text(panel_x + panel_w / 2, panel_y + panel_h + 42, "local spectral radius rho", size=12, anchor="middle"))

    colors = {"edgetpu_int8": PALETTE["blue"], "hailo_int8": PALETTE["green"]}
    for curve in curves:
        points = curve["points"]
        if not isinstance(points, list) or not points:
            continue
        color = colors[str(curve["backend_id"])]
        center_points = [
            (
                x_map(float(point["rho_center"]), x_min, x_max, panel_x, panel_x + panel_w),
                y_map(float(point["auc_gain"]), y_min, y_max, panel_y, panel_y + panel_h),
            )
            for point in points
        ]
        upper = [
            (
                x_map(float(point["rho_center"]), x_min, x_max, panel_x, panel_x + panel_w),
                y_map(float(point["auc_gain_ci_high"]), y_min, y_max, panel_y, panel_y + panel_h),
            )
            for point in points
        ]
        lower = [
            (
                x_map(float(point["rho_center"]), x_min, x_max, panel_x, panel_x + panel_w),
                y_map(float(point["auc_gain_ci_low"]), y_min, y_max, panel_y, panel_y + panel_h),
            )
            for point in reversed(points)
        ]
        body.append(svg_polygon(upper + lower, fill=color, opacity=0.14))
        body.append(svg_polyline(center_points, stroke=color, width=2.4))
        for x, y in center_points:
            body.append(svg_circle(x, y, 2.6, fill=color))


def build_rho_dose_response_figure(output_dir: Path) -> dict:
    walker = DATASETS[0]
    hopper = DATASETS[1]
    walker_rows: list[dict[str, object]] = []
    for backend_id in BACKEND_LABELS:
        for population, label in (
            ("near_marginal_horizon_valid", "near-marginal"),
            ("mildly_unstable_horizon_valid", "mildly unstable"),
        ):
            row = mechanism_contrast_summary(
                walker,
                backend_id,
                "real_minus_rotated",
                population=population,
            )
            walker_rows.append(
                {
                    "task": "Walker2d",
                    "backend_id": backend_id,
                    "backend": BACKEND_LABELS[backend_id],
                    "bin": label,
                    "population": population,
                    **row,
                }
            )
    hopper_rows: list[dict[str, object]] = []
    for backend_id in BACKEND_LABELS:
        row = mechanism_contrast_summary(
            hopper,
            backend_id,
            "real_minus_rotated",
            population="hopper_task_generality_primary",
        )
        hopper_rows.append(
            {
                "task": "Hopper",
                "backend_id": backend_id,
                "backend": BACKEND_LABELS[backend_id],
                "bin": "clean-heavy primary",
                "population": "hopper_task_generality_primary",
                **row,
            }
        )

    width, height = 1180, 560
    panel_y, panel_h = 136, 286
    body: list[str] = [
        svg_text(34, 38, "Rho-bin intervention effect: amplification grows before ceiling", size=20, weight=700),
        svg_text(34, 62, "Paired measured - alignment-rotated alert delta; whiskers are 95% trajectory-cluster bootstrap CIs.", size=13, fill="#4A4F57"),
    ]
    body.append(svg_text(34, panel_y + panel_h / 2, "measured - rotated alert delta", size=12, anchor="middle", rotate=-90))

    y_min, y_max = 0.0, 0.58
    left_x, left_w = 88, 610
    right_x, right_w = 790, 270
    for x, w in ((left_x, left_w), (right_x, right_w)):
        draw_axes(
            body,
            x=x,
            y=panel_y,
            width=w,
            height=panel_h,
            y_min=y_min,
            y_max=y_max,
            ticks=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
            label="",
        )

    body.append(svg_text(left_x, 106, "Walker2d-v5: fixed rho bins", size=15, weight=700))
    body.append(svg_text(left_x, 126, "Same paired intervention; only the margin bin changes.", size=11, fill="#4A4F57"))
    body.append(svg_text(right_x, 106, "Hopper-v5", size=15, weight=700))
    body.append(svg_text(right_x, 126, "Single predefined clean-heavy primary.", size=11, fill="#4A4F57"))

    bin_colors = {
        "near-marginal": PALETTE["cyan"],
        "mildly unstable": PALETTE["red"],
        "clean-heavy primary": PALETTE["purple"],
    }
    legend_x, legend_y = 698, 76
    for i, (label, color) in enumerate(
        (
            ("near-marginal", bin_colors["near-marginal"]),
            ("mildly unstable", bin_colors["mildly unstable"]),
            ("Hopper primary", bin_colors["clean-heavy primary"]),
        )
    ):
        lx = legend_x + i * 142
        body.append(svg_rect(lx, legend_y, 14, 14, fill=color))
        body.append(svg_text(lx + 20, legend_y + 12, label, size=12))

    group_centers = {
        "edgetpu_int8": left_x + left_w * 0.30,
        "hailo_int8": left_x + left_w * 0.72,
    }
    bar_w = 38
    for backend_id in BACKEND_LABELS:
        rows = [row for row in walker_rows if row["backend_id"] == backend_id]
        center = group_centers[backend_id]
        for idx, row in enumerate(rows):
            offset = (idx - 0.5) * (bar_w + 10)
            value = float(row["estimate"])
            bx = center + offset - bar_w / 2
            by = y_map(value, y_min, y_max, panel_y, panel_y + panel_h)
            color = bin_colors[str(row["bin"])]
            body.append(svg_rect(bx, by, bar_w, panel_y + panel_h - by, fill=color))
            draw_error_bar(
                body,
                x=bx + bar_w / 2,
                low=float(row["ci_low"]),
                high=float(row["ci_high"]),
                y_min=y_min,
                y_max=y_max,
                top=panel_y,
                bottom=panel_y + panel_h,
                cap_width=12,
            )
            body.append(svg_text(bx + bar_w / 2, by - 7, fmt(value, 2), size=10, anchor="middle", weight=700))
            draw_multiline_label(
                body,
                bx + bar_w / 2,
                panel_y + panel_h + 18,
                str(row["bin"]).replace(" ", "\n"),
                size=10,
                line_height=11,
            )
        body.append(svg_text(center, panel_y + panel_h + 58, BACKEND_LABELS[backend_id], size=12, anchor="middle", weight=700))
        low = float(rows[0]["estimate"])
        high = float(rows[1]["estimate"])
        body.append(svg_text(center, panel_y + 18, f"+{fmt(high - low, 2)}", size=12, anchor="middle", fill=PALETTE["red"], weight=700))

    hopper_centers = {
        "edgetpu_int8": right_x + right_w * 0.34,
        "hailo_int8": right_x + right_w * 0.70,
    }
    for row in hopper_rows:
        center = hopper_centers[str(row["backend_id"])]
        value = float(row["estimate"])
        bx = center - bar_w / 2
        by = y_map(value, y_min, y_max, panel_y, panel_y + panel_h)
        body.append(svg_rect(bx, by, bar_w, panel_y + panel_h - by, fill=bin_colors["clean-heavy primary"]))
        draw_error_bar(
            body,
            x=center,
            low=float(row["ci_low"]),
            high=float(row["ci_high"]),
            y_min=y_min,
            y_max=y_max,
            top=panel_y,
            bottom=panel_y + panel_h,
            cap_width=12,
        )
        body.append(svg_text(center, by - 7, fmt(value, 2), size=10, anchor="middle", weight=700))
        body.append(svg_text(center, panel_y + panel_h + 24, str(row["backend"]), size=12, anchor="middle", weight=700))

    body.append(svg_text(88, 515, "Walker2d shows the intended rho-bin dose response: EdgeTPU 0.263 -> 0.459, Hailo 0.080 -> 0.180.", size=12, fill="#4A4F57"))
    body.append(svg_text(88, 536, "Hopper is shown as the fixed saturation-stress primary, not as a second rho-bin sweep.", size=12, fill="#4A4F57"))
    path = output_dir / "figure_6_rho_dose_response.svg"
    write_svg(path, width, height, body)
    return {"path": rel(path), "walker2d": walker_rows, "hopper": hopper_rows}


def build_backend_geometry(output_dir: Path) -> dict:
    rows = backend_geometry_rows()
    fieldnames = (
        "task_seed",
        "backend",
        "n",
        "real_event",
        "shuffled_event",
        "rotated_event",
        "real_minus_rotated",
        "real_minus_rotated_ci",
        "real_minus_shuffled",
        "real_minus_shuffled_ci",
        "shuffled_minus_rotated",
        "shuffled_minus_rotated_ci",
        "real_top_cos_p50",
        "rotated_top_cos_p50",
        "log10_g_ratio_p90",
        "interpretation",
        "scope",
        "figure_role",
        "backend_spectrum_note",
    )
    csv_path = output_dir / "table_5_backend_geometry.csv"
    md_path = output_dir / "table_5_backend_geometry.md"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_markdown_table(md_path, rows, fieldnames)

    width, height = 1160, 520
    body: list[str] = [
        svg_text(34, 38, "E. Backend geometry: same INT8, different closed-loop coupling", size=20, weight=700),
        svg_text(34, 62, "Signed alert deltas separate state locality from alignment; whiskers are trajectory-cluster CIs.", size=13, fill="#4A4F57"),
    ]
    plot_rows = [row for row in rows if row["figure_role"] == "bar"]
    groups = [f"{row['task_seed']}\n{row['backend']}" for row in plot_rows]
    left, top, chart_w, chart_h = 92, 126, 800, 258
    y_min, y_max = -0.20, 0.45
    draw_axes(
        body,
        x=left,
        y=top,
        width=chart_w,
        height=chart_h,
        y_min=y_min,
        y_max=y_max,
        ticks=(-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4),
        label="Signed alert delta",
    )
    zero_y = y_map(0.0, y_min, y_max, top, top + chart_h)
    body.append(svg_line(left, zero_y, left + chart_w, zero_y, stroke=PALETTE["dark"], width=1.2))
    series = (
        ("real_minus_shuffled", "Measured - shuffled", PALETTE["purple"]),
        ("shuffled_minus_rotated", "Shuffled - rotated", PALETTE["blue"]),
    )
    group_w = chart_w / len(plot_rows)
    bar_w = 30
    for group_idx, row in enumerate(plot_rows):
        center = left + group_idx * group_w + group_w / 2
        for i, (key, _, color) in enumerate(series):
            value = float(row[key])
            bx = center + (i - 0.5) * (bar_w + 4) - bar_w / 2
            value_y = y_map(value, y_min, y_max, top, top + chart_h)
            by = min(value_y, zero_y)
            bar_h = max(abs(zero_y - value_y), 1.0)
            body.append(svg_rect(bx, by, bar_w, bar_h, fill=color))
            ci_low, ci_high = row[f"{key}_ci"].strip("[]").split(", ")
            draw_error_bar(
                body,
                x=bx + bar_w / 2,
                low=float(ci_low),
                high=float(ci_high),
                y_min=y_min,
                y_max=y_max,
                top=top,
                bottom=top + chart_h,
                cap_width=10,
            )
            label_y = value_y - 6 if value >= 0.0 else value_y + 14
            body.append(svg_text(bx + bar_w / 2, label_y, fmt(value, 2), size=10, anchor="middle"))
        draw_multiline_label(body, center, top + chart_h + 22, groups[group_idx], size=11)
        ratio = float(row["log10_g_ratio_p90"])
        body.append(svg_text(center, top + chart_h + 58, f"logG {fmt(ratio, 1)}", size=10, anchor="middle", fill="#4A4F57"))
    legend_x = left + chart_w - 280
    legend_y = 78
    for i, (_, label, color) in enumerate(series):
        body.append(svg_rect(legend_x + i * 150, legend_y, 14, 14, fill=color))
        body.append(svg_text(legend_x + i * 150 + 20, legend_y + 12, label, size=12))
    body.append(svg_text(920, 124, "Geometry note", size=14, weight=700))
    for idx, row in enumerate(plot_rows):
        y = 150 + idx * 76
        body.append(svg_text(920, y, f"{row['task_seed']} {row['backend']}", size=11, weight=700))
        for line_idx, line in enumerate(wrap_lines(row["interpretation"], 24)[0:2]):
            body.append(svg_text(920, y + 18 + line_idx * 14, line, size=11, fill="#4A4F57"))
    svg_path = output_dir / "figure_5_backend_geometry.svg"
    write_svg(svg_path, width, height, body)
    return {"path": rel(svg_path), "csv": rel(csv_path), "markdown": rel(md_path), "rows": rows}


def action_dim_ladder_numeric_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in BREADTH_DATASETS:
        for backend_id, backend_label in BACKEND_LABELS.items():
            real_rotated = mechanism_contrast_summary(
                spec, backend_id, "real_minus_rotated"
            )
            shuffled_rotated = mechanism_contrast_summary(
                spec, backend_id, "shuffled_minus_rotated"
            )
            aep = auc_summary(
                spec,
                backend_id,
                "log10_effective_coherent_aep",
                seed_offset=6100 + len(rows) * 37,
            )
            action_mse = auc_summary(
                spec,
                backend_id,
                "log10_action_mse",
                seed_offset=6200 + len(rows) * 37,
            )
            trace = auc_summary(
                spec,
                backend_id,
                "log10_trace_isotropic_single_pulse_aep",
                seed_offset=6300 + len(rows) * 37,
            )
            top = auc_summary(
                spec,
                backend_id,
                "log10_top_eigen_norm_bound_aep",
                seed_offset=6400 + len(rows) * 37,
            )
            clae_minus_mse = auc_gain_summary(
                spec,
                backend_id,
                "log10_effective_coherent_aep",
                "log10_action_mse",
                seed_offset=6500 + len(rows) * 37,
            )
            clae_minus_trace = auc_gain_summary(
                spec,
                backend_id,
                "log10_effective_coherent_aep",
                "log10_trace_isotropic_single_pulse_aep",
                seed_offset=6600 + len(rows) * 37,
            )
            clae_minus_top = auc_gain_summary(
                spec,
                backend_id,
                "log10_effective_coherent_aep",
                "log10_top_eigen_norm_bound_aep",
                seed_offset=6700 + len(rows) * 37,
            )
            interpretation = "small CLAE-over-trace margin"
            scope = "main"
            if spec.key == "hopper_6100" and backend_id == "hailo_int8":
                interpretation = "large margin despite lower action dimension"
            elif spec.key == "walker2d_5100" and backend_id == "hailo_int8":
                interpretation = "small margin with weaker mechanism effect"
            elif spec.key == "hopper_6100" and backend_id == "edgetpu_int8":
                interpretation = "positive mechanism; small margin"
            elif spec.key == "ant_sac_8600" and backend_id == "edgetpu_int8":
                interpretation = "8D stress; mechanism positive but predictor ceiling"
                scope = "limited_stress"
            elif spec.key == "ant_sac_8600" and backend_id == "hailo_int8":
                interpretation = "8D stress; auxiliary predictor positive"
                scope = "limited_stress"
            rows.append(
                {
                    "task_seed": f"{spec.task_label}-{spec.seed_label}",
                    "task": spec.task_label,
                    "seed": spec.seed_label,
                    "population": spec.population,
                    "action_dim": action_dim(spec),
                    "backend_id": backend_id,
                    "backend": backend_label,
                    "pair_count": real_rotated["pair_count"],
                    "real_minus_rotated": real_rotated,
                    "shuffled_minus_rotated": shuffled_rotated,
                    "clae_auc": aep,
                    "action_mse_auc": action_mse,
                    "trace_auc": trace,
                    "top_eigen_auc": top,
                    "clae_minus_action_mse": clae_minus_mse,
                    "clae_minus_trace": clae_minus_trace,
                    "clae_minus_top": clae_minus_top,
                    "interpretation": interpretation,
                    "scope": scope,
                }
            )
    return rows


def action_dim_ladder_table_rows(rows: Sequence[dict[str, object]]) -> list[dict[str, str]]:
    table_rows: list[dict[str, str]] = []
    for row in rows:
        real_rotated = row["real_minus_rotated"]
        shuffled_rotated = row["shuffled_minus_rotated"]
        aep = row["clae_auc"]
        action_mse = row["action_mse_auc"]
        trace = row["trace_auc"]
        top = row["top_eigen_auc"]
        clae_minus_mse = row["clae_minus_action_mse"]
        clae_minus_trace = row["clae_minus_trace"]
        clae_minus_top = row["clae_minus_top"]
        assert isinstance(real_rotated, dict)
        assert isinstance(shuffled_rotated, dict)
        assert isinstance(aep, dict)
        assert isinstance(action_mse, dict)
        assert isinstance(trace, dict)
        assert isinstance(top, dict)
        assert isinstance(clae_minus_mse, dict)
        assert isinstance(clae_minus_trace, dict)
        assert isinstance(clae_minus_top, dict)
        table_rows.append(
            {
                "task_seed": str(row["task_seed"]),
                "action_dim": str(row["action_dim"]),
                "backend": str(row["backend"]),
                "population": str(row["population"]),
                "n": str(int(float(row["pair_count"]))),
                "real_minus_rotated_event_delta": fmt(float(real_rotated["estimate"]), 3),
                "real_minus_rotated_ci": f"[{fmt(float(real_rotated['ci_low']), 3)}, {fmt(float(real_rotated['ci_high']), 3)}]",
                "shuffled_minus_rotated_event_delta": fmt(float(shuffled_rotated["estimate"]), 3),
                "clae_auc": fmt(float(aep["estimate"]), 3),
                "action_mse_auc": fmt(float(action_mse["estimate"]), 3),
                "trace_isotropic_auc": fmt(float(trace["estimate"]), 3),
                "top_eigen_auc": fmt(float(top["estimate"]), 3),
                "clae_minus_action_mse_auc": fmt(float(clae_minus_mse["estimate"]), 3),
                "clae_minus_trace_auc": fmt(float(clae_minus_trace["estimate"]), 3),
                "clae_minus_trace_ci": f"[{fmt(float(clae_minus_trace['ci_low']), 3)}, {fmt(float(clae_minus_trace['ci_high']), 3)}]",
                "clae_minus_top_eigen_auc": fmt(float(clae_minus_top["estimate"]), 3),
                "interpretation": str(row["interpretation"]),
                "scope": str(row["scope"]),
            }
        )
    return table_rows


def build_action_dim_ladder(output_dir: Path) -> dict:
    rows = action_dim_ladder_numeric_rows()
    table_rows = action_dim_ladder_table_rows(rows)
    fieldnames = (
        "task_seed",
        "action_dim",
        "backend",
        "population",
        "n",
        "real_minus_rotated_event_delta",
        "real_minus_rotated_ci",
        "shuffled_minus_rotated_event_delta",
        "clae_auc",
        "action_mse_auc",
        "trace_isotropic_auc",
        "top_eigen_auc",
        "clae_minus_action_mse_auc",
        "clae_minus_trace_auc",
        "clae_minus_trace_ci",
        "clae_minus_top_eigen_auc",
        "interpretation",
        "scope",
    )
    csv_path = output_dir / "table_6_action_dim_ladder.csv"
    md_path = output_dir / "table_6_action_dim_ladder.md"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
    write_markdown_table(md_path, table_rows, fieldnames)

    width, height = 1260, 660
    body: list[str] = [
        svg_text(34, 38, "G. Task/dimension breadth: mechanism extends, predictor margin is not monotone", size=20, weight=700),
        svg_text(34, 62, "Hopper(3D), Walker2d(6D), and Ant(8D limited stress); whiskers are 95% CIs where the event outcome is estimable.", size=13, fill="#4A4F57"),
    ]
    panel_y, panel_h = 132, 270
    left_x, panel_w, gap = 88, 410, 112
    right_x = left_x + panel_w + gap
    y_specs = (
        (
            left_x,
            "Mechanism effect",
            "real - alignment-rotated event delta",
            0.0,
            0.60,
            (0.0, 0.15, 0.3, 0.45, 0.6),
            "real_minus_rotated",
        ),
        (
            right_x,
            "Predictor alignment margin",
            "CLAE - trace-isotropic AUC",
            -0.02,
            0.17,
            (0.0, 0.05, 0.1, 0.15),
            "clae_minus_trace",
        ),
    )
    for x, title, ylabel, y_min, y_max, ticks, _ in y_specs:
        body.append(svg_text(x, 108, title, size=15, weight=700))
        draw_axes(
            body,
            x=x,
            y=panel_y,
            width=panel_w,
            height=panel_h,
            y_min=y_min,
            y_max=y_max,
            ticks=ticks,
            label=ylabel,
        )
        zero_y = y_map(0.0, y_min, y_max, panel_y, panel_y + panel_h)
        body.append(svg_line(x, zero_y, x + panel_w, zero_y, stroke=PALETTE["dark"], width=1.0, dash="4 4"))
        for dim, label in ((3, "Hopper\n3D"), (6, "Walker2d\n6D"), (8, "Ant\n8D stress")):
            tx = x_map(dim, 2.4, 8.6, x, x + panel_w)
            body.append(svg_line(tx, panel_y, tx, panel_y + panel_h, stroke=PALETTE["grid"], width=0.8))
            draw_multiline_label(body, tx, panel_y + panel_h + 22, label, size=11)
        body.append(svg_text(x + panel_w / 2, panel_y + panel_h + 58, "action dimension", size=12, anchor="middle"))

    backend_colors = {"edgetpu_int8": PALETTE["blue"], "hailo_int8": PALETTE["green"]}
    backend_offsets = {"edgetpu_int8": -0.11, "hailo_int8": 0.11}
    for row in rows:
        backend_id = str(row["backend_id"])
        color = backend_colors[backend_id]
        dim = float(row["action_dim"]) + backend_offsets[backend_id]
        for x, _, _, y_min, y_max, _, key in y_specs:
            summary = row[key]
            assert isinstance(summary, dict)
            value = float(summary["estimate"])
            px = x_map(dim, 2.4, 8.6, x, x + panel_w)
            if not math.isfinite(value):
                body.append(svg_text(px, panel_y + panel_h / 2, "ceiling", size=10, anchor="middle", fill=PALETTE["red"]))
                continue
            py = y_map(value, y_min, y_max, panel_y, panel_y + panel_h)
            draw_error_bar(
                body,
                x=px,
                low=float(summary["ci_low"]),
                high=float(summary["ci_high"]),
                y_min=y_min,
                y_max=y_max,
                top=panel_y,
                bottom=panel_y + panel_h,
                color=PALETTE["dark"],
                cap_width=10,
            )
            body.append(svg_circle(px, py, 6.0, fill=color, stroke=PALETTE["dark"], stroke_width=0.8))
            body.append(svg_text(px, py - 12, fmt(value, 2), size=10, anchor="middle"))

    legend_x, legend_y = 1055, 126
    body.append(svg_text(legend_x, legend_y - 18, "Backend", size=13, weight=700))
    for idx, (backend_id, label) in enumerate(BACKEND_LABELS.items()):
        ly = legend_y + idx * 28
        body.append(svg_circle(legend_x + 8, ly + 4, 6.0, fill=backend_colors[backend_id], stroke=PALETTE["dark"], stroke_width=0.8))
        body.append(svg_text(legend_x + 24, ly + 9, label, size=12))
    note_x, note_y = 88, 508
    body.append(svg_text(note_x, note_y, "Reading", size=13, weight=700))
    notes = (
        "1D alignment is degenerate; current 3D/6D/8D points do not support a monotone dim-only law.",
        "Ant(8D) is retained as breadth/stress evidence: mechanism sign is positive, predictor is auxiliary only.",
    )
    for idx, note in enumerate(notes):
        x = note_x + idx * 520
        y = note_y + 26
        for line_idx, line in enumerate(wrap_lines(note, 58)[0:2]):
            body.append(svg_text(x, y + line_idx * 14, line, size=11, fill="#4A4F57"))

    path = output_dir / "figure_7_action_dim_ladder.svg"
    write_svg(path, width, height, body)
    return {"path": rel(path), "csv": rel(csv_path), "markdown": rel(md_path), "rows": table_rows}


def write_markdown_table(
    path: Path, rows: Sequence[dict[str, str]], fieldnames: Sequence[str]
) -> None:
    lines = [
        "| " + " | ".join(fieldnames) + " |",
        "| " + " | ".join("---" for _ in fieldnames) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[name]) for name in fieldnames) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_readme(output_dir: Path, artifacts: dict, sources: list[Path]) -> None:
    readme = output_dir / "README.md"
    lines = [
        "# CLAE Paper-Facing Core Figures",
        "",
        "Generated by `./.venv_layer1/bin/python scripts/build_paper_figures.py --output-dir paper/figures`.",
        "Reviewer-facing scope summaries are generated by",
        "`./.venv_layer1/bin/python scripts/build_iclr27_scope_figures.py`.",
        "The online backend-runtime figure is generated by",
        "`./.venv_layer1/bin/python scripts/build_online_backend_clae_figure.py --figure-dir paper/figures`.",
        "PDF exports are generated from the SVGs with `python3 scripts/convert_svg_figures_to_pdf.py --input-dir paper/figures`.",
        "",
        "## Figures",
        "",
        "- `figure_1_open_loop_auc.{svg,pdf}`: open-loop action-error AUCs against divergence surrogate events, with bootstrap CIs.",
        "- `figure_2_mechanism_controls_layer1.{svg,pdf}`: Walker2d replication forest for paired `real - alignment-rotated` divergence-surrogate deltas, with applied-norm ratios and a nine-condition same-state control ladder.",
        "- `figure_3_clae_vs_baselines_auc.{svg,pdf}`: coherent CLAE vs open-loop and alignment-blind screening baselines, with bootstrap CIs and a Walker2d EdgeTPU CI-overlap zoom inset.",
        "- `figure_4_seed_task_matrix.{svg,pdf}`: Gate-0-conditional seed/task matrix plus Ant limited stress row.",
        "- `figure_5_backend_geometry.{svg,pdf}`: Walker2d/Hopper backend state-locality and alignment divergence-surrogate contrasts with paired CIs.",
        "- `figure_6_rho_dose_response.{svg,pdf}`: binned rho-regime intervention effect, using paired `real - alignment-rotated` divergence-surrogate deltas.",
        "- `figure_7_online_backend_clae.{svg,pdf}`: 256-state online backend-runtime rollout audit with coherent CLAE decile ranking and rotated-injection ablation.",
        "- `figure_7_action_dim_ladder.{svg,pdf}`: Hopper(3D), Walker2d(6D), and Ant(8D limited stress) breadth reanalysis.",
        "- `figure_control_ladder_full.{svg,pdf}`: standalone nine-condition Walker2d-5100 control ladder.",
        "- `figure_app_control_alignment_distribution.{svg,pdf}`: statewise random-permutation/measured coherent-CLAE ECDF.",
        "- `figure_app_health_boundary_geometry.{svg,pdf}`: dimension-aware health-normal and endpoint comparison.",
        "- `figure_app_prevalence_attenuation.{svg,pdf}`: within-policy noise attenuation versus cross-panel regime mix.",
        "- `figure_endpoint_evidence_ladder.{svg,pdf}`: endpoint hierarchy from analytic amplification to unestimated deployment prevalence.",
        "- `figure_app_linearization_fidelity.{svg,pdf}`: compact full-row versus no-alert fidelity summary.",
        "",
        "## Tables",
        "",
        "- `table_4_seed_task_matrix.{csv,md}`",
        "- `table_5_backend_geometry.{csv,md}`",
        "- `table_6_action_dim_ladder.{csv,md}`",
        "- `table_7_online_backend_clae.{csv,md}`",
        "- `table_7_eligible_replication_summary.{csv,md}` is generated separately by `scripts/build_eligible_replication_table.py` for Appendix Table 1.",
        "- `table_8_divergence_surrogate_event_composition.{csv,md}` is generated separately by `scripts/analyze_boundary_margin_event_composition.py` for the divergence-surrogate composition audit.",
        "- `table_app_control_seed_sensitivity.csv`: randomized secondary controls are `shuffled_same_norm` and `gaussian_matched_mse`.",
        "- `table_app_cost_accounting.csv`",
        "- `table_app_cross_backend_discrimination.csv`",
        "- `table_app_cross_backend_discrimination_pooled.csv`",
        "- `table_app_linearization_fidelity.csv`: includes no-alert conditional log-$R^2$ and Spearman diagnostics for the stored-rollout local-tube audit.",
        "- `table_app_walker2d_5700_mechanism_controls.csv`",
        "",
        "## Caption Notes",
        "",
        "- Predictor-only AUC intervals use `5000` state-cluster replicates from the row-level rollout tables.",
        "- Paired intervention-effect intervals use `5000` trajectory-cluster replicates over nominal episode IDs where available. Figure 2 reads the Walker2d trajectory-cluster intervals from `table_7_eligible_replication_summary.{csv,md}`.",
        "- Part 1: open-loop action-error metrics are near chance for Hopper and weak/inconsistent across task/backend pairs.",
        "- Part 2: Walker2d supplies the clean intervention contrast `real > alignment-rotated` across audited seeds/backends, with rotated/real applied-delta norm ratios shown next to the paired effect estimates. The control ladder shows that measured-minus-random is positive but modest and that most of the headline contrast comes from deliberate low-gain anti-alignment.",
        "- Part 3: coherent CLAE is the primary rollout-free screening metric; trace/top-eigen baselines are alignment-blind dynamics controls and can overlap CLAE in EdgeTPU slices, highlighted by the Walker2d EdgeTPU zoom inset.",
        "- Part 4: the seed/task matrix reports Gate-0 pass rate directly for Walker2d/Hopper: 2 strong, 1 weak, and 6 no-go outcomes across 9 trained policies. Ant is a separate limited 8D stress point.",
        "- Part 5: `real - shuffled` visualizes state-locality directly, while `shuffled - rotated` carries the alignment-control contrast. TensorRT on Ant is kept in the generated backend-geometry table as an appendix spectrum case, not in the main figure and not as an injection replicate.",
        "- Part 6: Walker2d uses fixed near-marginal vs mildly-unstable bins to show paired intervention-effect growth with trajectory-cluster CIs; Hopper is shown as the predefined clean-heavy saturation-stress primary.",
        "- Part 7: Online backend-runtime rollout is an artifact-specific sanity check. FP32 has no divergence-surrogate events, nominal-index real injection and online backend rollout move risk in the same direction, and top coherent-CLAE deciles are high-risk under online runtime execution.",
        "- Appendix breadth: the current 3D/6D/8D points do not establish a monotone action-dimension law. Ant is retained as breadth/stress evidence: mechanism sign is positive, predictor use is auxiliary because EdgeTPU is at event ceiling.",
        "- Divergence surrogate event composition: the main-panel `H=20` events are audited as actual health-boundary crossings versus surrogate-only margin-exceedance events. In the current main panels, they are surrogate-only, so the label is interpreted as a short-horizon divergence proxy rather than raw Gym termination.",
        "- Cross-backend discrimination: the E3b stored-data audit uses same-state EdgeTPU/Hailo windows with post-clip effective norm ratio in `[0.8, 1.25]`; exact norm matching would make trace/top-eigen norm-bound scores tie by construction.",
        "",
        "## Source Files",
        "",
    ]
    for source in sources:
        lines.append(f"- `{rel(source)}` sha256 `{sha256(source)}`")
    lines.extend(
        [
            "",
            "## Machine-Readable Summary",
            "",
            "- `paper_figure_data.json` contains the exact plotted values and output manifest.",
            "",
        ]
    )
    generated = "\n".join(lines)
    # paper/figures/README.md also documents generators other than this one, so
    # writing it unconditionally silently deletes their sections. Only create it
    # when absent; otherwise leave it alone and drop the generated text beside it
    # so a maintainer can reconcile the difference deliberately.
    if not readme.exists():
        readme.write_text(generated, encoding="utf-8")
        return
    if readme.read_text(encoding="utf-8") == generated:
        return
    sidecar = output_dir / "README.generated.md"
    sidecar.write_text(generated, encoding="utf-8")
    print(
        f"note: {readme} differs from this generator's output and was left unchanged; "
        f"regenerated text written to {sidecar}",
        file=sys.stderr,
    )


def collect_sources() -> list[Path]:
    sources = [
        LAYER1_SUMMARY,
        REPLICATION_MATRIX_SUMMARY,
        REPLICATION_MATRIX_CONFIG,
        ANT_GATE0_SUMMARY,
        TRAJECTORY_BOOTSTRAP_TABLE,
        WALKER2D_5400_CONTRAST_TABLE,
        WALKER2D_5700_CONTRAST_TABLE,
        WALKER2D_5800_CONTRAST_TABLE,
        WALKER2D_5100_5400_APPLIED_NORM_TABLE,
        WALKER2D_5700_5800_APPLIED_NORM_TABLE,
        WALKER2D_5700_PRECISION_APPLIED_NORM_TABLE,
        WALKER2D_5700_PRECISION_MECHANISM_CONTROL_TABLE,
        PAPER_WALKER2D_5700_MECHANISM_CONTROL_TABLE,
        CROSS_BACKEND_DISCRIMINATION_TABLE,
        CROSS_BACKEND_DISCRIMINATION_POOLED_TABLE,
        PAPER_CROSS_BACKEND_DISCRIMINATION_TABLE,
        PAPER_CROSS_BACKEND_DISCRIMINATION_POOLED_TABLE,
        LINEARIZATION_FIDELITY_SUMMARY_TABLE,
        PAPER_LINEARIZATION_FIDELITY_SUMMARY_TABLE,
        CONTROL_LADDER_SUMMARY,
    ]
    for spec in BREADTH_DATASETS:
        sources.extend(
            [
                spec.predictor_csv,
                spec.mechanism_csv,
                spec.geometry_csv,
                spec.rollout_csv,
                spec.projection_predictor_csv,
                spec.projection_arrays_npz,
                spec.controls_arrays_npz,
            ]
        )
    return sources


def build_all(output_dir: Path) -> dict:
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in collect_sources():
        if not source.exists():
            raise FileNotFoundError(source)
    layer1 = read_json(LAYER1_SUMMARY)
    artifacts = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": [
            {"path": rel(source), "sha256": sha256(source)}
            for source in collect_sources()
        ],
        "figures": {},
        "tables": {},
    }
    artifacts["figures"]["open_loop_auc"] = build_open_loop_auc_figure(output_dir)
    artifacts["figures"]["mechanism_controls_layer1"] = build_mechanism_figure(
        output_dir, layer1
    )
    artifacts["figures"]["clae_vs_baselines_auc"] = build_predictor_auc_figure(output_dir)
    seed_task = build_seed_task_matrix(output_dir)
    backend_geometry = build_backend_geometry(output_dir)
    artifacts["figures"]["rho_bin_intervention_effect"] = build_rho_dose_response_figure(output_dir)
    action_dim_ladder = build_action_dim_ladder(output_dir)
    artifacts["tables"]["seed_task_matrix"] = seed_task
    artifacts["tables"]["backend_geometry"] = backend_geometry
    artifacts["figures"]["action_dim_ladder"] = action_dim_ladder
    artifacts["tables"]["action_dim_ladder"] = action_dim_ladder
    data_path = output_dir / "paper_figure_data.json"
    data_path.write_text(json.dumps(artifacts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    build_readme(output_dir, artifacts, collect_sources())
    return artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "paper/figures",
        help="Directory for generated SVG figures and tables.",
    )
    parser.add_argument(
        "--mechanism-only",
        action="store_true",
        help="Rebuild Figure 2 and update its manifest entry only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mechanism_only:
        output_dir = (
            args.output_dir
            if args.output_dir.is_absolute()
            else REPO_ROOT / args.output_dir
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        for source in (
            LAYER1_SUMMARY,
            ELIGIBLE_REPLICATION_TABLE,
            CONTROL_LADDER_SUMMARY,
        ):
            if not source.exists():
                raise FileNotFoundError(source)
        result = build_mechanism_figure(
            output_dir,
            read_json(LAYER1_SUMMARY),
        )
        data_path = output_dir / "paper_figure_data.json"
        if data_path.exists():
            artifacts = read_json(data_path)
            artifacts["generated_utc"] = datetime.now(timezone.utc).isoformat()
            artifacts.setdefault("figures", {})[
                "mechanism_controls_layer1"
            ] = result
            source_files = artifacts.setdefault("source_files", [])
            source_files = [
                row
                for row in source_files
                if not str(row.get("path", "")).endswith(
                    (
                        "/random_control_condition_rates.csv",
                        "/control_ladder_summary.csv",
                    )
                )
            ]
            source_files.append(
                {
                    "path": rel(CONTROL_LADDER_SUMMARY),
                    "sha256": sha256(CONTROL_LADDER_SUMMARY),
                }
            )
            artifacts["source_files"] = source_files
            data_path.write_text(
                json.dumps(artifacts, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps({"output_dir": rel(output_dir), "artifact": result}, indent=2))
        return
    artifacts = build_all(args.output_dir)
    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    print(json.dumps({"output_dir": rel(output_dir), "artifacts": artifacts}, indent=2))


if __name__ == "__main__":
    main()
