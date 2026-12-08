#!/usr/bin/env python3
"""Analyze the prospectively locked E14 paired unforced return audit."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e12_outcome import (  # noqa: E402
    holm_adjust,
    paired_bootstrap_interval,
    paired_sign_flip_pvalue,
)
from aep.iclr27.e14 import (  # noqa: E402
    BACKEND_IDS,
    CONDITIONS,
    REWARD_COMPONENTS,
    primary_interpretation,
    seed_block,
    sha256_file,
    validate_lock,
    validate_runtime_hashes,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e14_ant73102_unforced_return_v1.json"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean: {value}")


def _paired_interval(values: np.ndarray, *, reps: int, seed: int) -> tuple[float, float]:
    return paired_bootstrap_interval(values, reps=reps, seed=seed)


def analyze(config_path: Path) -> dict[str, Any]:
    config = _read_json(config_path)
    validate_lock(config)
    validate_runtime_hashes(config, repo_root=REPO_ROOT)
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    summary_path = outcome_dir / "e14_unforced_return_outcome_summary.json"
    outcome_summary = _read_json(summary_path)
    table_path = outcome_dir / "e14_unforced_return_episode_table.csv"
    if outcome_summary["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("E14 outcome used a different lock configuration")
    if outcome_summary["episode_table_sha256"] != sha256_file(table_path):
        raise RuntimeError("E14 outcome table hash differs")
    if outcome_summary["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E14 outcome stage is not complete")

    rows = _read_csv(table_path)
    by_condition: dict[str, dict[int, dict[str, str]]] = {condition: {} for condition in CONDITIONS}
    for row in rows:
        condition = row["condition"]
        if condition not in by_condition:
            raise RuntimeError(f"unexpected E14 condition: {condition}")
        seed = int(row["episode_seed"])
        if seed in by_condition[condition]:
            raise RuntimeError(f"duplicate E14 condition/seed: {condition}/{seed}")
        by_condition[condition][seed] = row
    expected_seeds = seed_block(config["evaluation"])
    if any(sorted(by_condition[condition]) != expected_seeds for condition in CONDITIONS):
        raise RuntimeError("E14 paired seed support differs from the lock")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E14 contains a non-finite episode")
    residual = max(abs(float(row["reward_component_residual"])) for row in rows)
    if residual > 1.0e-8:
        raise RuntimeError("E14 reward decomposition no longer sums to return")

    inference = config["primary_inference"]
    reps = int(inference["bootstrap_replicates"])
    draws = int(inference["sign_flip_draws"])
    raw_pvalues: dict[str, float] = {}
    primary_rows: list[dict[str, Any]] = []
    differences: dict[str, np.ndarray] = {}
    for index, backend_id in enumerate(BACKEND_IDS):
        fp32 = np.asarray(
            [float(by_condition["fp32"][seed]["return"]) for seed in expected_seeds]
        )
        backend = np.asarray(
            [float(by_condition[backend_id][seed]["return"]) for seed in expected_seeds]
        )
        delta = fp32 - backend
        differences[backend_id] = delta
        low, high = _paired_interval(
            delta,
            reps=reps,
            seed=int(inference["bootstrap_seed"]) + index,
        )
        raw_p = paired_sign_flip_pvalue(
            delta,
            draws=draws,
            seed=int(inference["sign_flip_seed"]) + index,
        )
        raw_pvalues[backend_id] = raw_p
        primary_rows.append(
            {
                "backend_id": backend_id,
                "pair_count": len(expected_seeds),
                "fp32_mean_return": float(np.mean(fp32)),
                "backend_mean_return": float(np.mean(backend)),
                "return_degradation_mean": float(np.mean(delta)),
                "return_degradation_percent_of_fp32": float(100.0 * np.mean(delta) / np.mean(fp32)),
                "return_degradation_ci_low": low,
                "return_degradation_ci_high": high,
                "positive_pair_count": int(np.sum(delta > 0.0)),
                "zero_pair_count": int(np.sum(delta == 0.0)),
                "two_sided_sign_flip_p": raw_p,
                "holm_adjusted_p": None,
                "interpretation": None,
            }
        )
    adjusted = holm_adjust(raw_pvalues)
    for row in primary_rows:
        backend_id = str(row["backend_id"])
        row["holm_adjusted_p"] = adjusted[backend_id]
        row["interpretation"] = primary_interpretation(
            ci_low=float(row["return_degradation_ci_low"]),
            ci_high=float(row["return_degradation_ci_high"]),
            holm_p=adjusted[backend_id],
            alpha=float(inference["holm_alpha"]),
            practical_threshold=float(inference["practical_threshold_return"]),
        )

    secondary_rows: list[dict[str, Any]] = []
    metrics = (
        "forward_progress_m",
        "length",
        *(f"{name}_total" for name in REWARD_COMPONENTS),
    )
    for backend_index, backend_id in enumerate(BACKEND_IDS):
        fp32_rows = by_condition["fp32"]
        backend_rows = by_condition[backend_id]
        row: dict[str, Any] = {
            "backend_id": backend_id,
            "fp32_termination_rate": float(
                np.mean([_as_bool(fp32_rows[seed]["native_health_termination"]) for seed in expected_seeds])
            ),
            "backend_termination_rate": float(
                np.mean([_as_bool(backend_rows[seed]["native_health_termination"]) for seed in expected_seeds])
            ),
            "backend_minus_fp32_termination_rate": float(
                np.mean(
                    [
                        _as_bool(backend_rows[seed]["native_health_termination"])
                        - _as_bool(fp32_rows[seed]["native_health_termination"])
                        for seed in expected_seeds
                    ]
                )
            ),
            "common_full_length_pair_count": int(
                sum(
                    int(fp32_rows[seed]["length"]) == 1000
                    and int(backend_rows[seed]["length"]) == 1000
                    for seed in expected_seeds
                )
            ),
        }
        for metric_index, metric in enumerate(metrics):
            delta = np.asarray(
                [float(fp32_rows[seed][metric]) - float(backend_rows[seed][metric]) for seed in expected_seeds]
            )
            low, high = _paired_interval(
                delta,
                reps=reps,
                seed=int(inference["secondary_bootstrap_seed"])
                + 100 * backend_index
                + metric_index,
            )
            row[f"{metric}_degradation_mean"] = float(np.mean(delta))
            row[f"{metric}_degradation_ci_low"] = low
            row[f"{metric}_degradation_ci_high"] = high
        full_seeds = [
            seed
            for seed in expected_seeds
            if int(fp32_rows[seed]["length"]) == 1000
            and int(backend_rows[seed]["length"]) == 1000
        ]
        row["common_full_length_return_degradation_mean_descriptive"] = (
            float(
                np.mean(
                    [
                        float(fp32_rows[seed]["return"])
                        - float(backend_rows[seed]["return"])
                        for seed in full_seeds
                    ]
                )
            )
            if full_seeds
            else None
        )
        secondary_rows.append(row)

    result_dir = _resolve(config["paths"]["result_doc_dir"])
    if result_dir.exists():
        raise FileExistsError("refusing to overwrite E14 result directory")
    result_dir.mkdir(parents=True, exist_ok=False)
    tracked_table = result_dir / "e14_unforced_return_episode_table.csv"
    shutil.copyfile(table_path, tracked_table)
    primary_path = result_dir / "e14_primary_return_results.csv"
    secondary_path = result_dir / "e14_return_decomposition_results.csv"
    _write_csv(primary_path, primary_rows)
    _write_csv(secondary_path, secondary_rows)
    statuses = [str(row["interpretation"]) for row in primary_rows]
    overall_status = (
        "practically_large_degradation_on_both_backends"
        if statuses.count("detected_practically_large_degradation") == 2
        else "positive_at_least_one_backend"
        if any(status.startswith("detected_") for status in statuses)
        else "no_registered_positive_backend"
    )
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment_id": config["experiment_id"],
        "status": overall_status,
        "scope": "single selected Ant-73102 policy, unforced 1000-step online total-artifact effect on task return",
        "prohibited_claims": config["scope"]["prohibited_interpretations"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(summary_path),
        "outcome_summary_sha256": sha256_file(summary_path),
        "tracked_episode_table": {
            "path": str(tracked_table.relative_to(REPO_ROOT)),
            "sha256": sha256_file(tracked_table),
        },
        "primary_results": primary_rows,
        "secondary_results": secondary_rows,
        "maximum_reward_component_residual": residual,
        "primary_table_sha256": sha256_file(primary_path),
        "secondary_table_sha256": sha256_file(secondary_path),
    }
    result_summary_path = result_dir / "e14_result_summary.json"
    result_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    readme = result_dir / "README.md"
    readme.write_text(
        "# E14 Unforced Ant Return Audit\n\n"
        f"Locked result status: `{overall_status}`.\n\n"
        "The primary endpoint is paired 1000-step task return, not a health-boundary "
        "failure endpoint. This total-artifact audit does not isolate CLAE, error direction, "
        "or policy-population prevalence. Reward components and progress decompose the same "
        "task-performance effect and are not independent primary evidence.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    analyze(_resolve(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
