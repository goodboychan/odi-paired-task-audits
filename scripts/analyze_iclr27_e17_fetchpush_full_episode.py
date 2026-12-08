#!/usr/bin/env python3
"""Analyze the prospectively locked E17 FetchPush full-episode audit."""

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
from aep.iclr27.e17 import (  # noqa: E402
    BACKEND_IDS,
    CONDITIONS,
    primary_interpretation,
    seed_block,
    sha256_file,
    validate_hashed_files,
    validate_outcome_lock,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e17_fetchpush_full_episode_v1.json"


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


def _interval(values: np.ndarray, *, reps: int, seed: int) -> tuple[float, float]:
    return paired_bootstrap_interval(values, reps=reps, seed=seed)


def analyze(config_path: Path) -> dict[str, Any]:
    config = _read_json(config_path)
    validate_outcome_lock(config)
    validate_hashed_files(
        config["fixed_inputs"],
        repo_root=REPO_ROOT,
        label="fixed input",
    )
    validate_hashed_files(
        config["locked_runtime_files"],
        repo_root=REPO_ROOT,
        label="runtime",
    )
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    summary_path = outcome_dir / "e17_fetchpush_outcome_summary.json"
    outcome_summary = _read_json(summary_path)
    table_path = outcome_dir / "e17_fetchpush_full_episode_table.csv"
    if outcome_summary["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("E17 outcome used a different lock configuration")
    if outcome_summary["episode_table_sha256"] != sha256_file(table_path):
        raise RuntimeError("E17 outcome table hash differs")
    if outcome_summary["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E17 outcome stage is not complete")

    rows = _read_csv(table_path)
    by_condition: dict[str, dict[int, dict[str, str]]] = {condition: {} for condition in CONDITIONS}
    for row in rows:
        condition = row["condition"]
        if condition not in by_condition:
            raise RuntimeError(f"unexpected E17 condition: {condition}")
        seed = int(row["episode_seed"])
        if seed in by_condition[condition]:
            raise RuntimeError(f"duplicate E17 condition/seed: {condition}/{seed}")
        by_condition[condition][seed] = row
    expected_seeds = seed_block(config["evaluation"])
    if any(sorted(by_condition[condition]) != expected_seeds for condition in CONDITIONS):
        raise RuntimeError("E17 paired seed support differs from the lock")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E17 contains a non-finite episode")
    episode_cap = int(config["evaluation"]["episode_cap"])
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError("E17 contains a short episode")
    maximum_reward_residual = max(abs(float(row["dense_reward_distance_residual"])) for row in rows)
    if maximum_reward_residual > 1.0e-8:
        raise RuntimeError("E17 dense reward identity failed")
    maximum_initial_mismatch = max(
        abs(
            float(by_condition[condition][seed]["initial_goal_distance_m"])
            - float(by_condition["fp32"][seed]["initial_goal_distance_m"])
        )
        for condition in BACKEND_IDS
        for seed in expected_seeds
    )
    if maximum_initial_mismatch > 1.0e-12:
        raise RuntimeError("E17 paired initial goal distances differ")

    inference = config["primary_inference"]
    reps = int(inference["bootstrap_replicates"])
    draws = int(inference["sign_flip_draws"])
    raw_pvalues: dict[str, float] = {}
    primary_rows: list[dict[str, Any]] = []
    for backend_index, backend_id in enumerate(BACKEND_IDS):
        fp32 = np.asarray([float(by_condition["fp32"][seed]["return"]) for seed in expected_seeds])
        backend = np.asarray(
            [float(by_condition[backend_id][seed]["return"]) for seed in expected_seeds]
        )
        delta = fp32 - backend
        low, high = _interval(
            delta,
            reps=reps,
            seed=int(inference["bootstrap_seed"]) + backend_index,
        )
        raw_p = paired_sign_flip_pvalue(
            delta,
            draws=draws,
            seed=int(inference["sign_flip_seed"]) + backend_index,
        )
        raw_pvalues[backend_id] = raw_p
        primary_rows.append(
            {
                "backend_id": backend_id,
                "pair_count": len(expected_seeds),
                "fp32_mean_return": float(np.mean(fp32)),
                "backend_mean_return": float(np.mean(backend)),
                "return_degradation_mean": float(np.mean(delta)),
                "return_degradation_percent_of_fp32_magnitude": float(
                    100.0 * np.mean(delta) / abs(np.mean(fp32))
                ),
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
    continuous_metrics = (
        "final_goal_distance_m",
        "minimum_goal_distance_m",
        "mean_poststep_goal_distance_m",
        "action_saturation_fraction",
    )
    for backend_index, backend_id in enumerate(BACKEND_IDS):
        fp32_rows = by_condition["fp32"]
        backend_rows = by_condition[backend_id]
        result: dict[str, Any] = {
            "backend_id": backend_id,
            "fp32_terminal_success_rate": float(
                np.mean([_as_bool(fp32_rows[seed]["terminal_success"]) for seed in expected_seeds])
            ),
            "backend_terminal_success_rate": float(
                np.mean(
                    [_as_bool(backend_rows[seed]["terminal_success"]) for seed in expected_seeds]
                )
            ),
            "fp32_ever_success_rate": float(
                np.mean([_as_bool(fp32_rows[seed]["ever_success"]) for seed in expected_seeds])
            ),
            "backend_ever_success_rate": float(
                np.mean([_as_bool(backend_rows[seed]["ever_success"]) for seed in expected_seeds])
            ),
        }
        secondary_seed = int(inference["secondary_bootstrap_seed"]) + 100 * backend_index
        for metric_index, metric in enumerate(continuous_metrics):
            backend_minus_fp32 = np.asarray(
                [
                    float(backend_rows[seed][metric]) - float(fp32_rows[seed][metric])
                    for seed in expected_seeds
                ]
            )
            low, high = _interval(
                backend_minus_fp32,
                reps=reps,
                seed=secondary_seed + metric_index,
            )
            result[f"{metric}_backend_minus_fp32_mean"] = float(np.mean(backend_minus_fp32))
            result[f"{metric}_backend_minus_fp32_ci_low"] = low
            result[f"{metric}_backend_minus_fp32_ci_high"] = high
        for metric_index, metric in enumerate(("terminal_success", "ever_success"), start=20):
            fp32_minus_backend = np.asarray(
                [
                    float(_as_bool(fp32_rows[seed][metric]))
                    - float(_as_bool(backend_rows[seed][metric]))
                    for seed in expected_seeds
                ]
            )
            low, high = _interval(
                fp32_minus_backend,
                reps=reps,
                seed=secondary_seed + metric_index,
            )
            result[f"{metric}_loss_mean"] = float(np.mean(fp32_minus_backend))
            result[f"{metric}_loss_ci_low"] = low
            result[f"{metric}_loss_ci_high"] = high
        secondary_rows.append(result)

    result_dir = _resolve(config["paths"]["result_doc_dir"])
    if result_dir.exists():
        raise FileExistsError("refusing to overwrite E17 result directory")
    result_dir.mkdir(parents=True, exist_ok=False)
    tracked_table = result_dir / "e17_fetchpush_full_episode_table.csv"
    shutil.copyfile(table_path, tracked_table)
    primary_path = result_dir / "e17_primary_return_results.csv"
    secondary_path = result_dir / "e17_secondary_task_results.csv"
    _write_csv(primary_path, primary_rows)
    _write_csv(secondary_path, secondary_rows)
    interpretations = [str(row["interpretation"]) for row in primary_rows]
    if all(value == "detected_practically_large_return_degradation" for value in interpretations):
        overall_status = "practically_large_return_degradation_on_both_backends"
    elif any(value.startswith("detected_return_degradation") for value in interpretations):
        overall_status = "return_degradation_on_at_least_one_backend"
    elif all(
        value == "return_effect_bounded_within_practical_threshold" for value in interpretations
    ):
        overall_status = "both_return_effects_bounded_within_0p5"
    elif any(value == "detected_practically_large_return_improvement" for value in interpretations):
        overall_status = "return_improvement_on_at_least_one_backend"
    else:
        overall_status = "no_registered_positive_backend"

    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment_id": config["experiment_id"],
        "status": overall_status,
        "scope": "one fixed FetchPushDense-v4 BC policy and two fixed online compiled artifacts",
        "prohibited_claims": config["scope"]["prohibited_interpretations"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(summary_path.relative_to(REPO_ROOT)),
        "outcome_summary_sha256": sha256_file(summary_path),
        "tracked_episode_table": {
            "path": str(tracked_table.relative_to(REPO_ROOT)),
            "sha256": sha256_file(tracked_table),
        },
        "primary_results": primary_rows,
        "secondary_results": secondary_rows,
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "primary_table_sha256": sha256_file(primary_path),
        "secondary_table_sha256": sha256_file(secondary_path),
    }
    result_summary_path = result_dir / "e17_result_summary.json"
    result_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    readme = result_dir / "README.md"
    readme.write_text(
        "# E17 FetchPush Full-Episode Task Audit\n\n"
        f"Locked result status: `{overall_status}`.\n\n"
        "The sole primary endpoint is paired 50-step dense task return. Success "
        "and goal-distance rows are secondary task decompositions and cannot "
        "rescue the two-backend primary family. E17 does not isolate CLAE or "
        "error direction.\n",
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
