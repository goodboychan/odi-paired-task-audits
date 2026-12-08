#!/usr/bin/env python3
"""Analyze the locked M8 matched-level FetchReach outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.stats import friedmanchisquare


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e12_outcome import holm_adjust  # noqa: E402
from aep.iclr27.e18 import sha256_file, validate_hashed_files  # noqa: E402
from aep.iclr27.e21 import family_range_bootstrap  # noqa: E402
from aep.iclr27.e23_outcome import (  # noqa: E402
    exact_sign_flip_pvalue,
    paired_policy_contrasts,
    policy_bootstrap_mean_interval,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m8_dfc_level1_stage_b_v1.json"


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


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"true", "1"}


def _friedman(matrix: np.ndarray) -> tuple[float, float]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3 or not np.all(np.isfinite(values)):
        raise ValueError("Friedman input must be a finite matrix with at least three columns")
    if np.all(values == values[:, :1]):
        return 0.0, 1.0
    result = friedmanchisquare(*(values[:, index] for index in range(values.shape[1])))
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    if not np.isfinite(statistic) or not np.isfinite(p_value):
        return 0.0, 1.0
    return statistic, p_value


def _family_matrix(
    rows: list[dict[str, str]], variants: list[str], level: str
) -> tuple[list[int], np.ndarray, np.ndarray]:
    selected = [
        row
        for row in rows
        if row["cohort"] == "single_policy_eight_rule_family" and row["level"] == level
    ]
    seeds = sorted({int(row["episode_seed"]) for row in selected})
    by_key = {
        (int(row["episode_seed"]), row["variant_id"]): row for row in selected
    }
    if len(by_key) != len(seeds) * len(variants):
        raise RuntimeError(f"M8 {level} family support differs")
    returns = np.asarray(
        [[float(by_key[(seed, variant)]["return"]) for variant in variants] for seed in seeds],
        dtype=np.float64,
    )
    success = np.asarray(
        [
            [float(_as_bool(by_key[(seed, variant)]["terminal_success"])) for variant in variants]
            for seed in seeds
        ],
        dtype=np.float64,
    )
    return seeds, returns, success


def _family_summary(
    values: np.ndarray,
    variants: list[str],
    *,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    means = np.mean(values, axis=0)
    statistic, p_value = _friedman(values)
    lower, upper = family_range_bootstrap(
        values,
        reps=bootstrap_replicates,
        seed=bootstrap_seed,
    )
    best = int(np.argmax(means))
    worst = int(np.argmin(means))
    return {
        "episode_count": int(values.shape[0]),
        "artifact_count": int(values.shape[1]),
        "artifact_mean_returns": {
            variant: float(means[index]) for index, variant in enumerate(variants)
        },
        "best_variant": variants[best],
        "worst_variant": variants[worst],
        "best_minus_worst_mean_return_range": float(means[best] - means[worst]),
        "selection_aware_range_bootstrap_95_ci": [lower, upper],
        "friedman_statistic": float(statistic),
        "friedman_raw_p": float(p_value),
    }


def _policy_summary(
    rows: list[dict[str, str]],
    *,
    level: str,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    contrasts = paired_policy_contrasts(
        [row for row in rows if row["cohort"] == "eight_policy_early_middle_replication"],
        condition_a=f"phase_early_{level}",
        condition_b=f"phase_middle_{level}",
    )
    values = np.asarray([row["mean_return_contrast"] for row in contrasts], dtype=np.float64)
    lower, upper = policy_bootstrap_mean_interval(
        values,
        seed=bootstrap_seed,
        replicates=bootstrap_replicates,
    )
    return contrasts, {
        "policy_count": int(values.size),
        "mean_return_contrast": float(np.mean(values)),
        "median_return_contrast": float(np.median(values)),
        "policy_bootstrap_95_ci": [lower, upper],
        "exact_two_sided_sign_flip_raw_p": exact_sign_flip_pvalue(values),
    }


def _historical_reproduction(
    rows: list[dict[str, str]], config: Mapping[str, Any]
) -> dict[str, Any]:
    historical = config["secondary_inference"]["historical_episode_tables"]
    old_family = _read_csv(_resolve(historical["single_policy"]))
    old_cross = _read_csv(_resolve(historical["cross_policy"]))
    new_level0 = [row for row in rows if row["level"] == "level0"]

    old_family_map = {
        (row["condition"].removeprefix("e20_hailo_"), int(row["episode_seed"])): float(
            row["return"]
        )
        for row in old_family
        if row["condition"].startswith("e20_hailo_")
    }
    family_differences = []
    for row in new_level0:
        if row["cohort"] != "single_policy_eight_rule_family":
            continue
        key = (row["variant_id"], int(row["episode_seed"]))
        family_differences.append(float(row["return"]) - old_family_map[key])

    old_cross_map = {
        (int(row["policy_seed"]), row["condition"].removeprefix("hailo_"), int(row["episode_seed"])): float(row["return"])
        for row in old_cross
        if row["condition"] in {"hailo_phase_early", "hailo_phase_middle"}
    }
    cross_differences = []
    for row in new_level0:
        if row["cohort"] != "eight_policy_early_middle_replication":
            continue
        key = (int(row["policy_seed"]), row["variant_id"], int(row["episode_seed"]))
        cross_differences.append(float(row["return"]) - old_cross_map[key])

    def summarize(values: list[float]) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        return {
            "row_count": int(array.size),
            "mean_return_difference": float(np.mean(array)),
            "maximum_absolute_return_difference": float(np.max(np.abs(array))),
            "exact_row_count": int(np.sum(array == 0.0)),
        }

    return {
        "single_policy_family": summarize(family_differences),
        "cross_policy_replication": summarize(cross_differences),
    }


def analyze(config_path: Path) -> dict[str, Any]:
    config = _read_json(config_path)
    if config["status"] != "locked_before_m8_task_outcomes":
        raise RuntimeError("M8 analysis config is not locked")
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="M8 fixed input")
    validate_hashed_files(
        config["locked_runtime_files"], repo_root=REPO_ROOT, label="M8 runtime"
    )
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    outcome_summary_path = outcome_dir / "m8_task_outcome_summary.json"
    outcome = _read_json(outcome_summary_path)
    if outcome["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("M8 task outcome is not ready for analysis")
    if outcome["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("M8 task outcome used a different lock")
    episode_table = _resolve(outcome["episode_table_path"])
    if outcome["episode_table_sha256"] != sha256_file(episode_table):
        raise RuntimeError("M8 episode table hash differs")
    rows = _read_csv(episode_table)
    if len(rows) != 24576:
        raise RuntimeError("M8 episode table row count differs")

    primary = config["primary_inference"]
    variants = [str(value) for value in config["evaluation"]["single_policy_family"]["variants"]]
    family_by_level: dict[str, dict[str, Any]] = {}
    family_matrices: dict[str, np.ndarray] = {}
    success_by_level: dict[str, np.ndarray] = {}
    for offset, level in enumerate(config["evaluation"]["levels"]):
        _seeds, matrix, success = _family_matrix(rows, variants, str(level))
        family_matrices[str(level)] = matrix
        success_by_level[str(level)] = success
        family_by_level[str(level)] = _family_summary(
            matrix,
            variants,
            bootstrap_seed=int(primary["family_bootstrap_seed"]) + offset,
            bootstrap_replicates=int(primary["bootstrap_replicates"]),
        )
        family_by_level[str(level)]["terminal_success_by_variant"] = {
            variant: float(np.mean(success[:, index]))
            for index, variant in enumerate(variants)
        }

    policy_rows: dict[str, list[dict[str, Any]]] = {}
    policy_by_level: dict[str, dict[str, Any]] = {}
    for offset, level in enumerate(config["evaluation"]["levels"]):
        contrasts, summary = _policy_summary(
            rows,
            level=str(level),
            bootstrap_seed=int(primary["policy_bootstrap_seed"]) + offset,
            bootstrap_replicates=int(primary["bootstrap_replicates"]),
        )
        policy_rows[str(level)] = contrasts
        policy_by_level[str(level)] = summary

    raw_primary = {
        "level1_eight_rule_family": family_by_level["level1"]["friedman_raw_p"],
        "level1_eight_policy_contrast": policy_by_level["level1"][
            "exact_two_sided_sign_flip_raw_p"
        ],
    }
    adjusted = holm_adjust(raw_primary)
    family_by_level["level1"]["holm_p_across_m8_primary_tests"] = adjusted[
        "level1_eight_rule_family"
    ]
    policy_by_level["level1"]["holm_p_across_m8_primary_tests"] = adjusted[
        "level1_eight_policy_contrast"
    ]
    threshold = float(primary["practical_threshold_return"])
    family_ci = family_by_level["level1"]["selection_aware_range_bootstrap_95_ci"]
    family_success = bool(
        adjusted["level1_eight_rule_family"] <= float(primary["alpha"])
        and family_ci[0] > threshold
    )
    policy_level1 = policy_by_level["level1"]
    policy_success = bool(
        adjusted["level1_eight_policy_contrast"] <= float(primary["alpha"])
        and policy_level1["policy_bootstrap_95_ci"][0] > 0.0
        and policy_level1["median_return_contrast"] > threshold
    )

    interaction_matrix = family_matrices["level1"] - family_matrices["level0"]
    interaction_statistic, interaction_p = _friedman(interaction_matrix)
    level0_policy = {
        int(row["policy_seed"]): float(row["mean_return_contrast"])
        for row in policy_rows["level0"]
    }
    level1_policy = {
        int(row["policy_seed"]): float(row["mean_return_contrast"])
        for row in policy_rows["level1"]
    }
    policy_interaction_values = np.asarray(
        [level1_policy[seed] - level0_policy[seed] for seed in sorted(level0_policy)],
        dtype=np.float64,
    )
    interaction_low, interaction_high = policy_bootstrap_mean_interval(
        policy_interaction_values,
        seed=int(config["secondary_inference"]["interaction_bootstrap_seed"]),
        replicates=int(primary["bootstrap_replicates"]),
    )

    output_dir = _resolve(config["paths"]["analysis_dir"])
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite M8 analysis: {output_dir}")
    output_dir.mkdir(parents=True)
    policy_table = [
        {
            "policy_seed": seed,
            "level0_early_minus_middle_return": level0_policy[seed],
            "level1_early_minus_middle_return": level1_policy[seed],
            "level1_minus_level0_contrast_change": level1_policy[seed] - level0_policy[seed],
        }
        for seed in sorted(level0_policy)
    ]
    _write_csv(output_dir / "m8_policy_contrasts.csv", policy_table)
    family_table = []
    for index, variant in enumerate(variants):
        family_table.append(
            {
                "variant_id": variant,
                "level0_mean_return": float(np.mean(family_matrices["level0"][:, index])),
                "level1_mean_return": float(np.mean(family_matrices["level1"][:, index])),
                "level1_minus_level0_mean_return": float(np.mean(interaction_matrix[:, index])),
                "level0_terminal_success": float(np.mean(success_by_level["level0"][:, index])),
                "level1_terminal_success": float(np.mean(success_by_level["level1"][:, index])),
            }
        )
    _write_csv(output_dir / "m8_family_condition_summary.csv", family_table)

    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": (
            "both_level1_headlines_persist"
            if family_success and policy_success
            else "one_level1_headline_persists"
            if family_success or policy_success
            else "both_level1_headlines_miss"
        ),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(outcome_summary_path.relative_to(REPO_ROOT)),
        "outcome_summary_sha256": sha256_file(outcome_summary_path),
        "episode_table_path": str(episode_table.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(episode_table),
        "primary": {
            "holm_adjusted_p": adjusted,
            "level1_eight_rule_family": {
                **family_by_level["level1"],
                "success": family_success,
                "success_rule": primary["family_success_rule"],
            },
            "level1_eight_policy_contrast": {
                **policy_by_level["level1"],
                "success": policy_success,
                "success_rule": primary["policy_success_rule"],
            },
        },
        "secondary": {
            "matched_level0_eight_rule_family": family_by_level["level0"],
            "matched_level0_eight_policy_contrast": policy_by_level["level0"],
            "family_rule_by_level_interaction": {
                "friedman_statistic": float(interaction_statistic),
                "friedman_raw_p": float(interaction_p),
                "variant_mean_level1_minus_level0": {
                    variant: float(np.mean(interaction_matrix[:, index]))
                    for index, variant in enumerate(variants)
                },
            },
            "policy_contrast_by_level_interaction": {
                "mean_change": float(np.mean(policy_interaction_values)),
                "policy_bootstrap_95_ci": [interaction_low, interaction_high],
                "exact_two_sided_sign_flip_p": exact_sign_flip_pvalue(
                    policy_interaction_values
                ),
            },
            "historical_level0_reproduction": _historical_reproduction(rows, config),
        },
        "interpretation_boundary": (
            "M8 estimates robustness to a forced optimization-level change on the tested "
            "CPU DFC 3.33.1 path. It is not an independent replication and does not isolate "
            "Bias Correction from every other optimization-level-dependent transformation."
        ),
    }
    summary_path = output_dir / "m8_result_summary.json"
    _write_json(summary_path, summary)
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
