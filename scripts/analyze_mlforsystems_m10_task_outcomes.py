#!/usr/bin/env python3
"""Analyze the locked M10 calibration-budget FetchReach outcomes.

Primary: eight-rule paired Friedman with the selection-aware best-to-worst
return range, at the two full-budget specs (level0_calibset256 and
level3_calibset256), Holm-adjusted across those two tests as in M8 and M9.

Secondary, all declared in the Stage-A lock before outcome access: the budget
contrast within each level, the unclamped-AdaRound contrast, and a
pre-registered bimodality check that restricts the family to the six rules other
than phase_middle and phase_late.
"""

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

DEFAULT_CONFIG = (
    REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_b_v1.json"
)
CATASTROPHIC = ("phase_middle", "phase_late")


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
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean: {value}")


def _friedman(matrix: np.ndarray) -> tuple[float, float]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3 or not np.all(np.isfinite(values)):
        raise ValueError("Friedman input must be a finite matrix with at least three columns")
    if np.all(values == values[:, :1]):
        return 0.0, 1.0
    result = friedmanchisquare(*(values[:, index] for index in range(values.shape[1])))
    statistic, p_value = float(result.statistic), float(result.pvalue)
    if not np.isfinite(statistic) or not np.isfinite(p_value):
        return 0.0, 1.0
    return statistic, p_value


def _matrix(
    rows: list[dict[str, str]], variants: list[str], spec: str
) -> tuple[np.ndarray, np.ndarray]:
    selected = [row for row in rows if row["build_spec"] == spec]
    seeds = sorted({int(row["episode_seed"]) for row in selected})
    by_key = {(int(row["episode_seed"]), row["variant_id"]): row for row in selected}
    if len(by_key) != len(seeds) * len(variants):
        raise RuntimeError(f"M10 {spec} family support differs")
    returns = np.asarray(
        [[float(by_key[(seed, v)]["return"]) for v in variants] for seed in seeds],
        dtype=np.float64,
    )
    success = np.asarray(
        [[float(_as_bool(by_key[(seed, v)]["terminal_success"])) for v in variants] for seed in seeds],
        dtype=np.float64,
    )
    return returns, success


def _family_summary(
    values: np.ndarray, variants: list[str], *, bootstrap_seed: int, replicates: int
) -> dict[str, Any]:
    means = np.mean(values, axis=0)
    statistic, p_value = _friedman(values)
    lower, upper = family_range_bootstrap(values, reps=replicates, seed=bootstrap_seed)
    best, worst = int(np.argmax(means)), int(np.argmin(means))
    return {
        "episode_count": int(values.shape[0]),
        "artifact_count": int(values.shape[1]),
        "artifact_mean_returns": {v: float(means[i]) for i, v in enumerate(variants)},
        "best_variant": variants[best],
        "worst_variant": variants[worst],
        "best_minus_worst_mean_return_range": float(means[best] - means[worst]),
        "selection_aware_range_bootstrap_95_ci": [lower, upper],
        "friedman_statistic": float(statistic),
        "friedman_raw_p": float(p_value),
    }


def _paired_mean_interval(values: np.ndarray) -> dict[str, Any]:
    """Episode-paired mean difference with a normal-approximation interval."""
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    standard_error = float(array.std(ddof=1) / np.sqrt(array.size))
    return {
        "mean": mean,
        "standard_error": standard_error,
        "ci_95": [mean - 1.96 * standard_error, mean + 1.96 * standard_error],
        "episode_count": int(array.size),
    }


def analyze(config_path: Path) -> dict[str, Any]:
    config = _read_json(config_path)
    if config["status"] != "locked_before_m10_task_outcomes":
        raise RuntimeError("M10 analysis config is not locked")
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="M10 fixed input")
    validate_hashed_files(config["locked_runtime_files"], repo_root=REPO_ROOT, label="M10 runtime")

    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    outcome_summary_path = outcome_dir / "m10_task_outcome_summary.json"
    outcome = _read_json(outcome_summary_path)
    if outcome["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("M10 task outcome is not ready for analysis")
    if outcome["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("M10 task outcome used a different lock")
    episode_table = _resolve(outcome["episode_table_path"])
    if outcome["episode_table_sha256"] != sha256_file(episode_table):
        raise RuntimeError("M10 episode table hash differs")
    rows = _read_csv(episode_table)
    expected_rows = int(config["evaluation"]["expected_episode_count"])
    if len(rows) != expected_rows:
        raise RuntimeError(f"M10 episode table row count differs: {len(rows)} != {expected_rows}")

    primary = config["primary_inference"]
    alpha = float(primary["alpha"])
    threshold = float(primary["practical_threshold_return"])
    replicates = int(primary["bootstrap_replicates"])
    specs = [str(value) for value in config["evaluation"]["build_specs"]]
    variants = [str(v) for v in config["evaluation"]["single_policy_family"]["variants"]]
    benign = [v for v in variants if v not in CATASTROPHIC]
    benign_index = [variants.index(v) for v in benign]

    matrices: dict[str, np.ndarray] = {}
    successes: dict[str, np.ndarray] = {}
    by_spec: dict[str, dict[str, Any]] = {}
    benign_by_spec: dict[str, dict[str, Any]] = {}
    for offset, spec in enumerate(specs):
        returns, success = _matrix(rows, variants, spec)
        matrices[spec] = returns
        successes[spec] = success
        summary = _family_summary(
            returns,
            variants,
            bootstrap_seed=int(primary["family_bootstrap_seed"]) + offset,
            replicates=replicates,
        )
        summary["terminal_success_by_variant"] = {
            v: float(np.mean(success[:, i])) for i, v in enumerate(variants)
        }
        by_spec[spec] = summary
        restricted = _family_summary(
            returns[:, benign_index],
            benign,
            bootstrap_seed=int(config["secondary_inference"]["bimodality_bootstrap_seed"]) + offset,
            replicates=replicates,
        )
        restricted["material_at_practical_threshold"] = bool(
            restricted["selection_aware_range_bootstrap_95_ci"][0] > threshold
        )
        benign_by_spec[spec] = restricted

    # ---- Primary: two full-budget family tests, Holm across them ----
    primary_specs = [str(value) for value in primary["specs"]]
    raw = {spec: float(by_spec[spec]["friedman_raw_p"]) for spec in primary_specs}
    adjusted = holm_adjust(raw)
    primary_results = {}
    for spec in primary_specs:
        ci_lower = float(by_spec[spec]["selection_aware_range_bootstrap_95_ci"][0])
        primary_results[spec] = {
            **by_spec[spec],
            "holm_p": adjusted[spec],
            "success": bool(adjusted[spec] <= alpha and ci_lower > threshold),
            "success_rule": primary["success_rule"],
        }

    # ---- Secondary: budget and level contrasts, episode-paired ----
    contrasts: dict[str, Any] = {}
    for label, (small, large) in config["secondary_inference"]["budget_contrasts"].items():
        differences = (matrices[large] - matrices[small]).mean(axis=1)
        contrasts[label] = {
            "from": small,
            "to": large,
            **_paired_mean_interval(differences),
            "range_change": float(
                by_spec[large]["best_minus_worst_mean_return_range"]
                - by_spec[small]["best_minus_worst_mean_return_range"]
            ),
        }
    for label, (base, learned) in config["secondary_inference"]["level_contrasts"].items():
        differences = (matrices[learned] - matrices[base]).mean(axis=1)
        contrasts[label] = {
            "from": base,
            "to": learned,
            **_paired_mean_interval(differences),
            "range_change": float(
                by_spec[learned]["best_minus_worst_mean_return_range"]
                - by_spec[base]["best_minus_worst_mean_return_range"]
            ),
        }

    output_dir = _resolve(config["paths"]["analysis_dir"])
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite M10 analysis: {output_dir}")
    output_dir.mkdir(parents=True)

    _write_csv(
        output_dir / "m10_spec_summary.csv",
        [
            {
                "build_spec": spec,
                "requested_optimization_level": 0 if spec.startswith("level0") else 3,
                "calibset_size": 64 if spec.endswith("calibset64") else 256,
                "best_variant": by_spec[spec]["best_variant"],
                "worst_variant": by_spec[spec]["worst_variant"],
                "range": by_spec[spec]["best_minus_worst_mean_return_range"],
                "range_ci_lower": by_spec[spec]["selection_aware_range_bootstrap_95_ci"][0],
                "range_ci_upper": by_spec[spec]["selection_aware_range_bootstrap_95_ci"][1],
                "friedman_raw_p": by_spec[spec]["friedman_raw_p"],
                "benign_six_range": benign_by_spec[spec]["best_minus_worst_mean_return_range"],
                "benign_six_ci_lower": benign_by_spec[spec][
                    "selection_aware_range_bootstrap_95_ci"
                ][0],
                "benign_six_ci_upper": benign_by_spec[spec][
                    "selection_aware_range_bootstrap_95_ci"
                ][1],
                "benign_six_material": benign_by_spec[spec]["material_at_practical_threshold"],
            }
            for spec in specs
        ],
    )
    _write_csv(
        output_dir / "m10_rule_condition_summary.csv",
        [
            {
                "variant_id": variant,
                **{f"{spec}_mean_return": float(np.mean(matrices[spec][:, i])) for spec in specs},
                **{
                    f"{spec}_terminal_success": float(np.mean(successes[spec][:, i]))
                    for spec in specs
                },
            }
            for i, variant in enumerate(variants)
        ],
    )

    successes_flag = [primary_results[spec]["success"] for spec in primary_specs]
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": (
            "both_full_budget_headlines_persist"
            if all(successes_flag)
            else "one_full_budget_headline_persists"
            if any(successes_flag)
            else "both_full_budget_headlines_miss"
        ),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(outcome_summary_path.relative_to(REPO_ROOT)),
        "outcome_summary_sha256": sha256_file(outcome_summary_path),
        "episode_table_path": str(episode_table.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(episode_table),
        "primary": {
            "specs": primary_specs,
            "multiplicity": primary["multiplicity"],
            "holm_adjusted_p": adjusted,
            "results": primary_results,
        },
        "secondary": {
            "all_build_specs": by_spec,
            "bimodality_check": {
                "excluded_rules": list(CATASTROPHIC),
                "practical_threshold_return": threshold,
                "by_build_spec": benign_by_spec,
                "material_at_any_spec": any(
                    record["material_at_practical_threshold"] for record in benign_by_spec.values()
                ),
            },
            "contrasts": contrasts,
        },
        "interpretation_boundary": (
            "M10 supplies the full 256-row representative set, so no learned stage is clamped "
            "and level 3 runs AdaRound at its production default. It remains a CPU DFC 3.33.1 "
            "result on one policy family, it is outcome-informed rather than an independent "
            "replication, and the calibset-64 arms consume the head block of the 256-row set "
            "rather than the stride-4 subsample the earlier families used."
        ),
    }
    _write_json(output_dir / "m10_result_summary.json", summary)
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
