#!/usr/bin/env python3
"""Analyze the prospectively locked E21 FetchReach artifact-family audit."""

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
from scipy.stats import friedmanchisquare, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e12_outcome import holm_adjust, paired_bootstrap_interval  # noqa: E402
from aep.iclr27.e18 import seed_block, sha256_file, validate_hashed_files  # noqa: E402
from aep.iclr27.e21 import (  # noqa: E402
    BACKENDS,
    CONDITIONS,
    REFERENCE_RECONCILIATION_PAIRS,
    SCALAR_MATCHED_PAIRS,
    VARIANT_IDS,
    batched_sign_flip_pvalue,
    condition_for_candidate,
    family_range_bootstrap,
    family_interpretation,
    pair_interpretation,
    validate_outcome_lock,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e21_fetchreach_artifact_family_v1.json"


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
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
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
    raise ValueError(f"invalid boolean value: {value}")


def _paired_values(
    by_condition: dict[str, dict[int, dict[str, str]]],
    condition: str,
    seeds: list[int],
    field: str,
) -> np.ndarray:
    return np.asarray(
        [float(by_condition[condition][seed][field]) for seed in seeds],
        dtype=np.float64,
    )


def _paired_bool_values(
    by_condition: dict[str, dict[int, dict[str, str]]],
    condition: str,
    seeds: list[int],
    field: str,
) -> np.ndarray:
    return np.asarray(
        [float(_as_bool(by_condition[condition][seed][field])) for seed in seeds],
        dtype=np.float64,
    )


def analyze(config_path: Path) -> dict[str, Any]:
    config = _read_json(config_path)
    validate_outcome_lock(config)
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="fixed input")
    validate_hashed_files(config["locked_runtime_files"], repo_root=REPO_ROOT, label="runtime")

    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    summary_path = outcome_dir / "e21_fetchreach_artifact_family_outcome_summary.json"
    table_path = outcome_dir / "e21_fetchreach_artifact_family_episode_table.csv"
    outcome_summary = _read_json(summary_path)
    if outcome_summary["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("E21 outcome used a different lock configuration")
    if outcome_summary["episode_table_sha256"] != sha256_file(table_path):
        raise RuntimeError("E21 outcome table hash differs")
    if outcome_summary["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E21 outcome stage is not complete")

    rows = _read_csv(table_path)
    by_condition: dict[str, dict[int, dict[str, str]]] = {
        condition: {} for condition in CONDITIONS
    }
    for row in rows:
        condition = row["condition"]
        if condition not in by_condition:
            raise RuntimeError(f"unexpected E21 condition: {condition}")
        seed = int(row["episode_seed"])
        if seed in by_condition[condition]:
            raise RuntimeError(f"duplicate E21 condition/seed: {condition}/{seed}")
        by_condition[condition][seed] = row
    expected_seeds = seed_block(config["evaluation"])
    if any(sorted(by_condition[condition]) != expected_seeds for condition in CONDITIONS):
        raise RuntimeError("E21 paired seed support differs from the lock")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E21 contains a non-finite episode")
    episode_cap = int(config["evaluation"]["episode_cap"])
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError("E21 contains a short episode")
    maximum_reward_residual = max(abs(float(row["dense_reward_distance_residual"])) for row in rows)
    if maximum_reward_residual > 1.0e-8:
        raise RuntimeError("E21 dense reward identity failed")
    maximum_initial_mismatch = max(
        abs(
            float(by_condition[condition][seed]["initial_goal_distance_m"])
            - float(by_condition["fp32"][seed]["initial_goal_distance_m"])
        )
        for condition in CONDITIONS[1:]
        for seed in expected_seeds
    )
    if maximum_initial_mismatch > 1.0e-12:
        raise RuntimeError("E21 paired initial goal distances differ")

    inference = config["primary_inference"]
    bootstrap_reps = int(inference["bootstrap_replicates"])
    family_rows: list[dict[str, Any]] = []
    raw_family_p: dict[str, float] = {}
    family_matrices: dict[str, np.ndarray] = {}
    for backend_index, backend in enumerate(BACKENDS):
        conditions = [condition_for_candidate(f"{backend}.{variant}") for variant in VARIANT_IDS]
        matrix = np.column_stack(
            [_paired_values(by_condition, condition, expected_seeds, "return") for condition in conditions]
        )
        family_matrices[backend] = matrix
        result = friedmanchisquare(*[matrix[:, index] for index in range(matrix.shape[1])])
        raw_family_p[backend] = float(result.pvalue)
        means = np.mean(matrix, axis=0)
        best_index = int(np.argmax(means))
        worst_index = int(np.argmin(means))
        range_low, range_high = family_range_bootstrap(
            matrix,
            reps=bootstrap_reps,
            seed=int(inference["bootstrap_seed"]) + backend_index,
        )
        family_rows.append(
            {
                "backend": backend,
                "seed_count": len(expected_seeds),
                "artifact_count": len(conditions),
                "friedman_statistic": float(result.statistic),
                "friedman_raw_p": float(result.pvalue),
                "friedman_holm_p": None,
                "best_condition": conditions[best_index],
                "best_mean_return": float(means[best_index]),
                "worst_condition": conditions[worst_index],
                "worst_mean_return": float(means[worst_index]),
                "fixed_family_return_range": float(means[best_index] - means[worst_index]),
                "range_bootstrap_ci_low": range_low,
                "range_bootstrap_ci_high": range_high,
                "practical_threshold_return": float(inference["practical_threshold_return"]),
                "interpretation": None,
            }
        )
    adjusted_family = holm_adjust(raw_family_p)
    for row in family_rows:
        backend = str(row["backend"])
        row["friedman_holm_p"] = adjusted_family[backend]
        row["interpretation"] = family_interpretation(
            holm_p=adjusted_family[backend],
            range_ci_low=float(row["range_bootstrap_ci_low"]),
            practical_threshold=float(inference["practical_threshold_return"]),
        )

    supporting = config["supporting_inference"]
    pair_rows: list[dict[str, Any]] = []
    raw_pair_p: dict[str, float] = {}
    for pair_index, (candidate_a, candidate_b) in enumerate(SCALAR_MATCHED_PAIRS):
        condition_a = condition_for_candidate(candidate_a)
        condition_b = condition_for_candidate(candidate_b)
        difference = _paired_values(by_condition, condition_a, expected_seeds, "return") - _paired_values(
            by_condition, condition_b, expected_seeds, "return"
        )
        low, high = paired_bootstrap_interval(
            difference,
            reps=bootstrap_reps,
            seed=int(supporting["bootstrap_seed"]) + pair_index,
        )
        key = f"{candidate_a}__vs__{candidate_b}"
        raw_pair_p[key] = batched_sign_flip_pvalue(
            difference,
            draws=int(supporting["sign_flip_draws"]),
            seed=int(supporting["sign_flip_seed"]) + pair_index,
        )
        pair_rows.append(
            {
                "pair_id": key,
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
                "seed_count": len(expected_seeds),
                "return_a_minus_b_mean": float(np.mean(difference)),
                "return_a_minus_b_ci_low": low,
                "return_a_minus_b_ci_high": high,
                "two_sided_sign_flip_p": raw_pair_p[key],
                "holm_adjusted_p": None,
                "prior_e20_outcome_known": bool(
                    (candidate_a, candidate_b)
                    == ("hailo.episode_head", "hailo.phase_early")
                ),
                "practical_threshold_return": float(inference["practical_threshold_return"]),
                "interpretation": None,
            }
        )
    adjusted_pairs = holm_adjust(raw_pair_p)
    for row in pair_rows:
        key = str(row["pair_id"])
        row["holm_adjusted_p"] = adjusted_pairs[key]
        row["interpretation"] = pair_interpretation(
            ci_low=float(row["return_a_minus_b_ci_low"]),
            ci_high=float(row["return_a_minus_b_ci_high"]),
            holm_p=adjusted_pairs[key],
            practical_threshold=float(inference["practical_threshold_return"]),
        )

    reference_rows: list[dict[str, Any]] = []
    raw_reference_p: dict[str, float] = {}
    for pair_index, (condition_a, condition_b) in enumerate(REFERENCE_RECONCILIATION_PAIRS):
        difference = _paired_values(by_condition, condition_a, expected_seeds, "return") - _paired_values(
            by_condition, condition_b, expected_seeds, "return"
        )
        low, high = paired_bootstrap_interval(
            difference,
            reps=bootstrap_reps,
            seed=int(supporting["reference_bootstrap_seed"]) + pair_index,
        )
        key = f"{condition_a}__vs__{condition_b}"
        raw_reference_p[key] = batched_sign_flip_pvalue(
            difference,
            draws=int(supporting["sign_flip_draws"]),
            seed=int(supporting["reference_sign_flip_seed"]) + pair_index,
        )
        reference_rows.append(
            {
                "pair_id": key,
                "condition_a": condition_a,
                "condition_b": condition_b,
                "seed_count": len(expected_seeds),
                "return_a_minus_b_mean": float(np.mean(difference)),
                "return_a_minus_b_ci_low": low,
                "return_a_minus_b_ci_high": high,
                "two_sided_sign_flip_p": raw_reference_p[key],
                "holm_adjusted_p": None,
                "interpretation": None,
            }
        )
    adjusted_reference = holm_adjust(raw_reference_p)
    for row in reference_rows:
        key = str(row["pair_id"])
        row["holm_adjusted_p"] = adjusted_reference[key]
        row["interpretation"] = pair_interpretation(
            ci_low=float(row["return_a_minus_b_ci_low"]),
            ci_high=float(row["return_a_minus_b_ci_high"]),
            holm_p=adjusted_reference[key],
            practical_threshold=float(inference["practical_threshold_return"]),
        )

    fp32_return = _paired_values(by_condition, "fp32", expected_seeds, "return")
    fp32_success = _paired_bool_values(
        by_condition, "fp32", expected_seeds, "terminal_success"
    )
    condition_rows: list[dict[str, Any]] = []
    condition_means: dict[str, float] = {}
    for condition_index, condition in enumerate(CONDITIONS):
        returns = _paired_values(by_condition, condition, expected_seeds, "return")
        success = _paired_bool_values(
            by_condition, condition, expected_seeds, "terminal_success"
        )
        degradation = fp32_return - returns
        low, high = paired_bootstrap_interval(
            degradation,
            reps=bootstrap_reps,
            seed=int(supporting["condition_bootstrap_seed"]) + condition_index,
        )
        success_loss = fp32_success - success
        success_low, success_high = paired_bootstrap_interval(
            success_loss,
            reps=bootstrap_reps,
            seed=int(supporting["condition_bootstrap_seed"]) + 100 + condition_index,
        )
        condition_means[condition] = float(np.mean(returns))
        condition_rows.append(
            {
                "condition": condition,
                "seed_count": len(expected_seeds),
                "mean_return": float(np.mean(returns)),
                "fp32_minus_condition_return": float(np.mean(degradation)),
                "return_degradation_ci_low": low,
                "return_degradation_ci_high": high,
                "terminal_success_rate": float(np.mean(success)),
                "fp32_minus_condition_terminal_success": float(np.mean(success_loss)),
                "terminal_success_loss_ci_low": success_low,
                "terminal_success_loss_ci_high": success_high,
            }
        )

    metrics_path = _resolve(config["fixed_family"]["candidate_metrics_path"])
    metric_rows = {row["candidate_id"]: row for row in _read_csv(metrics_path)}
    scalar_rows: list[dict[str, Any]] = []
    for backend in BACKENDS:
        candidates = [f"{backend}.{variant}" for variant in VARIANT_IDS]
        degradation = np.asarray(
            [
                float(np.mean(fp32_return))
                - condition_means[condition_for_candidate(candidate)]
                for candidate in candidates
            ]
        )
        for metric in ("effective_l2_mean", "effective_action_rmse"):
            values = np.asarray([float(metric_rows[candidate][metric]) for candidate in candidates])
            result = spearmanr(values, degradation)
            scalar_rows.append(
                {
                    "backend": backend,
                    "artifact_count": len(candidates),
                    "scalar_metric": metric,
                    "spearman_rho_with_return_degradation": float(result.statistic),
                    "spearman_p_descriptive": float(result.pvalue),
                    "role": "descriptive_fixed_family_rank_diagnostic",
                }
            )

    result_dir = _resolve(config["paths"]["result_doc_dir"])
    if result_dir.exists():
        raise FileExistsError("refusing to overwrite E21 result directory")
    result_dir.mkdir(parents=True, exist_ok=False)
    tracked_table = result_dir / "e21_fetchreach_artifact_family_episode_table.csv"
    shutil.copyfile(table_path, tracked_table)
    family_path = result_dir / "e21_family_heterogeneity.csv"
    pairs_path = result_dir / "e21_scalar_matched_pair_results.csv"
    reference_path = result_dir / "e21_reference_reconciliation.csv"
    condition_path = result_dir / "e21_condition_results.csv"
    scalar_path = result_dir / "e21_scalar_rank_diagnostics.csv"
    _write_csv(family_path, family_rows)
    _write_csv(pairs_path, pair_rows)
    _write_csv(reference_path, reference_rows)
    _write_csv(condition_path, condition_rows)
    _write_csv(scalar_path, scalar_rows)

    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment_id": config["experiment_id"],
        "status": "locked_analysis_complete",
        "scope": config["scope"],
        "outcome_access_disclosure": config["outcome_access_disclosure"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(summary_path.relative_to(REPO_ROOT)),
        "outcome_summary_sha256": sha256_file(summary_path),
        "tracked_episode_table": {
            "path": str(tracked_table.relative_to(REPO_ROOT)),
            "sha256": sha256_file(tracked_table),
        },
        "family_results": family_rows,
        "scalar_matched_pair_results": pair_rows,
        "reference_reconciliation": reference_rows,
        "condition_results": condition_rows,
        "scalar_rank_diagnostics": scalar_rows,
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "output_hashes": {
            "family": sha256_file(family_path),
            "pairs": sha256_file(pairs_path),
            "reference": sha256_file(reference_path),
            "conditions": sha256_file(condition_path),
            "scalar": sha256_file(scalar_path),
        },
        "next_action": "report the fixed E21 family without artifact, seed, or endpoint extension",
    }
    summary_file = result_dir / "e21_result_summary.json"
    summary_file.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# E21 FetchReach Artifact-Family Result",
        "",
        "## Primary fixed-family heterogeneity",
        "",
        "| Backend | Best / worst condition | Return range [95% CI] | Holm p | Interpretation |",
        "|---|---|---:|---:|---|",
    ]
    for row in family_rows:
        lines.append(
            f"| {row['backend']} | {row['best_condition']} / {row['worst_condition']} | "
            f"{row['fixed_family_return_range']:.4f} "
            f"[{row['range_bootstrap_ci_low']:.4f}, {row['range_bootstrap_ci_high']:.4f}] | "
            f"{row['friedman_holm_p']:.4g} | {row['interpretation']} |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "This is a fresh-seed fixed-family replication. E18 reference outcomes and the E20 "
            "episode-head/phase-early pair were known before this lock; the other 14 E20 "
            "artifact outcomes and all E21 seed outcomes were unopened. The audit estimates "
            "heterogeneity in this fixed family, not artifact-population prevalence or a "
            "direction-only causal effect.",
            "",
        ]
    )
    (result_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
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
