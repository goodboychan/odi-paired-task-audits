#!/usr/bin/env python3
"""Analyze the locked E20 scalar-matched FetchReach artifact-pair audit."""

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
    paired_bootstrap_interval,
    paired_sign_flip_pvalue,
)
from aep.iclr27.e18 import (  # noqa: E402
    seed_block,
    sha256_file,
    validate_hashed_files,
)
from aep.iclr27.e20_outcome import (  # noqa: E402
    CANDIDATE_IDS,
    CONDITIONS,
    primary_interpretation,
    validate_outcome_lock,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e20_fetchreach_scalar_matched_outcome_v1.json"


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
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="fixed input")
    validate_hashed_files(config["locked_runtime_files"], repo_root=REPO_ROOT, label="runtime")

    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    summary_path = outcome_dir / "e20_fetchreach_scalar_matched_outcome_summary.json"
    outcome_summary = _read_json(summary_path)
    table_path = outcome_dir / "e20_fetchreach_scalar_matched_episode_table.csv"
    if outcome_summary["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("E20 outcome used a different lock configuration")
    if outcome_summary["episode_table_sha256"] != sha256_file(table_path):
        raise RuntimeError("E20 outcome table hash differs")
    if outcome_summary["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E20 outcome stage is not complete")

    rows = _read_csv(table_path)
    by_condition: dict[str, dict[int, dict[str, str]]] = {
        condition: {} for condition in CONDITIONS
    }
    for row in rows:
        condition = row["condition"]
        if condition not in by_condition:
            raise RuntimeError(f"unexpected E20 condition: {condition}")
        seed = int(row["episode_seed"])
        if seed in by_condition[condition]:
            raise RuntimeError(f"duplicate E20 condition/seed: {condition}/{seed}")
        by_condition[condition][seed] = row
    expected_seeds = seed_block(config["evaluation"])
    if any(sorted(by_condition[condition]) != expected_seeds for condition in CONDITIONS):
        raise RuntimeError("E20 paired seed support differs from the lock")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E20 contains a non-finite episode")
    episode_cap = int(config["evaluation"]["episode_cap"])
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError("E20 contains a short episode")
    maximum_reward_residual = max(abs(float(row["dense_reward_distance_residual"])) for row in rows)
    if maximum_reward_residual > 1.0e-8:
        raise RuntimeError("E20 dense reward identity failed")
    maximum_initial_mismatch = max(
        abs(
            float(by_condition[condition][seed]["initial_goal_distance_m"])
            - float(by_condition["fp32"][seed]["initial_goal_distance_m"])
        )
        for condition in CANDIDATE_IDS
        for seed in expected_seeds
    )
    if maximum_initial_mismatch > 1.0e-12:
        raise RuntimeError("E20 paired initial goal distances differ")

    inference = config["primary_inference"]
    reps = int(inference["bootstrap_replicates"])
    candidate_a, candidate_b = CANDIDATE_IDS
    returns_a = np.asarray(
        [float(by_condition[candidate_a][seed]["return"]) for seed in expected_seeds]
    )
    returns_b = np.asarray(
        [float(by_condition[candidate_b][seed]["return"]) for seed in expected_seeds]
    )
    return_difference = returns_a - returns_b
    primary_low, primary_high = _interval(
        return_difference,
        reps=reps,
        seed=int(inference["bootstrap_seed"]),
    )
    primary_p = paired_sign_flip_pvalue(
        return_difference,
        draws=int(inference["sign_flip_draws"]),
        seed=int(inference["sign_flip_seed"]),
    )
    primary_row = {
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "pair_count": len(expected_seeds),
        "candidate_a_mean_return": float(np.mean(returns_a)),
        "candidate_b_mean_return": float(np.mean(returns_b)),
        "return_a_minus_b_mean": float(np.mean(return_difference)),
        "return_a_minus_b_ci_low": primary_low,
        "return_a_minus_b_ci_high": primary_high,
        "positive_pair_count": int(np.sum(return_difference > 0.0)),
        "zero_pair_count": int(np.sum(return_difference == 0.0)),
        "two_sided_sign_flip_p": primary_p,
        "practical_threshold_return": float(inference["practical_threshold_return"]),
        "interpretation": primary_interpretation(
            ci_low=primary_low,
            ci_high=primary_high,
            p_value=primary_p,
            alpha=float(inference["alpha"]),
            practical_threshold=float(inference["practical_threshold_return"]),
        ),
    }

    pair_secondary: dict[str, Any] = {
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "candidate_a_terminal_success_rate": float(
            np.mean(
                [
                    _as_bool(by_condition[candidate_a][seed]["terminal_success"])
                    for seed in expected_seeds
                ]
            )
        ),
        "candidate_b_terminal_success_rate": float(
            np.mean(
                [
                    _as_bool(by_condition[candidate_b][seed]["terminal_success"])
                    for seed in expected_seeds
                ]
            )
        ),
        "candidate_a_ever_success_rate": float(
            np.mean(
                [
                    _as_bool(by_condition[candidate_a][seed]["ever_success"])
                    for seed in expected_seeds
                ]
            )
        ),
        "candidate_b_ever_success_rate": float(
            np.mean(
                [
                    _as_bool(by_condition[candidate_b][seed]["ever_success"])
                    for seed in expected_seeds
                ]
            )
        ),
    }
    secondary_seed = int(inference["secondary_bootstrap_seed"])
    for metric_index, metric in enumerate(
        (
            "final_goal_distance_m",
            "minimum_goal_distance_m",
            "mean_poststep_goal_distance_m",
            "action_saturation_fraction",
        )
    ):
        b_minus_a = np.asarray(
            [
                float(by_condition[candidate_b][seed][metric])
                - float(by_condition[candidate_a][seed][metric])
                for seed in expected_seeds
            ]
        )
        low, high = _interval(b_minus_a, reps=reps, seed=secondary_seed + metric_index)
        pair_secondary[f"{metric}_b_minus_a_mean"] = float(np.mean(b_minus_a))
        pair_secondary[f"{metric}_b_minus_a_ci_low"] = low
        pair_secondary[f"{metric}_b_minus_a_ci_high"] = high
    for metric_index, metric in enumerate(("terminal_success", "ever_success"), start=20):
        a_minus_b = np.asarray(
            [
                float(_as_bool(by_condition[candidate_a][seed][metric]))
                - float(_as_bool(by_condition[candidate_b][seed][metric]))
                for seed in expected_seeds
            ]
        )
        low, high = _interval(a_minus_b, reps=reps, seed=secondary_seed + metric_index)
        pair_secondary[f"{metric}_a_minus_b_mean"] = float(np.mean(a_minus_b))
        pair_secondary[f"{metric}_a_minus_b_ci_low"] = low
        pair_secondary[f"{metric}_a_minus_b_ci_high"] = high

    supporting_fp32_rows: list[dict[str, Any]] = []
    fp32 = np.asarray([float(by_condition["fp32"][seed]["return"]) for seed in expected_seeds])
    for candidate_index, candidate_id in enumerate(CANDIDATE_IDS):
        candidate = np.asarray(
            [float(by_condition[candidate_id][seed]["return"]) for seed in expected_seeds]
        )
        degradation = fp32 - candidate
        low, high = _interval(
            degradation,
            reps=reps,
            seed=secondary_seed + 100 + candidate_index,
        )
        success_loss = np.asarray(
            [
                float(_as_bool(by_condition["fp32"][seed]["terminal_success"]))
                - float(_as_bool(by_condition[candidate_id][seed]["terminal_success"]))
                for seed in expected_seeds
            ]
        )
        success_low, success_high = _interval(
            success_loss,
            reps=reps,
            seed=secondary_seed + 200 + candidate_index,
        )
        supporting_fp32_rows.append(
            {
                "candidate_id": candidate_id,
                "fp32_mean_return": float(np.mean(fp32)),
                "candidate_mean_return": float(np.mean(candidate)),
                "fp32_minus_candidate_return_mean": float(np.mean(degradation)),
                "fp32_minus_candidate_return_ci_low": low,
                "fp32_minus_candidate_return_ci_high": high,
                "fp32_terminal_success_rate": float(
                    np.mean(
                        [
                            _as_bool(by_condition["fp32"][seed]["terminal_success"])
                            for seed in expected_seeds
                        ]
                    )
                ),
                "candidate_terminal_success_rate": float(
                    np.mean(
                        [
                            _as_bool(by_condition[candidate_id][seed]["terminal_success"])
                            for seed in expected_seeds
                        ]
                    )
                ),
                "terminal_success_loss_mean": float(np.mean(success_loss)),
                "terminal_success_loss_ci_low": success_low,
                "terminal_success_loss_ci_high": success_high,
                "role": "supporting_not_primary",
            }
        )

    result_dir = _resolve(config["paths"]["result_doc_dir"])
    if result_dir.exists():
        raise FileExistsError("refusing to overwrite E20 result directory")
    result_dir.mkdir(parents=True, exist_ok=False)
    tracked_table = result_dir / "e20_fetchreach_scalar_matched_episode_table.csv"
    shutil.copyfile(table_path, tracked_table)
    primary_path = result_dir / "e20_primary_pair_return_result.csv"
    secondary_path = result_dir / "e20_secondary_pair_task_results.csv"
    supporting_path = result_dir / "e20_supporting_fp32_results.csv"
    _write_csv(primary_path, [primary_row])
    _write_csv(secondary_path, [pair_secondary])
    _write_csv(supporting_path, supporting_fp32_rows)

    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment_id": config["experiment_id"],
        "status": primary_row["interpretation"],
        "scope": "one fixed FetchReach policy and one outcome-blind selected scalar-matched Hailo artifact pair",
        "prohibited_claims": config["scope"]["prohibited_interpretations"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "outcome_summary_path": str(summary_path.relative_to(REPO_ROOT)),
        "outcome_summary_sha256": sha256_file(summary_path),
        "tracked_episode_table": {
            "path": str(tracked_table.relative_to(REPO_ROOT)),
            "sha256": sha256_file(tracked_table),
        },
        "primary_result": primary_row,
        "secondary_pair_result": pair_secondary,
        "supporting_fp32_results": supporting_fp32_rows,
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "primary_table_sha256": sha256_file(primary_path),
        "secondary_table_sha256": sha256_file(secondary_path),
        "supporting_table_sha256": sha256_file(supporting_path),
    }
    result_summary_path = result_dir / "e20_result_summary.json"
    result_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (result_dir / "README.md").write_text(
        "# E20 Scalar-Matched FetchReach Artifact-Pair Audit\n\n"
        f"Locked result status: `{primary_row['interpretation']}`.\n\n"
        "The sole primary endpoint is the paired 50-step dense-return difference "
        "between the outcome-blind selected Hailo artifacts. FP32, success, and "
        "goal-distance rows are supporting context and cannot rescue the primary "
        "contrast. Scalar matching reduces two measured summaries; it does not "
        "isolate error direction as the only artifact difference.\n",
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
