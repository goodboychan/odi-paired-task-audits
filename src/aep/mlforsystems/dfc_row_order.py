"""Pure analysis helpers for the DFC row-order task audit."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"cannot parse boolean value: {value!r}")


def bootstrap_mean_interval(
    values: np.ndarray, *, reps: int, seed: int
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or reps <= 0:
        raise ValueError("bootstrap input must be a non-empty vector and reps must be positive")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(reps, array.size))
    means = np.mean(array[draws], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _condition_arrays(
    rows: Sequence[Mapping[str, Any]], conditions: Sequence[str]
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    by_condition: dict[str, dict[int, Mapping[str, Any]]] = {
        condition: {} for condition in conditions
    }
    for row in rows:
        condition = str(row["condition"])
        if condition not in by_condition:
            raise ValueError(f"unexpected outcome condition: {condition}")
        seed = int(row["episode_seed"])
        if seed in by_condition[condition]:
            raise ValueError(f"duplicate condition seed: {condition}/{seed}")
        by_condition[condition][seed] = row
    supports = [set(items) for items in by_condition.values()]
    if not supports or not supports[0] or any(item != supports[0] for item in supports[1:]):
        raise ValueError("row-order conditions do not share one paired seed support")
    seeds = np.asarray(sorted(supports[0]), dtype=np.int64)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for condition in conditions:
        ordered = [by_condition[condition][int(seed)] for seed in seeds]
        arrays[condition] = {
            "return": np.asarray([float(row["return"]) for row in ordered], dtype=np.float64),
            "terminal_success": np.asarray(
                [_as_bool(row["terminal_success"]) for row in ordered], dtype=bool
            ),
        }
    return seeds, arrays


def _identity_summary(
    left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    return_delta = np.asarray(left["return"] - right["return"], dtype=np.float64)
    success_left = np.asarray(left["terminal_success"], dtype=bool)
    success_right = np.asarray(right["terminal_success"], dtype=bool)
    return {
        "mean_paired_return_difference": float(np.mean(return_delta)),
        "maximum_absolute_paired_return_difference": float(np.max(np.abs(return_delta))),
        "nonzero_return_pair_count": int(np.count_nonzero(return_delta)),
        "terminal_success_discordant_pair_count": int(
            np.count_nonzero(success_left != success_right)
        ),
        "exact_episode_outcome_match": bool(
            np.all(return_delta == 0.0) and np.array_equal(success_left, success_right)
        ),
    }


def analyze_outcomes(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    evaluation = config["evaluation"]
    conditions = tuple(str(value) for value in evaluation["condition_order"])
    seeds, arrays = _condition_arrays(rows, conditions)
    if seeds.size != int(evaluation["seed_count"]):
        raise ValueError("row-order seed count differs from the lock")

    inference = config["primary_inference"]
    reps = int(inference["bootstrap_replicates"])
    base_seed = int(inference["bootstrap_seed"])
    return_delta = arrays["full_original"]["return"] - arrays["full_reverse"]["return"]
    return_interval = bootstrap_mean_interval(return_delta, reps=reps, seed=base_seed)
    return_point = float(np.mean(return_delta))
    threshold = float(inference["practical_threshold_absolute_return"])
    excludes_zero = bool(return_interval[0] > 0.0 or return_interval[1] < 0.0)
    primary_pass = bool(excludes_zero and abs(return_point) > threshold)

    success_delta = (
        arrays["full_original"]["terminal_success"].astype(np.float64)
        - arrays["full_reverse"]["terminal_success"].astype(np.float64)
    )
    success_interval = bootstrap_mean_interval(success_delta, reps=reps, seed=base_seed + 1)

    fp32_return = arrays["fp32"]["return"]
    fp32_success = arrays["fp32"]["terminal_success"].astype(np.float64)
    condition_rows: list[dict[str, Any]] = []
    for condition in conditions:
        returns = arrays[condition]["return"]
        success = arrays[condition]["terminal_success"].astype(np.float64)
        condition_rows.append(
            {
                "condition": condition,
                "seed_count": int(seeds.size),
                "mean_return": float(np.mean(returns)),
                "fp32_minus_condition_mean_return": float(np.mean(fp32_return - returns)),
                "terminal_success_rate": float(np.mean(success)),
                "fp32_minus_condition_terminal_success": float(
                    np.mean(fp32_success - success)
                ),
            }
        )

    decision = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "locked_rule_applied_without_modification": True,
        "seed_start": int(evaluation["seed_start"]),
        "seed_count": int(seeds.size),
        "primary_estimand": inference["estimand"],
        "full_original_minus_full_reverse_return": {
            "mean": return_point,
            "bootstrap_95_ci": list(return_interval),
            "absolute_practical_threshold": threshold,
            "ci_excludes_zero": excludes_zero,
        },
        "full_original_minus_full_reverse_terminal_success": {
            "mean": float(np.mean(success_delta)),
            "bootstrap_95_ci": list(success_interval),
        },
        "primary_pass": primary_pass,
        "interpretation": (
            "dfc_row_order_task_effect_supported_for_fixed_multiset"
            if primary_pass
            else "no_practically_detectable_dfc_row_order_task_effect"
        ),
        "first64_identity_checks": {
            "original_full_vs_explicit_first64": _identity_summary(
                arrays["full_original"], arrays["explicit_first64"]
            ),
            "reverse_full_vs_explicit_reverse_first64": _identity_summary(
                arrays["full_reverse"], arrays["explicit_reverse_first64"]
            ),
        },
        "scope": config["scope"],
    }
    return decision, condition_rows
