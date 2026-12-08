"""Validation and naming helpers for the E21 FetchReach artifact-family audit."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


BACKENDS = ("edgetpu", "hailo")
VARIANT_IDS = (
    "episode_head",
    "episode_tail",
    "even_episodes",
    "odd_episodes",
    "phase_early",
    "phase_middle",
    "phase_late",
    "fixed_random",
)
E20_CANDIDATE_IDS = tuple(
    f"{backend}.{variant}" for backend in BACKENDS for variant in VARIANT_IDS
)
REFERENCE_CONDITIONS = ("reference_edgetpu", "reference_hailo")


def condition_for_candidate(candidate_id: str) -> str:
    """Return the outcome-table condition for one fixed E20 candidate."""

    if candidate_id not in E20_CANDIDATE_IDS:
        raise ValueError(f"unknown E20 candidate: {candidate_id}")
    return "e20_" + candidate_id.replace(".", "_")


E20_CONDITIONS = tuple(condition_for_candidate(candidate) for candidate in E20_CANDIDATE_IDS)
CONDITIONS = ("fp32", *REFERENCE_CONDITIONS, *E20_CONDITIONS)

SCALAR_MATCHED_PAIRS = (
    ("edgetpu.odd_episodes", "hailo.even_episodes"),
    ("edgetpu.odd_episodes", "hailo.odd_episodes"),
    ("hailo.episode_head", "hailo.episode_tail"),
    ("hailo.episode_head", "hailo.phase_early"),
    ("hailo.even_episodes", "hailo.odd_episodes"),
)

REFERENCE_RECONCILIATION_PAIRS = (
    ("reference_edgetpu", "e20_edgetpu_episode_head"),
    ("reference_edgetpu", "e20_edgetpu_phase_early"),
    ("reference_hailo", "e20_hailo_episode_head"),
    ("reference_hailo", "e20_hailo_phase_early"),
)


def _require(condition: bool, message: str, checks: list[dict[str, Any]]) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def validate_outcome_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate every choice fixed before the fresh E21 outcome block."""

    checks: list[dict[str, Any]] = []
    _require(
        config["experiment_id"] == "iclr27_e21_fetchreach_artifact_family_v1",
        "experiment identifier is fixed",
        checks,
    )
    _require(
        config["status"] == "locked_before_fresh_full_family_task_outcomes",
        "status is locked before fresh full-family task outcomes",
        checks,
    )
    scope = config["scope"]
    _require(
        scope["primary_estimand"]
        == "paired dense-return heterogeneity across the fixed eight-artifact calibration family within each backend",
        "primary estimand is fixed-family within-backend return heterogeneity",
        checks,
    )
    _require(
        bool(scope["no_extension_after_outcome_access"]),
        "no-extension rule is enabled",
        checks,
    )

    disclosure = config["outcome_access_disclosure"]
    _require(
        not bool(disclosure["fresh_e21_outcomes_accessed"]),
        "fresh E21 task outcomes were not accessed before lock",
        checks,
    )
    _require(
        bool(disclosure["e18_reference_outcomes_known"])
        and bool(disclosure["e20_selected_pair_outcomes_known"]),
        "previously known E18 and selected-pair E20 outcomes are disclosed",
        checks,
    )
    _require(
        int(disclosure["e20_family_conditions_with_known_task_outcomes"]) == 2,
        "exactly two E20 family conditions have known prior task outcomes",
        checks,
    )

    family = config["fixed_family"]
    _require(
        tuple(family["candidate_ids"]) == E20_CANDIDATE_IDS,
        "all 16 pre-existing E20 artifacts are included without outcome selection",
        checks,
    )
    _require(
        tuple(tuple(pair) for pair in family["scalar_matched_pairs"])
        == SCALAR_MATCHED_PAIRS,
        "all five outcome-blind scalar-matched pairs are fixed",
        checks,
    )
    _require(
        int(family["eligible_pair_count"]) == 5 and int(family["candidate_count"]) == 16,
        "candidate and eligible-pair counts are fixed",
        checks,
    )
    _require(
        tuple(config["evaluation"]["condition_order"]) == CONDITIONS,
        "FP32, references, and the complete E20 family order are fixed",
        checks,
    )

    policy = config["policy"]
    _require(
        policy["environment"] == "FetchReachDense-v4" and policy["kind"] == "sac",
        "fixed FetchReach SAC policy contract is selected",
        checks,
    )
    _require(len(str(policy["model_sha256"])) == 64, "policy hash is fixed", checks)
    environment = config["environment"]
    _require(
        environment["id"] == "FetchReachDense-v4"
        and int(environment["episode_cap"]) == 50
        and int(environment["action_dim"]) == 4,
        "FetchReach task, horizon, and action dimension are fixed",
        checks,
    )

    evaluation = config["evaluation"]
    start = int(evaluation["seed_start"])
    count = int(evaluation["seed_count"])
    seeds = set(range(start, start + count))
    _require(start == 103101 and count == 1024, "fresh 1024-seed E21 block is fixed", checks)
    prior = (
        set(range(100101, 100229))
        | set(range(101101, 101613))
        | set(range(102101, 102613))
    )
    _require(not seeds.intersection(prior), "E21 seeds are disjoint from E18 and E20", checks)
    _require(
        bool(evaluation["paired_reset_seed"])
        and bool(evaluation["no_seed_replacement"])
        and int(evaluation["episode_cap"]) == 50,
        "paired fixed-horizon evaluation without seed replacement is fixed",
        checks,
    )
    _require(
        int(evaluation["repeatability_probe_count"]) == 64
        and float(evaluation["repeatability_max_abs_action_difference"]) == 1.0e-9,
        "64-state repeatability gate is fixed",
        checks,
    )

    inference = config["primary_inference"]
    _require(
        tuple(inference["backend_family"]) == BACKENDS,
        "two within-backend fixed families are primary",
        checks,
    )
    _require(
        inference["global_test"] == "paired Friedman test across eight fixed artifacts",
        "paired Friedman global test is fixed",
        checks,
    )
    _require(
        int(inference["bootstrap_replicates"]) == 5000
        and float(inference["holm_alpha"]) == 0.05
        and float(inference["practical_threshold_return"]) == 0.5,
        "resampling, family alpha, and practical threshold are fixed",
        checks,
    )

    supporting = config["supporting_inference"]
    _require(
        tuple(tuple(pair) for pair in supporting["scalar_matched_pairs"])
        == SCALAR_MATCHED_PAIRS,
        "supporting scalar-matched pair family is fixed",
        checks,
    )
    _require(
        tuple(tuple(pair) for pair in supporting["reference_reconciliation_pairs"])
        == REFERENCE_RECONCILIATION_PAIRS,
        "reference reconciliation contrasts are fixed",
        checks,
    )
    _require(
        int(supporting["sign_flip_draws"]) == 100000
        and float(supporting["holm_alpha"]) == 0.05,
        "supporting paired inference and Holm alpha are fixed",
        checks,
    )
    return checks


def family_interpretation(
    *, holm_p: float, range_ci_low: float, practical_threshold: float
) -> str:
    """Classify one backend's locked global heterogeneity result."""

    if float(holm_p) > 0.05:
        return "family_heterogeneity_not_detected"
    if float(range_ci_low) > float(practical_threshold):
        return "family_heterogeneity_detected_and_practically_large"
    return "family_heterogeneity_detected_below_or_crossing_practical_threshold"


def pair_interpretation(
    *, ci_low: float, ci_high: float, holm_p: float, practical_threshold: float
) -> str:
    """Classify one two-sided, Holm-controlled paired return contrast."""

    low = float(ci_low)
    high = float(ci_high)
    threshold = float(practical_threshold)
    if float(holm_p) <= 0.05 and low > threshold:
        return "candidate_a_practically_better"
    if float(holm_p) <= 0.05 and high < -threshold:
        return "candidate_b_practically_better"
    if float(holm_p) <= 0.05 and (low > 0.0 or high < 0.0):
        return "pair_difference_detected_below_or_crossing_practical_threshold"
    if low > -threshold and high < threshold:
        return "pair_difference_bounded_within_practical_threshold"
    return "pair_difference_inconclusive"


def batched_sign_flip_pvalue(
    differences: np.ndarray,
    *,
    draws: int,
    seed: int,
    batch_size: int = 2048,
) -> float:
    """Return a deterministic two-sided paired sign-flip Monte Carlo p-value."""

    values = np.asarray(differences, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("paired differences must be finite and non-empty")
    observed = abs(float(np.mean(values)))
    nonzero = values[np.abs(values) > 0.0]
    if nonzero.size == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    while completed < draws:
        current = min(batch_size, draws - completed)
        signs = rng.integers(0, 2, size=(current, nonzero.size), dtype=np.int8)
        signed = (2.0 * signs.astype(np.float64) - 1.0) @ nonzero
        statistics = np.abs(signed / values.size)
        exceed += int(np.sum(statistics >= observed - 1.0e-15))
        completed += current
    return float((exceed + 1) / (draws + 1))


def family_range_bootstrap(
    values: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    """Bootstrap the fixed-family best-minus-worst mean-return range."""

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("family values must be a finite [seed, artifact] matrix")
    rng = np.random.default_rng(seed)
    estimates = np.empty(reps, dtype=np.float64)
    for replicate in range(reps):
        sample = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
        means = np.mean(matrix[sample], axis=0)
        estimates[replicate] = float(np.max(means) - np.min(means))
    return tuple(float(item) for item in np.quantile(estimates, [0.025, 0.975]))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def condition_summary(rows: list[Mapping[str, Any]]) -> dict[str, float | int]:
    """Summarize fresh or CSV-resumed E21 rows with explicit boolean parsing."""

    if not rows:
        raise ValueError("condition rows are empty")
    return {
        "episode_count": len(rows),
        "return_mean": float(np.mean([float(row["return"]) for row in rows])),
        "initial_goal_distance_mean_m": float(
            np.mean([float(row["initial_goal_distance_m"]) for row in rows])
        ),
        "final_goal_distance_mean_m": float(
            np.mean([float(row["final_goal_distance_m"]) for row in rows])
        ),
        "minimum_goal_distance_mean_m": float(
            np.mean([float(row["minimum_goal_distance_m"]) for row in rows])
        ),
        "terminal_success_rate": float(
            np.mean([_as_bool(row["terminal_success"]) for row in rows])
        ),
        "ever_success_rate": float(np.mean([_as_bool(row["ever_success"]) for row in rows])),
        "nonfinite_episode_count": int(
            np.sum([_as_bool(row["nonfinite"]) for row in rows])
        ),
    }
