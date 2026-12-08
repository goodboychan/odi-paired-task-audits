"""Validation helpers for the locked E20 scalar-matched outcome audit."""

from __future__ import annotations

from typing import Any, Mapping


CANDIDATE_IDS = ("hailo_episode_head", "hailo_phase_early")
CONDITIONS = ("fp32", *CANDIDATE_IDS)


def _require(condition: bool, message: str, checks: list[dict[str, Any]]) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def validate_outcome_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate all E20 choices fixed before fresh task-outcome access."""

    checks: list[dict[str, Any]] = []
    _require(
        config["status"] == "locked_before_fresh_selected_pair_task_outcomes",
        "status is locked before fresh selected-pair task outcomes",
        checks,
    )
    _require(
        config["experiment_id"] == "iclr27_e20_fetchreach_scalar_matched_outcome_v1",
        "experiment identifier is fixed",
        checks,
    )
    scope = config["scope"]
    _require(
        scope["primary_estimand"]
        == "paired 50-step dense-return difference between the outcome-blind selected Hailo episode-head and phase-early artifacts",
        "primary estimand is the selected artifact-pair return difference",
        checks,
    )
    _require(
        bool(scope["no_extension_after_outcome_access"]),
        "no-extension rule is enabled",
        checks,
    )
    _require(
        not bool(config["outcome_access_disclosure"]["fresh_selected_pair_outcomes_accessed"]),
        "no selected-pair task outcome was accessed before lock",
        checks,
    )

    precheck = config["outcome_blind_precheck"]
    _require(
        precheck["decision"] == "pass_pair_selected"
        and int(precheck["eligible_pair_count"]) == 5,
        "outcome-blind precheck passed with five eligible pairs",
        checks,
    )
    _require(
        precheck["selected_candidate_a"] == "hailo.episode_head"
        and precheck["selected_candidate_b"] == "hailo.phase_early",
        "selected pair is fixed to the locked same-runtime choice",
        checks,
    )
    _require(
        float(precheck["mean_l2_symmetric_ratio"]) <= 1.10
        and float(precheck["action_rmse_symmetric_ratio"]) <= 1.10,
        "selected pair passes both scalar-match gates",
        checks,
    )
    _require(
        float(precheck["median_cosine"]) < 0.70
        and float(precheck["fraction_cosine_lt_0p3"]) >= 0.25,
        "selected pair passes both direction-separation gates",
        checks,
    )
    _require(
        int(precheck["common_state_count"]) == 800
        and float(precheck["repeatability_max_abs"]) <= 1.0e-9,
        "selected pair has full support and deterministic repeats",
        checks,
    )
    _require(
        len(str(precheck["summary_sha256"])) == 64,
        "precheck summary hash is fixed",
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
        environment["id"] == "FetchReachDense-v4" and int(environment["episode_cap"]) == 50,
        "FetchReach task and 50-step cap are fixed",
        checks,
    )
    _require(
        int(environment["action_dim"]) == 4
        and float(environment["success_distance_m"]) == 0.05,
        "action dimension and success distance are fixed",
        checks,
    )

    artifacts = config["artifacts"]
    _require(tuple(artifacts) == CANDIDATE_IDS, "both selected artifacts are fixed", checks)
    for candidate_id in CANDIDATE_IDS:
        artifact = artifacts[candidate_id]
        _require(
            artifact["runtime"] == "hailo_hef"
            and len(str(artifact["model_sha256"])) == 64
            and len(str(artifact["remote_runner_sha256"])) == 64,
            f"{candidate_id} runtime, model, and runner hashes are fixed",
            checks,
        )

    evaluation = config["evaluation"]
    start = int(evaluation["seed_start"])
    count = int(evaluation["seed_count"])
    seeds = set(range(start, start + count))
    _require(start == 102101 and count == 512, "fresh E20 outcome block is fixed", checks)
    prior_blocks = set(range(100101, 100229)) | set(range(101101, 101613))
    _require(not seeds.intersection(prior_blocks), "E20 seeds are disjoint from E18 blocks", checks)
    _require(
        int(evaluation["episode_cap"]) == 50
        and bool(evaluation["paired_reset_seed"])
        and bool(evaluation["no_seed_replacement"]),
        "paired 50-step evaluation without seed replacement is fixed",
        checks,
    )
    _require(
        int(evaluation["repeatability_probe_count"]) == 64
        and float(evaluation["repeatability_max_abs_action_difference"]) == 1.0e-9,
        "64-state online repeatability gate is fixed",
        checks,
    )

    inference = config["primary_inference"]
    _require(
        tuple(inference["candidate_pair"]) == CANDIDATE_IDS,
        "single primary pair and order are fixed",
        checks,
    )
    _require(
        inference["endpoint"]
        == "undiscounted FetchReachDense-v4 dense reward accumulated over the fixed 50-step episode",
        "primary endpoint is fixed to dense task return",
        checks,
    )
    _require(
        inference["contrast"] == "return_hailo_episode_head_minus_return_hailo_phase_early",
        "primary contrast sign is fixed",
        checks,
    )
    _require(
        int(inference["bootstrap_replicates"]) == 5000
        and int(inference["sign_flip_draws"]) == 200000,
        "primary resampling counts are fixed",
        checks,
    )
    _require(
        float(inference["alpha"]) == 0.05
        and float(inference["practical_threshold_return"]) == 0.5,
        "single-family alpha and practical threshold are fixed",
        checks,
    )
    _require(
        config["secondary_endpoints"]["multiplicity"]
        == "supporting FP32 and secondary task endpoints cannot rescue or redefine the single artifact-pair return contrast",
        "supporting endpoints cannot rescue the primary contrast",
        checks,
    )
    return checks


def primary_interpretation(
    *,
    ci_low: float,
    ci_high: float,
    p_value: float,
    alpha: float,
    practical_threshold: float,
) -> str:
    """Classify the locked two-sided artifact-pair return contrast."""

    low = float(ci_low)
    high = float(ci_high)
    threshold = float(practical_threshold)
    detected = float(p_value) <= float(alpha)
    if low > threshold and detected:
        return "episode_head_practically_better"
    if high < -threshold and detected:
        return "phase_early_practically_better"
    if low > 0.0 and detected:
        return "episode_head_difference_detected_below_or_crossing_practical_threshold"
    if high < 0.0 and detected:
        return "phase_early_difference_detected_below_or_crossing_practical_threshold"
    if low > -threshold and high < threshold:
        return "pair_difference_bounded_within_practical_threshold"
    return "pair_difference_inconclusive"
