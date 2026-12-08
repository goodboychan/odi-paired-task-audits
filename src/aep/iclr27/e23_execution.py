"""Locked condition and support contracts for E23 outcome execution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aep.iclr27.e23 import CALIBRATION_VARIANTS


BACKENDS = ("edgetpu", "hailo")


def policy_conditions() -> tuple[str, ...]:
    return ("fp32",) + tuple(
        f"{backend}_{variant}"
        for backend in BACKENDS
        for variant in CALIBRATION_VARIANTS
    )


def validate_outcome_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the final E23 execution family before backend outcome access."""

    policies = tuple(int(value) for value in config["qualified_policy_seeds"])
    policy_records = tuple(int(row["policy_seed"]) for row in config["policies"])
    expected_artifacts = {
        (policy_seed, backend, variant)
        for policy_seed in policies
        for backend in BACKENDS
        for variant in CALIBRATION_VARIANTS
    }
    observed_artifacts = {
        (int(row["policy_seed"]), str(row["backend"]), str(row["variant_id"]))
        for row in config["artifacts"]
    }
    evaluation = config["evaluation"]
    checks = [
        {
            "name": "outcome_lock_status",
            "pass": config["status"] == "outcome_locked_before_backend_task_outcomes",
        },
        {
            "name": "backend_outcome_authorized",
            "pass": config["backend_outcomes_authorized"] is True,
        },
        {
            "name": "fixed_policy_family",
            "pass": policies == policy_records
            and len(policies) >= 6
            and len(set(policies)) == len(policies),
        },
        {
            "name": "complete_artifact_family",
            "pass": observed_artifacts == expected_artifacts
            and len(config["artifacts"]) == len(expected_artifacts),
        },
        {
            "name": "fixed_conditions",
            "pass": tuple(config["conditions_per_policy"]) == policy_conditions(),
        },
        {
            "name": "fixed_seed_block",
            "pass": int(evaluation["seed_start"]) == 123101
            and int(evaluation["seed_count"]) == 256
            and int(evaluation["episode_cap"]) == 50,
        },
        {
            "name": "exact_repeatability",
            "pass": int(evaluation["repeatability_probe_count"]) >= 16
            and float(evaluation["repeatability_max_abs_action_difference"]) == 0.0,
        },
        {
            "name": "fixed_primary",
            "pass": config["primary"]["backend"] == "hailo"
            and config["primary"]["condition_a"] == "hailo_phase_early"
            and config["primary"]["condition_b"] == "hailo_phase_middle",
        },
        {
            "name": "no_extension",
            "pass": config["no_extension"] is True,
        },
    ]
    failed = [check["name"] for check in checks if not check["pass"]]
    if failed:
        raise ValueError(f"E23 outcome lock differs: {failed}")
    return checks
