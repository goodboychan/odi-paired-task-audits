"""Pure validation helpers for the prospective E12 Ant bridge."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from aep.iclr27.e10 import seed_values, sha256_file


def _require(
    condition: bool,
    message: str,
    checks: list[dict[str, Any]],
) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def validate_preoutcome_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the E12 lock before opening fresh capability or force outcomes."""

    checks: list[dict[str, Any]] = []
    _require(config["status"] == "locked_not_started", "status is locked_not_started", checks)
    _require(not bool(config["experiment_started"]), "experiment_started is false", checks)
    _require(
        not bool(config["outcome_access"]["backend_actions_observed"]),
        "no E12 backend action has been observed",
        checks,
    )
    _require(
        not bool(config["outcome_access"]["injected_outcomes_observed"]),
        "no E12 injected outcome has been observed",
        checks,
    )
    _require(
        config["scope"]["policy_selection_timing"]
        == "after E10 capability results; before any seed73102 backend action, CLAE, or injection",
        "post-E10 policy-selection timing is disclosed",
        checks,
    )
    _require(
        config["scope"]["claim_role"]
        == "single-policy stress-conditioned existence audit; not policy-population prevalence",
        "claim role excludes policy-population prevalence",
        checks,
    )

    environment = config["environment"]
    expected_kwargs = {
        "forward_reward_weight": 1.0,
        "ctrl_cost_weight": 0.5,
        "contact_cost_weight": 0.0005,
        "healthy_reward": 1.0,
        "terminate_when_unhealthy": True,
        "healthy_z_range": [0.2, 1.0],
        "contact_force_range": [-1.0, 1.0],
        "reset_noise_scale": 0.1,
        "exclude_current_positions_from_observation": True,
        "include_cfrc_ext_in_observation": False,
    }
    _require(environment["id"] == "Ant-v5", "environment is Ant-v5", checks)
    _require(
        environment["kwargs"] == expected_kwargs,
        "Ant-v5 reward, health, reset, and no-contact observation kwargs are locked",
        checks,
    )
    _require(
        int(environment["observation_dim"]) == 27
        and int(environment["action_dim"]) == 8,
        "Ant-v5 observation and action dimensions are 27 and 8",
        checks,
    )
    _require(
        int(environment["episode_limit_steps"]) == 1000,
        "Ant-v5 episode limit is 1000 steps",
        checks,
    )

    policy = config["policy"]
    _require(int(policy["seed"]) == 73102, "the fixed policy seed is 73102", checks)
    _require(
        policy["algorithm"] == "stable_baselines3.SAC",
        "policy algorithm is stable_baselines3.SAC",
        checks,
    )
    _require(
        policy["selection_basis"] == "observed E10 capability metrics only",
        "selection basis is capability-only",
        checks,
    )
    _require(
        len(str(policy["model_sha256"])) == 64,
        "policy model SHA-256 is fixed",
        checks,
    )

    gates = config["capability_gates"]
    _require(int(gates["episode_count"]) == 100, "fresh capability uses 100 episodes", checks)
    _require(
        float(gates["return_mean_min"]) == 3000.0,
        "return floor retains the E10 externally derived value",
        checks,
    )
    _require(
        float(gates["termination_rate_max"]) == 0.10,
        "fresh termination gate is the pre-existing 0.10 healthy-policy rule",
        checks,
    )
    _require(
        int(gates["episode_length_median_min"]) == 900,
        "median episode-length gate is 900",
        checks,
    )
    _require(
        float(gates["saturated_action_fraction_max"]) == 0.10,
        "action-saturation gate is 0.10",
        checks,
    )

    seed_blocks = {
        name: set(seed_values(block)) for name, block in config["seed_blocks"].items()
    }
    expected_counts = {
        "fresh_capability": 100,
        "candidate_engineering": 8,
        "fp32_calibration": 320,
        "backend_calibration": 40,
        "held_out": 320,
    }
    _require(
        set(seed_blocks) == set(expected_counts),
        "exactly the five E12 seed blocks are present",
        checks,
    )
    for name, count in expected_counts.items():
        _require(len(seed_blocks[name]) == count, f"{name} contains {count} seeds", checks)
        _require(
            int(policy["seed"]) not in seed_blocks[name],
            f"policy seed and {name} seeds are disjoint",
            checks,
        )
    names = sorted(seed_blocks)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            _require(
                not seed_blocks[left].intersection(seed_blocks[right]),
                f"seed blocks {left} and {right} are disjoint",
                checks,
            )

    force = config["force_calibration"]
    grid = tuple(float(value) for value in force["force_grid_newtons"])
    _require(
        len(grid) == 8
        and tuple(sorted(set(grid))) == grid
        and all(math.isfinite(value) and value > 0.0 for value in grid),
        "force grid has eight increasing positive finite values",
        checks,
    )
    directions = np.asarray(force["directions_xy"], dtype=np.float64)
    _require(directions.shape == (4, 2), "four horizontal force directions are locked", checks)
    _require(
        np.allclose(np.linalg.norm(directions, axis=1), 1.0),
        "force directions have unit norm",
        checks,
    )
    _require(
        int(force["force_onset_step"]) == 400
        and int(force["pulse_control_steps"]) == 1
        and int(force["followup_steps"]) == 100,
        "force onset, pulse duration, and follow-up horizon are locked",
        checks,
    )
    _require(
        float(force["immediate_survival_rate_min"]) == 0.90,
        "immediate survival gate is 0.90",
        checks,
    )
    _require(
        [float(value) for value in force["crossing_prevalence_band"]] == [0.20, 0.60],
        "FP32 crossing-prevalence band is [0.20, 0.60]",
        checks,
    )
    _require(
        int(force["minimum_held_out_eligible"]) == 240,
        "held-out support gate is 240 of 320",
        checks,
    )

    outcome = config["held_out_design"]
    _require(
        outcome["arms"]
        == [
            "fp32",
            "measured_real",
            "health_normal_preserving_random",
            "health_normal_preserving_low_gain",
            "gramian_aligned_positive_control",
        ],
        "the five held-out arms and their order are fixed",
        checks,
    )
    _require(
        outcome["primary_endpoint"] == "paired_100_step_rmst_to_actual_health_crossing",
        "primary endpoint is 100-step RMST to actual crossing",
        checks,
    )
    _require(
        outcome["headline_contrast"]
        == "health_normal_preserving_random_rmst_minus_measured_real_rmst",
        "headline contrast is measured versus a constrained typical direction",
        checks,
    )
    _require(
        outcome["positive_control_contrast"]
        == "health_normal_preserving_low_gain_rmst_minus_gramian_aligned_positive_control_rmst",
        "positive-control contrast is fixed",
        checks,
    )
    _require(
        outcome["health_geometry_constraint"]
        == "preserve norm and projection onto the action-space pullback H_t^T grad d_health",
        "health geometry uses the dimensionally valid action-space pullback",
        checks,
    )
    _require(
        int(outcome["minimum_eligible_pairs"]) == 240,
        "held-out minimum support is 240 pairs",
        checks,
    )
    _require(bool(outcome["no_extension_rule"]), "held-out sample extension is prohibited", checks)
    return checks


def verify_runtime_files(
    config: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> list[dict[str, str]]:
    """Verify the source hashes frozen by the E12 lock."""

    root = Path(repo_root)
    items = config.get("locked_runtime_files", [])
    if not items:
        raise ValueError("locked runtime file list must not be empty")
    observed: list[dict[str, str]] = []
    for item in items:
        raw_path = Path(item["path"])
        path = raw_path if raw_path.is_absolute() else root / raw_path
        if not path.is_file():
            raise FileNotFoundError(f"locked runtime file is missing: {path}")
        digest = sha256_file(path)
        if digest != item["sha256"]:
            raise ValueError(f"locked runtime file hash differs: {path}")
        observed.append({"path": str(raw_path), "sha256": digest})
    return observed
