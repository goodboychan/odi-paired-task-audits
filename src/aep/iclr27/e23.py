"""Contracts for the E23 cross-policy FetchReach replication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


POLICY_SEEDS = tuple(range(9510, 9518))
CALIBRATION_VARIANTS = ("phase_early", "phase_middle", "fixed_random")


def validate_pretraining_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the immutable E23 design fields before new policy training."""

    checks = [
        {
            "name": "fixed_policy_seed_family",
            "pass": tuple(config["training"]["policy_seeds"]) == POLICY_SEEDS,
        },
        {
            "name": "fixed_training_budget",
            "pass": int(config["training"]["total_timesteps"]) == 50_000,
        },
        {
            "name": "minimum_policy_replication",
            "pass": int(config["capability"]["minimum_qualified_policies"]) == 6,
        },
        {
            "name": "all_qualified_policies_included",
            "pass": bool(config["capability"]["include_all_qualified_policies"]),
        },
        {
            "name": "no_seed_replacement_or_extension",
            "pass": bool(config["capability"]["no_seed_replacement_or_extension"]),
        },
        {
            "name": "fixed_calibration_family",
            "pass": tuple(config["calibration_family"]["variant_ids"])
            == CALIBRATION_VARIANTS,
        },
        {
            "name": "policy_is_inference_unit",
            "pass": config["prospective_outcome_design"]["top_level_unit"]
            == "independently_trained_policy_seed",
        },
        {
            "name": "stage_prohibits_backend_outcomes",
            "pass": not bool(config["scope"]["backend_outcomes_authorized"]),
        },
    ]
    failed = [check["name"] for check in checks if not check["pass"]]
    if failed:
        raise ValueError(f"E23 pretraining lock differs: {failed}")
    return checks


def capability_family_decision(
    policy_rows: Sequence[Mapping[str, Any]],
    *,
    minimum_qualified: int,
) -> dict[str, Any]:
    """Apply the locked all-pass, no-ranking policy inclusion rule."""

    by_seed = {int(row["policy_seed"]): bool(row["capability_pass"]) for row in policy_rows}
    if set(by_seed) != set(POLICY_SEEDS):
        raise ValueError("capability rows do not cover the fixed E23 policy seed family")
    qualified = tuple(seed for seed in POLICY_SEEDS if by_seed[seed])
    return {
        "fixed_policy_seed_count": len(POLICY_SEEDS),
        "qualified_policy_count": len(qualified),
        "qualified_policy_seeds": list(qualified),
        "minimum_qualified_policies": int(minimum_qualified),
        "pass": len(qualified) >= int(minimum_qualified),
        "selection_rule": "include_all_capability_passes_in_fixed_seed_order_without_ranking",
    }


def validate_panel_design(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the outcome-blind E23 panel and calibration-family skeleton."""

    panel = config["panel_design_after_capability"]
    calibration = config["calibration_family"]
    outcome = config["prospective_outcome_design"]
    capability = config["capability"]
    episodes = int(panel["episodes_per_panel"])
    states_per_episode = int(panel["states_per_episode"])
    state_count = int(panel["state_count_per_panel"])

    seed_blocks = {
        "capability": range(
            int(capability["seed_start"]),
            int(capability["seed_start"]) + int(capability["seed_count"]),
        ),
        "calibration": range(
            int(panel["calibration_panel_seed_start"]),
            int(panel["calibration_panel_seed_start"]) + episodes,
        ),
        "measurement": range(
            int(panel["measurement_panel_seed_start"]),
            int(panel["measurement_panel_seed_start"]) + episodes,
        ),
        "outcome": range(
            int(outcome["seed_start"]),
            int(outcome["seed_start"]) + int(outcome["seed_count"]),
        ),
    }
    seed_sets = {name: set(values) for name, values in seed_blocks.items()}
    disjoint = all(
        seed_sets[left].isdisjoint(seed_sets[right])
        for index, left in enumerate(seed_sets)
        for right in tuple(seed_sets)[index + 1 :]
    )
    checks = [
        {
            "name": "fixed_calibration_variants",
            "pass": tuple(calibration["variant_ids"]) == CALIBRATION_VARIANTS,
        },
        {
            "name": "panel_state_count",
            "pass": episodes * states_per_episode == state_count == 800,
        },
        {
            "name": "representative_support",
            "pass": int(calibration["representative_count"]) == 256
            and int(calibration["dfc_count"]) == 64,
        },
        {"name": "disjoint_seed_blocks", "pass": disjoint},
        {
            "name": "policy_level_inference",
            "pass": outcome["top_level_unit"] == "independently_trained_policy_seed",
        },
        {
            "name": "primary_backend_and_contrast",
            "pass": outcome["primary_backend"] == "hailo"
            and outcome["primary_contrast"]
            == "mean_return_phase_early_minus_phase_middle",
        },
    ]
    failed = [check["name"] for check in checks if not check["pass"]]
    if failed:
        raise ValueError(f"E23 panel design differs: {failed}")
    return checks
