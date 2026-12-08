from __future__ import annotations

import copy
import csv
import runpy
from pathlib import Path

import pytest

from aep.iclr27.e23 import CALIBRATION_VARIANTS
from aep.iclr27.e23_execution import BACKENDS, policy_conditions, validate_outcome_lock


REPO_ROOT = Path(__file__).resolve().parents[1]


def _validate_shard():
    """Load the shard validator on demand.

    The outcome runner builds Fetch environments at import time, so loading it
    needs the robotics extra. The outcome-lock tests below need only
    ``validate_outcome_lock`` and stay runnable in the CPU analysis environment
    CI installs, which is where the pre-registration guards matter most.
    """

    pytest.importorskip("gymnasium", reason="requires the robotics extra")
    runner = runpy.run_path(str(REPO_ROOT / "scripts/run_iclr27_e23_outcome.py"))
    return runner["_validate_shard"]


def _config() -> dict:
    seeds = list(range(9510, 9516))
    return {
        "status": "outcome_locked_before_backend_task_outcomes",
        "backend_outcomes_authorized": True,
        "qualified_policy_seeds": seeds,
        "policies": [{"policy_seed": seed} for seed in seeds],
        "artifacts": [
            {"policy_seed": seed, "backend": backend, "variant_id": variant}
            for seed in seeds
            for backend in BACKENDS
            for variant in CALIBRATION_VARIANTS
        ],
        "conditions_per_policy": list(policy_conditions()),
        "evaluation": {
            "seed_start": 123101,
            "seed_count": 256,
            "episode_cap": 50,
            "repeatability_probe_count": 32,
            "repeatability_max_abs_action_difference": 0.0,
        },
        "primary": {
            "backend": "hailo",
            "condition_a": "hailo_phase_early",
            "condition_b": "hailo_phase_middle",
        },
        "no_extension": True,
    }


def test_e23_outcome_lock_accepts_complete_six_policy_family() -> None:
    checks = validate_outcome_lock(_config())
    assert checks
    assert all(check["pass"] for check in checks)


def test_e23_condition_order_is_fixed() -> None:
    assert policy_conditions() == (
        "fp32",
        "edgetpu_phase_early",
        "edgetpu_phase_middle",
        "edgetpu_fixed_random",
        "hailo_phase_early",
        "hailo_phase_middle",
        "hailo_fixed_random",
    )


def test_e23_outcome_lock_rejects_missing_artifact() -> None:
    config = _config()
    config["artifacts"].pop()
    with pytest.raises(ValueError, match="complete_artifact_family"):
        validate_outcome_lock(config)


def test_e23_outcome_lock_rejects_episode_extension() -> None:
    config = copy.deepcopy(_config())
    config["evaluation"]["seed_count"] = 512
    with pytest.raises(ValueError, match="fixed_seed_block"):
        validate_outcome_lock(config)


def test_e23_outcome_lock_rejects_nonexact_repeatability() -> None:
    config = copy.deepcopy(_config())
    config["evaluation"]["repeatability_max_abs_action_difference"] = 1e-6
    with pytest.raises(ValueError, match="exact_repeatability"):
        validate_outcome_lock(config)


def test_e23_shard_validator_binds_policy_condition_and_seed_order(tmp_path: Path) -> None:
    validate_shard = _validate_shard()
    path = tmp_path / "shard.csv"
    fields = (
        "policy_seed",
        "condition",
        "episode_seed",
        "nonfinite",
        "length",
        "dense_reward_distance_residual",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for seed in (123101, 123102):
            writer.writerow(
                {
                    "policy_seed": 9510,
                    "condition": "hailo_phase_early",
                    "episode_seed": seed,
                    "nonfinite": False,
                    "length": 50,
                    "dense_reward_distance_residual": 0.0,
                }
            )
    rows = validate_shard(
        path,
        policy_seed=9510,
        condition="hailo_phase_early",
        seeds=[123101, 123102],
        episode_cap=50,
    )
    assert len(rows) == 2

    with pytest.raises(RuntimeError, match="seed support differs"):
        validate_shard(
            path,
            policy_seed=9510,
            condition="hailo_phase_early",
            seeds=[123102, 123101],
            episode_cap=50,
        )
