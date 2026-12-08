from __future__ import annotations

import json
from pathlib import Path

import pytest

from aep.iclr27.e17 import (
    primary_interpretation,
    seed_block,
    summarize_capability,
    validate_outcome_lock,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTCOME_CONFIG = REPO_ROOT / "configs/iclr27_e17_fetchpush_full_episode_v1.json"


def test_seed_block() -> None:
    assert seed_block({"seed_start": 11, "seed_count": 3}) == [11, 12, 13]
    with pytest.raises(ValueError):
        seed_block({"seed_start": 11, "seed_count": 0})


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in range(10):
        rows.append(
            {
                "episode_seed": seed,
                "arm": "fp32",
                "episode_return": -2.0,
                "initial_goal_distance": 0.2,
                "final_goal_distance": 0.03 if seed < 7 else 0.07,
                "minimum_goal_distance": 0.02 if seed < 8 else 0.07,
                "goal_distance_improvement": 0.12,
                "terminal_success": seed < 7,
                "ever_success": seed < 8,
                "finite_episode": True,
                "action_saturation_fraction": 0.1,
            }
        )
        rows.append(
            {
                "episode_seed": seed,
                "arm": "zero_action",
                "episode_return": -9.0,
                "initial_goal_distance": 0.2,
                "final_goal_distance": 0.2,
                "minimum_goal_distance": 0.2,
                "goal_distance_improvement": 0.0,
                "terminal_success": False,
                "ever_success": False,
                "finite_episode": True,
                "action_saturation_fraction": 0.0,
            }
        )
    return rows


def test_capability_pass_and_seed_pairing() -> None:
    gates = {
        "minimum_fp32_terminal_success_rate": 0.60,
        "minimum_fp32_ever_success_rate": 0.75,
        "minimum_terminal_success_advantage": 0.40,
        "minimum_fp32_goal_distance_improvement_m": 0.08,
        "minimum_final_goal_distance_advantage_m": 0.05,
        "maximum_fp32_nonfinite_episode_count": 0,
        "maximum_initial_goal_distance_mismatch": 1e-12,
    }
    result = summarize_capability(_rows(), gates)
    assert result["pass"]
    assert result["fp32"]["terminal_success_rate"] == pytest.approx(0.7)
    assert result["fp32"]["ever_success_rate"] == pytest.approx(0.8)
    assert result["contrasts"]["terminal_success_rate_advantage"] == pytest.approx(0.7)

    unpaired = _rows()[:-1]
    with pytest.raises(ValueError, match="seed support"):
        summarize_capability(unpaired, gates)


def _outcome_config() -> dict[str, object]:
    return json.loads(OUTCOME_CONFIG.read_text(encoding="utf-8"))


def test_e17_outcome_lock_fixes_fresh_task_return_family() -> None:
    config = _outcome_config()
    checks = validate_outcome_lock(config)
    assert checks
    assert all(check["pass"] for check in checks)
    assert seed_block(config["evaluation"]) == list(range(91101, 91613))


def test_e17_outcome_lock_rejects_capability_seed_reuse() -> None:
    config = _outcome_config()
    config["evaluation"]["seed_start"] = 90101
    with pytest.raises(ValueError, match="disjoint from capability"):
        validate_outcome_lock(config)


def test_e17_outcome_lock_rejects_threshold_change() -> None:
    config = _outcome_config()
    config["primary_inference"]["practical_threshold_return"] = 0.25
    with pytest.raises(ValueError, match="practical threshold"):
        validate_outcome_lock(config)


@pytest.mark.parametrize(
    ("low", "high", "pvalue", "expected"),
    [
        (0.6, 1.0, 0.01, "detected_practically_large_return_degradation"),
        (0.1, 0.4, 0.01, "detected_return_degradation_below_practical_threshold"),
        (-0.2, 0.2, 0.40, "return_effect_bounded_within_practical_threshold"),
        (-1.0, -0.6, 0.01, "detected_practically_large_return_improvement"),
        (-0.8, 0.8, 0.40, "return_effect_inconclusive"),
    ],
)
def test_e17_primary_interpretation(
    low: float,
    high: float,
    pvalue: float,
    expected: str,
) -> None:
    assert (
        primary_interpretation(
            ci_low=low,
            ci_high=high,
            holm_p=pvalue,
            alpha=0.05,
            practical_threshold=0.5,
        )
        == expected
    )
