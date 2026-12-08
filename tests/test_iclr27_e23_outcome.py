from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

import pytest

from aep.iclr27.e18 import sha256_file
from aep.iclr27.e23_outcome import (
    exact_sign_flip_pvalue,
    paired_policy_contrasts,
    summarize_primary_family,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_CONFIG = json.loads(
    (REPO_ROOT / "configs/iclr27_e23_policy_inference_v1.json").read_text()
)
ANALYZER = runpy.run_path(str(REPO_ROOT / "scripts/analyze_iclr27_e23_outcome.py"))
run_analyzer = ANALYZER["run"]


def _paired_rows() -> list[dict[str, int | float | str]]:
    rows: list[dict[str, int | float | str]] = []
    for policy_seed in range(9510, 9516):
        for episode_seed in range(123101, 123105):
            rows.extend(
                [
                    {
                        "policy_seed": policy_seed,
                        "episode_seed": episode_seed,
                        "condition": "hailo_phase_early",
                        "return": 10.0 + policy_seed / 1000.0,
                    },
                    {
                        "policy_seed": policy_seed,
                        "episode_seed": episode_seed,
                        "condition": "hailo_phase_middle",
                        "return": 8.0 + policy_seed / 1000.0,
                    },
                ]
            )
    return rows


def test_e23_contrasts_reduce_to_one_value_per_policy() -> None:
    contrasts = paired_policy_contrasts(
        _paired_rows(),
        condition_a="hailo_phase_early",
        condition_b="hailo_phase_middle",
    )
    assert len(contrasts) == 6
    assert all(row["paired_episode_count"] == 4 for row in contrasts)
    assert [row["mean_return_contrast"] for row in contrasts] == pytest.approx([2.0] * 6)


def test_e23_primary_family_passes_only_at_policy_level() -> None:
    contrasts = paired_policy_contrasts(
        _paired_rows(),
        condition_a="hailo_phase_early",
        condition_b="hailo_phase_middle",
    )
    primary = INFERENCE_CONFIG["primary"]
    summary = summarize_primary_family(
        contrasts,
        bootstrap_seed=primary["bootstrap_seed"],
        bootstrap_replicates=primary["bootstrap_replicates"],
        practical_threshold=primary["practical_threshold_return"],
        alpha=primary["alpha"],
    )
    assert summary["policy_count"] == 6
    assert summary["exact_two_sided_sign_flip_p"] == pytest.approx(0.03125)
    assert summary["policy_bootstrap_95_ci"] == pytest.approx([2.0, 2.0])
    assert summary["success"] is True


def test_e23_primary_family_rejects_mixed_policy_directions() -> None:
    rows = [
        {"policy_seed": seed, "mean_return_contrast": value}
        for seed, value in zip(range(9510, 9516), [2.0, 2.0, 1.0, -1.0, -2.0, -2.0])
    ]
    summary = summarize_primary_family(
        rows,
        bootstrap_seed=20260824,
        bootstrap_replicates=2000,
        practical_threshold=0.5,
    )
    assert summary["success"] is False


def test_e23_pairing_rejects_missing_reset_seed() -> None:
    rows = _paired_rows()
    rows.pop()
    with pytest.raises(ValueError, match="paired reset-seed support differs"):
        paired_policy_contrasts(
            rows,
            condition_a="hailo_phase_early",
            condition_b="hailo_phase_middle",
        )


def test_sign_flip_rejects_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="finite vector"):
        exact_sign_flip_pvalue([1.0, float("nan")])


def test_e23_inference_lock_uses_policy_as_top_level_unit() -> None:
    primary = INFERENCE_CONFIG["primary"]
    assert primary["top_level_unit"] == "independently_trained_policy_seed"
    assert primary["minimum_policy_count"] == 6
    assert primary["within_policy_reduction"] == "mean_over_256_paired_reset_seeds"


def test_e23_analyzer_verifies_and_reduces_locked_table(tmp_path: Path) -> None:
    primary = INFERENCE_CONFIG["primary"]
    episode_table = tmp_path / "episodes.csv"
    with episode_table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("policy_seed", "episode_seed", "condition", "return"),
        )
        writer.writeheader()
        for policy_seed in range(9510, 9516):
            for episode_seed in range(
                primary["paired_seed_start"],
                primary["paired_seed_start"] + primary["paired_seed_count"],
            ):
                writer.writerow(
                    {
                        "policy_seed": policy_seed,
                        "episode_seed": episode_seed,
                        "condition": primary["condition_a"],
                        "return": 10.0,
                    }
                )
                writer.writerow(
                    {
                        "policy_seed": policy_seed,
                        "episode_seed": episode_seed,
                        "condition": primary["condition_b"],
                        "return": 8.0,
                    }
                )
    outcome_summary = tmp_path / "outcome.json"
    outcome_summary.write_text(
        json.dumps(
            {
                "status": "outcome_complete_pending_locked_analysis",
                "experiment_id": INFERENCE_CONFIG["experiment_id"],
                "inference_config_sha256": sha256_file(
                    REPO_ROOT / "configs/iclr27_e23_policy_inference_v1.json"
                ),
                "episode_table_path": str(episode_table),
                "episode_table_sha256": sha256_file(episode_table),
                "qualified_policy_seeds": list(range(9510, 9516)),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = run_analyzer(
        REPO_ROOT / "configs/iclr27_e23_policy_inference_v1.json",
        outcome_summary,
        tmp_path / "analysis",
    )
    assert summary["status"] == "primary_success"
    assert summary["primary"]["policy_count"] == 6
