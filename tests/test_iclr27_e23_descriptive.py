from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

import pytest

from aep.iclr27.e18 import sha256_file


REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARIZER = runpy.run_path(
    str(REPO_ROOT / "scripts/summarize_iclr27_e23_outcome_descriptive.py")
)
run_summarizer = SUMMARIZER["run"]


def _row(
    policy_seed: int,
    condition: str,
    episode_seed: int,
    value: float,
) -> dict[str, object]:
    return {
        "policy_seed": policy_seed,
        "condition": condition,
        "episode_seed": episode_seed,
        "return": value,
        "terminal_success": value > 0.0,
        "ever_success": value > 0.0,
        "final_goal_distance_m": 1.0 - value / 100.0,
        "action_saturation_fraction": 0.0,
    }


def test_e23_descriptive_summary_preserves_policy_units(tmp_path: Path) -> None:
    conditions = [
        "fp32",
        "edgetpu_phase_early",
        "edgetpu_phase_middle",
        "edgetpu_fixed_random",
        "hailo_phase_early",
        "hailo_phase_middle",
        "hailo_fixed_random",
    ]
    rows: list[dict[str, object]] = []
    for policy_seed in (9510, 9511):
        for condition in conditions:
            value = 10.0
            if condition == "hailo_phase_middle":
                value = 2.0 if policy_seed == 9510 else 6.0
            for episode_seed in (123101, 123102):
                rows.append(_row(policy_seed, condition, episode_seed, value))

    episode_table = tmp_path / "episodes.csv"
    with episode_table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcome_path = tmp_path / "outcome.json"
    outcome_path.write_text(
        json.dumps(
            {
                "status": "outcome_complete_pending_locked_analysis",
                "experiment_id": "fixture",
                "episode_table_path": str(episode_table),
                "episode_table_sha256": sha256_file(episode_table),
                "qualified_policy_seeds": [9510, 9511],
                "conditions_per_policy": conditions,
                "paired_seed_start": 123101,
                "paired_seed_count": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = run_summarizer(outcome_path, tmp_path / "result")

    contrast = result["hailo_phase_early_minus_middle"]
    assert contrast["policy_count"] == 2
    assert contrast["mean_policy_return_contrast"] == pytest.approx(6.0)
    assert contrast["median_policy_return_contrast"] == pytest.approx(6.0)
    assert contrast["positive_return_policy_count"] == 2
    assert contrast["return_above_0_5_policy_count"] == 2
    assert contrast["mean_policy_terminal_success_contrast"] == pytest.approx(0.0)


def test_e23_descriptive_summary_rejects_incomplete_cell(tmp_path: Path) -> None:
    conditions = [
        "fp32",
        "edgetpu_phase_early",
        "edgetpu_phase_middle",
        "edgetpu_fixed_random",
        "hailo_phase_early",
        "hailo_phase_middle",
        "hailo_fixed_random",
    ]
    rows = [_row(9510, condition, 123101, 1.0) for condition in conditions]
    rows.extend(_row(9510, condition, 123102, 1.0) for condition in conditions[:-1])
    episode_table = tmp_path / "episodes.csv"
    with episode_table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcome_path = tmp_path / "outcome.json"
    outcome_path.write_text(
        json.dumps(
            {
                "status": "outcome_complete_pending_locked_analysis",
                "experiment_id": "fixture",
                "episode_table_path": str(episode_table),
                "episode_table_sha256": sha256_file(episode_table),
                "qualified_policy_seeds": [9510],
                "conditions_per_policy": conditions,
                "paired_seed_start": 123101,
                "paired_seed_count": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="episode support differs"):
        run_summarizer(outcome_path, tmp_path / "result")
