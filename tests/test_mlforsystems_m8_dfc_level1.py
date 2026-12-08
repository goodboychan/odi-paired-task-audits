from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compile_mlforsystems_m8_dfc_level1_robustness import (
    _load_cells,
    _log_gate,
)
from scripts.run_mlforsystems_m8_fixed_state_gate import _load_historical_dump
from scripts.run_mlforsystems_m8_task_outcomes import _condition_specs
from scripts.analyze_mlforsystems_m8_task_outcomes import _family_summary, _friedman
from scripts.analyze_mlforsystems_m8_range_change_sensitivity import (
    paired_selection_aware_range_change,
)


CONFIG_PATH = REPO_ROOT / "configs/mlforsystems2026_m8_dfc_level1_stage_a_v1.json"
RANGE_SENSITIVITY_PATH = (
    REPO_ROOT
    / "docs/mlforsystems2026/M8/2026-08-23_results/"
    "m8_range_change_sensitivity.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_stage_a_lock_is_outcome_blind_and_retains_complete_families() -> None:
    config = _config()
    assert config["scope"]["task_outcomes_authorized"] is False
    assert config["outcome_access_disclosure"]["level1_task_outcomes_accessed"] is False
    assert config["outcome_access_disclosure"]["level0_task_outcomes_known"] is True
    assert len(config["single_policy_family"]["variants"]) == 8
    assert config["cross_policy_replication"]["policy_seeds"] == list(range(9510, 9518))
    assert config["cross_policy_replication"]["variants"] == [
        "phase_early",
        "phase_middle",
    ]
    level1 = config["compile_contract"]["model_scripts"]["level1"]
    script = REPO_ROOT / level1["path"]
    assert _sha256(script) == level1["sha256"]
    assert script.read_text(encoding="utf-8").strip() == (
        "model_optimization_flavor(optimization_level=1, compression_level=0)"
    )
    level0 = config["compile_contract"]["model_scripts"]["level0"]
    level0_script = REPO_ROOT / level0["path"]
    assert _sha256(level0_script) == level0["sha256"]
    assert level0_script.read_text(encoding="utf-8").strip() == (
        "model_optimization_flavor(optimization_level=0, compression_level=0)"
    )
    assert config["compile_contract"]["expected_artifact_count"] == 48


@pytest.mark.requires_local_artifacts(
    "runs/iclr27/E20/fetchreach_calibration_match_v1/family/"
    "calibration_family_manifest.json",
)
def test_stage_a_resolves_and_hashes_all_24_fixed_cells() -> None:
    cells = _load_cells(_config())
    assert len(cells) == 24
    assert sum(row["cohort"] == "single_policy_eight_rule_family" for row in cells) == 8
    assert sum(row["cohort"] == "eight_policy_early_middle_replication" for row in cells) == 16
    assert {row["policy_seed"] for row in cells} == {9500, *range(9510, 9518)}
    assert all(row["calibration_row_count"] == 64 for row in cells)
    assert all(_sha256(row["onnx_path"]) == row["onnx_sha256"] for row in cells)
    assert all(
        _sha256(row["calibration_path"]) == row["calibration_sha256"] for row in cells
    )


def test_level1_log_gate_requires_consumed_count_and_bias_correction() -> None:
    config = _config()
    level1_log = "\n".join(
        [
            "Using dataset with 64 entries for calibration",
            "Starting Bias Correction",
            "Model Optimization Algorithm Bias Correction is done",
        ]
    )
    record = _log_gate(level1_log, config, "synthetic", "level1")
    assert record["reported_consumed_rows"] == 64
    assert record["optimization_level_zero_reduction"] is False
    assert record["bias_correction_skipped"] is False
    assert record["bias_correction_completed"] is True

    level0_log = "\n".join(
        [
            "Using dataset with 64 entries for calibration",
            "Bias Correction skipped",
        ]
    )
    level0_record = _log_gate(level0_log, config, "synthetic", "level0")
    assert level0_record["bias_correction_skipped"] is True

    with pytest.raises(RuntimeError, match="reduced to level 0"):
        _log_gate(
            level1_log + "\nReducing optimization level to 0",
            config,
            "synthetic",
            "level1",
        )
    with pytest.raises(RuntimeError, match="skipped"):
        _log_gate(
            level1_log + "\nBias Correction skipped",
            config,
            "synthetic",
            "level1",
        )
    with pytest.raises(RuntimeError, match="no completion evidence"):
        _log_gate(
            "Using dataset with 64 entries for calibration\nStarting Bias Correction",
            config,
            "synthetic",
            "level1",
        )


def test_fixed_state_historical_dump_parser(tmp_path: Path) -> None:
    path = tmp_path / "dump.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "state_id": 11,
                        "pi_backend": [0.1, 0.2, 0.3, 0.4],
                        "valid": True,
                    }
                ),
                json.dumps(
                    {
                        "state_id": 12,
                        "pi_backend": [-0.1, -0.2, -0.3, -0.4],
                        "valid": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    state_ids, actions = _load_historical_dump(path)
    assert state_ids.tolist() == [11, 12]
    assert actions.shape == (2, 4)
    assert actions[1].tolist() == pytest.approx([-0.1, -0.2, -0.3, -0.4])


def test_stage_b_condition_family_has_48_matched_cells() -> None:
    config = {
        "evaluation": {
            "levels": ["level0", "level1"],
            "single_policy_family": {
                "policy_seed": 9500,
                "seed_start": 103101,
                "seed_count": 1024,
                "variants": [
                    "episode_head",
                    "episode_tail",
                    "even_episodes",
                    "odd_episodes",
                    "phase_early",
                    "phase_middle",
                    "phase_late",
                    "fixed_random",
                ],
            },
            "cross_policy_replication": {
                "policy_seeds": list(range(9510, 9518)),
                "seed_start": 123101,
                "seed_count": 256,
                "variants": ["phase_early", "phase_middle"],
            },
        }
    }
    specs = _condition_specs(config)
    assert len(specs) == 48
    assert sum(row["cohort"] == "single_policy_eight_rule_family" for row in specs) == 16
    assert (
        sum(row["cohort"] == "eight_policy_early_middle_replication" for row in specs)
        == 32
    )
    assert {row["level"] for row in specs} == {"level0", "level1"}


def test_family_summary_reports_selection_aware_range() -> None:
    offsets = np.arange(8, dtype=np.float64)
    values = np.tile(offsets, (32, 1))
    summary = _family_summary(
        values,
        [f"v{index}" for index in range(8)],
        bootstrap_seed=17,
        bootstrap_replicates=1000,
    )
    assert summary["best_variant"] == "v7"
    assert summary["worst_variant"] == "v0"
    assert summary["best_minus_worst_mean_return_range"] == pytest.approx(7.0)
    assert summary["selection_aware_range_bootstrap_95_ci"] == pytest.approx([7.0, 7.0])


def test_friedman_degenerate_family_is_a_nondetection() -> None:
    statistic, p_value = _friedman(np.ones((32, 8), dtype=np.float64))
    assert statistic == 0.0
    assert p_value == 1.0


def test_paired_range_change_reselects_family_extrema() -> None:
    level0 = np.tile(np.asarray([0.0, 1.0, 7.0]), (32, 1))
    level1 = np.tile(np.asarray([6.0, 1.0, 0.0]), (32, 1))
    result = paired_selection_aware_range_change(
        level0,
        level1,
        bootstrap_seed=23,
        bootstrap_replicates=1000,
    )
    assert result["level0_range"] == pytest.approx(7.0)
    assert result["level1_range"] == pytest.approx(6.0)
    assert result["level1_minus_level0_range_change"] == pytest.approx(-1.0)
    assert result["paired_selection_aware_bootstrap_95_ci"] == pytest.approx(
        [-1.0, -1.0]
    )


def test_range_change_sensitivity_is_labeled_post_outcome() -> None:
    result = json.loads(RANGE_SENSITIVITY_PATH.read_text(encoding="utf-8"))
    assert result["analysis_status"] == "post_outcome_secondary_sensitivity"
    assert result["locked_primary_analysis_changed"] is False
    assert result["post_outcome_interval_within_plus_minus_threshold"] is False
    assert result["result"]["level1_minus_level0_range_change"] == pytest.approx(
        -0.3595885843201927
    )
    assert result["result"]["paired_selection_aware_bootstrap_95_ci"] == pytest.approx(
        [-0.5348012162129672, -0.20524094842431673]
    )
