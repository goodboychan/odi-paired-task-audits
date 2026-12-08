from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO_ROOT / "docs/iclr27/E14/2026-08-02_results"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _as_bool(value: str) -> bool:
    return value.lower() == "true"


def test_e14_tracked_rows_reproduce_primary_results() -> None:
    summary = json.loads((RESULT_DIR / "e14_result_summary.json").read_text())
    table_path = RESULT_DIR / "e14_unforced_return_episode_table.csv"
    rows = _rows(table_path)
    assert len(rows) == 960
    assert _sha256(table_path) == summary["tracked_episode_table"]["sha256"]

    by_condition = {
        condition: {
            int(row["episode_seed"]): row
            for row in rows
            if row["condition"] == condition
        }
        for condition in ("fp32", "edgetpu_int8", "hailo_int8")
    }
    expected_seeds = set(range(81101, 81421))
    assert all(set(condition_rows) == expected_seeds for condition_rows in by_condition.values())

    results = {row["backend_id"]: row for row in summary["primary_results"]}
    fp32_returns = {
        seed: float(row["return"]) for seed, row in by_condition["fp32"].items()
    }
    assert sum(fp32_returns.values()) / 320 == pytest.approx(5539.088969005189)
    for backend_id in ("edgetpu_int8", "hailo_int8"):
        backend_returns = {
            seed: float(row["return"])
            for seed, row in by_condition[backend_id].items()
        }
        differences = [
            fp32_returns[seed] - backend_returns[seed] for seed in sorted(expected_seeds)
        ]
        result = results[backend_id]
        assert sum(backend_returns.values()) / 320 == pytest.approx(
            result["backend_mean_return"]
        )
        assert sum(differences) / 320 == pytest.approx(
            result["return_degradation_mean"]
        )
        assert sum(value > 0.0 for value in differences) == result["positive_pair_count"]
        assert result["interpretation"] == "detected_practically_large_degradation"


def test_e14_tracked_rows_reproduce_fixed_decomposition() -> None:
    summary = json.loads((RESULT_DIR / "e14_result_summary.json").read_text())
    rows = _rows(RESULT_DIR / "e14_unforced_return_episode_table.csv")
    by_condition = {
        condition: {
            int(row["episode_seed"]): row
            for row in rows
            if row["condition"] == condition
        }
        for condition in ("fp32", "edgetpu_int8", "hailo_int8")
    }
    results = {row["backend_id"]: row for row in summary["secondary_results"]}
    for backend_id in ("edgetpu_int8", "hailo_int8"):
        progress = []
        lengths = []
        for seed in sorted(by_condition["fp32"]):
            fp32 = by_condition["fp32"][seed]
            backend = by_condition[backend_id][seed]
            progress.append(
                float(fp32["forward_progress_m"])
                - float(backend["forward_progress_m"])
            )
            lengths.append(float(fp32["length"]) - float(backend["length"]))
        result = results[backend_id]
        assert sum(progress) / 320 == pytest.approx(
            result["forward_progress_m_degradation_mean"]
        )
        assert sum(lengths) / 320 == pytest.approx(result["length_degradation_mean"])
        fp32_termination = sum(
            _as_bool(row["native_health_termination"])
            for row in by_condition["fp32"].values()
        ) / 320
        backend_termination = sum(
            _as_bool(row["native_health_termination"])
            for row in by_condition[backend_id].values()
        ) / 320
        assert fp32_termination == pytest.approx(result["fp32_termination_rate"])
        assert backend_termination == pytest.approx(result["backend_termination_rate"])


def test_e14_reward_components_reconstruct_every_episode_return() -> None:
    rows = _rows(RESULT_DIR / "e14_unforced_return_episode_table.csv")
    component_columns = (
        "reward_forward_total",
        "reward_survive_total",
        "reward_ctrl_total",
        "reward_contact_total",
    )
    residuals = []
    for row in rows:
        reconstructed = sum(float(row[column]) for column in component_columns)
        residual = float(row["return"]) - reconstructed
        residuals.append(abs(residual))
        assert residual == pytest.approx(float(row["reward_component_residual"]), abs=1e-10)
    assert max(residuals) < 5e-10
