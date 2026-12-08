#!/usr/bin/env python3
"""Create deterministic descriptive summaries for the completed E23 outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file  # noqa: E402


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    lowered = str(value).strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _summarize(rows: list[dict[str, str]]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("cannot summarize an empty E23 cell")
    return {
        "episode_count": len(rows),
        "return_mean": float(np.mean([float(row["return"]) for row in rows])),
        "terminal_success_rate": float(
            np.mean([_as_bool(row["terminal_success"]) for row in rows])
        ),
        "ever_success_rate": float(
            np.mean([_as_bool(row["ever_success"]) for row in rows])
        ),
        "final_goal_distance_mean_m": float(
            np.mean([float(row["final_goal_distance_m"]) for row in rows])
        ),
        "action_saturation_fraction": float(
            np.mean([float(row["action_saturation_fraction"]) for row in rows])
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _contrast_summary(
    policy_rows: list[dict[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
) -> dict[str, Any]:
    policies = sorted({int(row["policy_seed"]) for row in policy_rows})
    values: list[dict[str, float | int]] = []
    for policy_seed in policies:
        rows = [
            row
            for row in policy_rows
            if int(row["policy_seed"]) == policy_seed
            and str(row["condition"]) in {condition_a, condition_b}
        ]
        keyed = {str(row["condition"]): row for row in rows}
        if set(keyed) != {condition_a, condition_b}:
            raise ValueError(f"missing contrast cell for policy {policy_seed}")
        values.append(
            {
                "policy_seed": policy_seed,
                "return_contrast": float(keyed[condition_a]["return_mean"])
                - float(keyed[condition_b]["return_mean"]),
                "terminal_success_contrast": float(
                    keyed[condition_a]["terminal_success_rate"]
                )
                - float(keyed[condition_b]["terminal_success_rate"]),
                "ever_success_contrast": float(keyed[condition_a]["ever_success_rate"])
                - float(keyed[condition_b]["ever_success_rate"]),
            }
        )
    return_values = np.asarray(
        [float(row["return_contrast"]) for row in values], dtype=np.float64
    )
    terminal_values = np.asarray(
        [float(row["terminal_success_contrast"]) for row in values],
        dtype=np.float64,
    )
    return {
        "condition_a": condition_a,
        "condition_b": condition_b,
        "policy_count": len(values),
        "mean_policy_return_contrast": float(np.mean(return_values)),
        "median_policy_return_contrast": float(np.median(return_values)),
        "positive_return_policy_count": int(np.sum(return_values > 0.0)),
        "return_above_0_5_policy_count": int(np.sum(return_values > 0.5)),
        "mean_policy_terminal_success_contrast": float(np.mean(terminal_values)),
        "policy_values": values,
    }


def run(outcome_summary_path: Path, output_dir: Path) -> dict[str, Any]:
    outcome = _read_json(outcome_summary_path)
    if outcome["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E23 outcome execution is not complete")
    episode_table = _resolve(outcome["episode_table_path"])
    if sha256_file(episode_table) != str(outcome["episode_table_sha256"]):
        raise RuntimeError("E23 outcome episode-table hash differs")

    rows = _read_csv(episode_table)
    expected_policies = [int(value) for value in outcome["qualified_policy_seeds"]]
    expected_conditions = [str(value) for value in outcome["conditions_per_policy"]]
    expected_seeds = set(
        range(
            int(outcome["paired_seed_start"]),
            int(outcome["paired_seed_start"]) + int(outcome["paired_seed_count"]),
        )
    )
    grouped: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["policy_seed"]), str(row["condition"]))].append(row)
    expected_cells = {
        (policy_seed, condition)
        for policy_seed in expected_policies
        for condition in expected_conditions
    }
    if set(grouped) != expected_cells:
        raise RuntimeError("E23 policy-condition support differs from the outcome lock")

    policy_condition_rows: list[dict[str, Any]] = []
    for policy_seed in expected_policies:
        for condition in expected_conditions:
            cell = grouped[(policy_seed, condition)]
            observed_seeds = {int(row["episode_seed"]) for row in cell}
            if observed_seeds != expected_seeds or len(cell) != len(expected_seeds):
                raise RuntimeError(
                    f"E23 episode support differs: policy {policy_seed}, {condition}"
                )
            policy_condition_rows.append(
                {
                    "policy_seed": policy_seed,
                    "condition": condition,
                    **_summarize(cell),
                }
            )

    condition_rows: list[dict[str, Any]] = []
    for condition in expected_conditions:
        cell = [row for row in rows if row["condition"] == condition]
        condition_rows.append(
            {
                "condition": condition,
                "policy_count": len(expected_policies),
                **_summarize(cell),
            }
        )

    summary = {
        "schema_version": 1,
        "experiment_id": outcome["experiment_id"],
        "status": "descriptive_complete",
        "scope": (
            "These condition and supporting endpoint summaries are descriptive. "
            "They do not expand or replace the locked Hailo return family."
        ),
        "outcome_summary_path": _display_path(outcome_summary_path),
        "outcome_summary_sha256": sha256_file(outcome_summary_path),
        "episode_table_path": _display_path(episode_table),
        "episode_table_sha256": sha256_file(episode_table),
        "hailo_phase_early_minus_middle": _contrast_summary(
            policy_condition_rows,
            condition_a="hailo_phase_early",
            condition_b="hailo_phase_middle",
        ),
        "edgetpu_phase_early_minus_middle": _contrast_summary(
            policy_condition_rows,
            condition_a="edgetpu_phase_early",
            condition_b="edgetpu_phase_middle",
        ),
        "hailo_phase_early_minus_fixed_random": _contrast_summary(
            policy_condition_rows,
            condition_a="hailo_phase_early",
            condition_b="hailo_fixed_random",
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "conditions": output_dir / "e23_descriptive_condition_summary.csv",
        "policy_conditions": output_dir / "e23_descriptive_policy_condition_summary.csv",
        "summary": output_dir / "e23_descriptive_summary.json",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite E23 descriptive outputs: {existing}")
    _write_csv(outputs["conditions"], condition_rows)
    _write_csv(outputs["policy_conditions"], policy_condition_rows)
    summary["condition_summary_path"] = _display_path(outputs["conditions"])
    summary["condition_summary_sha256"] = sha256_file(outputs["conditions"])
    summary["policy_condition_summary_path"] = _display_path(
        outputs["policy_conditions"]
    )
    summary["policy_condition_summary_sha256"] = sha256_file(
        outputs["policy_conditions"]
    )
    _write_json(outputs["summary"], summary)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(_resolve(args.outcome_summary), _resolve(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
