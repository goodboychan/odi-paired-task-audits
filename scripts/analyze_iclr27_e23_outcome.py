#!/usr/bin/env python3
"""Analyze the locked E23 policy-level primary outcome."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file  # noqa: E402
from aep.iclr27.e23_outcome import (  # noqa: E402
    paired_policy_contrasts,
    summarize_primary_family,
)


DEFAULT_INFERENCE = REPO_ROOT / "configs/iclr27_e23_policy_inference_v1.json"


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


def run(
    inference_path: Path,
    outcome_summary_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    inference = _read_json(inference_path)
    outcome = _read_json(outcome_summary_path)
    if outcome["status"] != "outcome_complete_pending_locked_analysis":
        raise RuntimeError("E23 outcome execution is not complete")
    if outcome["experiment_id"] != inference["experiment_id"]:
        raise RuntimeError("E23 outcome and inference experiment ids differ")
    if sha256_file(inference_path) != str(outcome["inference_config_sha256"]):
        raise RuntimeError("E23 inference config hash differs from the outcome lock")
    episode_table = _resolve(outcome["episode_table_path"])
    if sha256_file(episode_table) != str(outcome["episode_table_sha256"]):
        raise RuntimeError("E23 outcome episode-table hash differs")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite E23 analysis: {output_dir}")

    rows = _read_csv(episode_table)
    primary = inference["primary"]
    condition_a = str(primary["condition_a"])
    condition_b = str(primary["condition_b"])
    primary_rows = [row for row in rows if row["condition"] in {condition_a, condition_b}]
    observed_policies = sorted({int(row["policy_seed"]) for row in primary_rows})
    expected_policies = [int(value) for value in outcome["qualified_policy_seeds"]]
    if observed_policies != expected_policies:
        raise RuntimeError("E23 primary policy support differs from the outcome lock")
    expected_seeds = set(
        range(
            int(primary["paired_seed_start"]),
            int(primary["paired_seed_start"]) + int(primary["paired_seed_count"]),
        )
    )
    for policy_seed in expected_policies:
        for condition in (condition_a, condition_b):
            observed_seeds = {
                int(row["episode_seed"])
                for row in primary_rows
                if int(row["policy_seed"]) == policy_seed and row["condition"] == condition
            }
            if observed_seeds != expected_seeds:
                raise RuntimeError(
                    f"E23 primary seed support differs: policy {policy_seed}, {condition}"
                )

    policy_contrasts = paired_policy_contrasts(
        primary_rows,
        condition_a=condition_a,
        condition_b=condition_b,
    )
    family = summarize_primary_family(
        policy_contrasts,
        bootstrap_seed=int(primary["bootstrap_seed"]),
        bootstrap_replicates=int(primary["bootstrap_replicates"]),
        practical_threshold=float(primary["practical_threshold_return"]),
        alpha=float(primary["alpha"]),
    )
    output_dir.mkdir(parents=True)
    contrasts_path = output_dir / "e23_primary_policy_contrasts.csv"
    _write_csv(contrasts_path, policy_contrasts)
    summary = {
        "schema_version": 1,
        "experiment_id": inference["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "primary_success" if family["success"] else "primary_miss",
        "inference_config_path": _display_path(inference_path),
        "inference_config_sha256": sha256_file(inference_path),
        "outcome_summary_path": _display_path(outcome_summary_path),
        "outcome_summary_sha256": sha256_file(outcome_summary_path),
        "episode_table_path": _display_path(episode_table),
        "episode_table_sha256": sha256_file(episode_table),
        "policy_contrasts_path": _display_path(contrasts_path),
        "policy_contrasts_sha256": sha256_file(contrasts_path),
        "primary": family,
        "interpretation": (
            "cross-policy calibration-support replication succeeds under the locked rule"
            if family["success"]
            else "cross-policy calibration-support replication misses under the locked rule"
        ),
        "scope": (
            "The independently trained policy is the top-level unit. This family tests one "
            "E21/E22-informed calibration-support contrast and does not validate CLAE as a "
            "general full-episode selector."
        ),
    }
    summary_path = output_dir / "e23_primary_summary.json"
    _write_json(summary_path, summary)
    (output_dir / "README.md").write_text(
        "# E23 policy-level primary analysis\n\n"
        f"Status: `{summary['status']}`.\n\n"
        "The primary contrast is Hailo phase-early minus phase-middle mean return. "
        "Each policy contributes one value after averaging its 256 paired reset seeds. "
        "Inference uses the prospectively fixed exchangeability-based sign-flip test and policy bootstrap.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-config", type=Path, default=DEFAULT_INFERENCE)
    parser.add_argument("--outcome-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(
        _resolve(args.inference_config),
        _resolve(args.outcome_summary),
        _resolve(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
