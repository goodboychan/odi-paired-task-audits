#!/usr/bin/env python3
"""Analyze the locked E23 fixed-state calibration-support diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file  # noqa: E402
from aep.iclr27.e22 import effective_error_diagnostics  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e23_measurement_diagnostic_v1.json"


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


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_backend_dump(path: Path, expected_state_ids: np.ndarray) -> np.ndarray:
    """Load one backend JSONL dump in exact state-id order."""

    by_id: dict[int, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not bool(row.get("valid", True)):
            raise RuntimeError(f"invalid E23 backend row in {path}")
        state_id = int(row["state_id"])
        if state_id in by_id:
            raise RuntimeError(f"duplicate E23 state id {state_id} in {path}")
        by_id[state_id] = np.asarray(row["pi_backend"], dtype=np.float64)
    expected = [int(value) for value in np.asarray(expected_state_ids, dtype=np.int64)]
    if set(by_id) != set(expected) or len(by_id) != len(expected):
        raise RuntimeError(f"E23 backend state support differs: {path}")
    actions = np.stack([by_id[state_id] for state_id in expected])
    if actions.ndim != 2 or not np.all(np.isfinite(actions)):
        raise RuntimeError(f"E23 backend actions are invalid: {path}")
    return actions


def analyze(
    *,
    config_path: Path,
    dump_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = _read_json(config_path)
    manifest = _read_json(dump_manifest_path)
    if manifest["status"] != "measurement_dumps_complete_no_task_outcomes":
        raise RuntimeError("E23 measurement dumps are incomplete")
    if bool(manifest.get("task_outcomes_accessed")):
        raise RuntimeError("E23 measurement manifest reports task-outcome access")
    if manifest["experiment_id"] != config["experiment_id"]:
        raise RuntimeError("E23 measurement experiment ids differ")
    if sha256_file(config_path) != str(manifest["diagnostic_config_sha256"]):
        raise RuntimeError("E23 measurement diagnostic config hash differs")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite E23 diagnostic: {output_dir}")

    policy_seeds = tuple(int(value) for value in manifest["qualified_policy_seeds"])
    if len(policy_seeds) < 6 or len(set(policy_seeds)) != len(policy_seeds):
        raise RuntimeError("E23 measurement policy support is below the lock")
    expected_cells = {
        (policy_seed, backend, variant)
        for policy_seed in policy_seeds
        for backend in config["support"]["backends"]
        for variant in config["support"]["variants"]
    }
    records = {
        (int(row["policy_seed"]), str(row["backend"]), str(row["variant_id"])): row
        for row in manifest["dumps"]
    }
    if set(records) != expected_cells or len(records) != len(manifest["dumps"]):
        raise RuntimeError("E23 measurement dump family differs from the lock")

    tail_threshold = float(config["effective_error"]["tail_threshold_l2"])
    early_t_max = 3
    diagnostic_rows: list[dict[str, Any]] = []
    for key in sorted(records):
        policy_seed, backend, variant_id = key
        record = records[key]
        states_path = _resolve(record["measurement_states_path"])
        if sha256_file(states_path) != str(record["measurement_states_sha256"]):
            raise RuntimeError(f"E23 measurement state hash differs: {key}")
        repeat_paths = [_resolve(value) for value in record["repeat_paths"]]
        repeat_hashes = [str(value) for value in record["repeat_sha256"]]
        if len(repeat_paths) != 2 or len(repeat_hashes) != 2:
            raise RuntimeError(f"E23 measurement repeat support differs: {key}")
        with np.load(states_path, allow_pickle=False) as loaded:
            state_ids = np.asarray(loaded["state_id"], dtype=np.int64)
            timesteps = np.asarray(loaded["t"], dtype=np.int64)
            pi_fp32 = np.asarray(loaded["pi_fp32"], dtype=np.float64)
        if state_ids.shape != (800,) or pi_fp32.shape != (800, 4):
            raise RuntimeError(f"E23 measurement panel shape differs: {key}")
        repeats = []
        for path, expected_hash in zip(repeat_paths, repeat_hashes, strict=True):
            if sha256_file(path) != expected_hash:
                raise RuntimeError(f"E23 measurement dump hash differs: {key}, {path}")
            repeats.append(load_backend_dump(path, state_ids))
        maximum_repeat_difference = float(np.max(np.abs(repeats[0] - repeats[1])))
        if maximum_repeat_difference != 0.0:
            raise RuntimeError(f"E23 measurement repeatability failed: {key}")
        diagnostics = effective_error_diagnostics(
            pi_fp32,
            repeats[0],
            measurement_t=timesteps,
            action_low=np.full(4, -1.0),
            action_high=np.full(4, 1.0),
            tail_l2_threshold=tail_threshold,
            early_t_max=early_t_max,
        )
        diagnostic_rows.append(
            {
                "policy_seed": policy_seed,
                "backend": backend,
                "variant_id": variant_id,
                "measurement_state_count": int(state_ids.size),
                "maximum_repeat_action_difference": maximum_repeat_difference,
                **diagnostics,
            }
        )

    by_cell = {
        (int(row["policy_seed"]), str(row["backend"]), str(row["variant_id"])): row
        for row in diagnostic_rows
    }
    contrast_rows: list[dict[str, Any]] = []
    for policy_seed in policy_seeds:
        for backend in config["support"]["backends"]:
            early = by_cell[(policy_seed, backend, "phase_early")]
            middle = by_cell[(policy_seed, backend, "phase_middle")]
            contrast_rows.append(
                {
                    "policy_seed": policy_seed,
                    "backend": backend,
                    "phase_middle_minus_early_p99_l2": float(
                        middle["effective_l2_p99"]
                    )
                    - float(early["effective_l2_p99"]),
                    "phase_middle_minus_early_early_tail_fraction": float(
                        middle["early_state_tail_fraction"]
                    )
                    - float(early["early_state_tail_fraction"]),
                    "phase_middle_tail_state_t_max": int(middle["tail_state_t_max"]),
                    "phase_early_tail_state_t_max": int(early["tail_state_t_max"]),
                }
            )

    aggregate = {}
    for backend in config["support"]["backends"]:
        backend_rows = [row for row in contrast_rows if row["backend"] == backend]
        aggregate[backend] = {
            "policy_count": len(backend_rows),
            "p99_middle_gt_early_policy_count": sum(
                float(row["phase_middle_minus_early_p99_l2"]) > 0.0
                for row in backend_rows
            ),
            "early_tail_middle_gt_early_policy_count": sum(
                float(row["phase_middle_minus_early_early_tail_fraction"]) > 0.0
                for row in backend_rows
            ),
            "median_middle_minus_early_p99_l2": float(
                np.median(
                    [float(row["phase_middle_minus_early_p99_l2"]) for row in backend_rows]
                )
            ),
            "median_middle_minus_early_early_tail_fraction": float(
                np.median(
                    [
                        float(row["phase_middle_minus_early_early_tail_fraction"])
                        for row in backend_rows
                    ]
                )
            ),
        }

    output_dir.mkdir(parents=True)
    diagnostics_path = output_dir / "e23_measurement_diagnostics.csv"
    contrasts_path = output_dir / "e23_measurement_contrasts.csv"
    _write_csv(diagnostics_path, diagnostic_rows)
    _write_csv(contrasts_path, contrast_rows)
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "descriptive_measurement_diagnostic_complete",
        "analysis_role": "E21/E22-informed outcome-blind descriptive support",
        "diagnostic_config_path": _display_path(config_path),
        "diagnostic_config_sha256": sha256_file(config_path),
        "dump_manifest_path": _display_path(dump_manifest_path),
        "dump_manifest_sha256": sha256_file(dump_manifest_path),
        "qualified_policy_seeds": list(policy_seeds),
        "diagnostic_table_path": _display_path(diagnostics_path),
        "diagnostic_table_sha256": sha256_file(diagnostics_path),
        "contrast_table_path": _display_path(contrasts_path),
        "contrast_table_sha256": sha256_file(contrasts_path),
        "aggregate": aggregate,
        "outcome_family_changed": False,
        "interpretation_guardrail": (
            "This diagnostic describes whether the known seed-9500 early-state tail pattern "
            "repeats. It neither predicts nor gates the separately locked task outcomes."
        ),
    }
    _write_json(output_dir / "e23_measurement_summary.json", summary)
    (output_dir / "README.md").write_text(
        "# E23 fixed-state measurement diagnostic\n\n"
        "This outcome-blind diagnostic applies the E22-informed `t <= 3` and "
        "post-clip `L2 > 0.5` definitions to every qualified policy and all six "
        "artifacts. It cannot change the task-outcome family.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dump-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(
        config_path=_resolve(args.config),
        dump_manifest_path=_resolve(args.dump_manifest),
        output_dir=_resolve(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
