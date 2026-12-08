#!/usr/bin/env python3
"""Collect the locked E23 fixed-state backend dumps without task rollouts."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file, validate_hashed_files  # noqa: E402
from aep.iclr27.e23_execution import validate_outcome_lock  # noqa: E402
from scripts.run_iclr27_e18_fetchreach_full_episode import (  # noqa: E402
    _backend_config,
    _git_head,
    _read_json,
    _remote_hashes,
    _resolve,
    _tracked_status,
)
from scripts.run_online_backend_rollout_sanity import RemoteBatchPredictor  # noqa: E402


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_dump(path: Path, state_ids: np.ndarray, actions: np.ndarray) -> None:
    ids = np.asarray(state_ids, dtype=np.int64)
    values = np.asarray(actions, dtype=np.float64)
    if ids.ndim != 1 or values.shape != (ids.size, 4):
        raise ValueError("E23 measurement dump arrays have invalid shapes")
    if len(set(int(value) for value in ids)) != ids.size:
        raise ValueError("E23 measurement state ids are not unique")
    if not np.all(np.isfinite(values)):
        raise ValueError("E23 measurement actions are not finite")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for state_id, action in zip(ids, values, strict=True):
            handle.write(
                json.dumps(
                    {
                        "state_id": int(state_id),
                        "pi_backend": [float(value) for value in action],
                        "valid": True,
                    },
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )


def _artifact_specs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [dict(row) for row in config["artifacts"]]
    for row in rows:
        path = _resolve(row["local_model_path"])
        if sha256_file(path) != str(row["model_sha256"]):
            raise RuntimeError(
                "E23 measurement local artifact hash differs: "
                f"{row['policy_seed']}, {row['backend']}, {row['variant_id']}"
            )
    return rows


def _panel_specs(panel: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["policy_seed"]): dict(row) for row in panel["policies"]}


def run(execution_config_path: Path) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E23 measurement dumps")
    execution = _read_json(execution_config_path)
    if execution["status"] != "measurement_execution_locked_before_backend_dumps":
        raise RuntimeError("E23 measurement execution is not locked")
    if bool(execution.get("task_outcomes_authorized")):
        raise RuntimeError("E23 measurement execution must not authorize task outcomes")
    if int(execution["state_count_per_policy"]) != 800:
        raise RuntimeError("E23 measurement state support differs from the lock")
    if int(execution["repeat_count"]) != 2:
        raise RuntimeError("E23 measurement repeat support differs from the lock")
    runner_path = _resolve(execution["runner_path"])
    if sha256_file(runner_path) != str(execution["runner_sha256"]):
        raise RuntimeError("E23 measurement runner hash differs from the lock")

    outcome_config_path = _resolve(execution["outcome_config_path"])
    if sha256_file(outcome_config_path) != str(execution["outcome_config_sha256"]):
        raise RuntimeError("E23 outcome config hash differs from the measurement lock")
    outcome = _read_json(outcome_config_path)
    validate_outcome_lock(outcome)
    validate_hashed_files(outcome["fixed_inputs"], repo_root=REPO_ROOT, label="E23 fixed input")
    if not bool(outcome["access_boundary"]["measurement_dumps_authorized"]):
        raise RuntimeError("E23 outcome lock does not authorize measurement dumps")

    diagnostic_path = _resolve(execution["diagnostic_config_path"])
    if sha256_file(diagnostic_path) != str(execution["diagnostic_config_sha256"]):
        raise RuntimeError("E23 diagnostic config hash differs")
    panel_path = _resolve(execution["panel_manifest_path"])
    if sha256_file(panel_path) != str(execution["panel_manifest_sha256"]):
        raise RuntimeError("E23 panel manifest hash differs")
    panel = _read_json(panel_path)
    policies = [int(value) for value in outcome["qualified_policy_seeds"]]
    if policies != [int(value) for value in execution["qualified_policy_seeds"]]:
        raise RuntimeError("E23 measurement policy family differs")
    panel_by_policy = _panel_specs(panel)
    if set(panel_by_policy) != set(policies):
        raise RuntimeError("E23 measurement panel policy support differs")

    artifacts = _artifact_specs(outcome)
    expected_count = len(policies) * 2 * 3
    if len(artifacts) != expected_count:
        raise RuntimeError("E23 measurement artifact family is incomplete")
    remote_integrity = {
        f"seed{row['policy_seed']}:{row['backend']}_{row['variant_id']}": _remote_hashes(row)
        for row in artifacts
    }

    output_dir = _resolve(execution["output_dir"])
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite E23 measurement dumps: {output_dir}")
    output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="aep_e23_measurement_") as temporary_name:
        temporary = Path(temporary_name)
        for row in artifacts:
            policy_seed = int(row["policy_seed"])
            backend = str(row["backend"])
            variant_id = str(row["variant_id"])
            panel_row = panel_by_policy[policy_seed]
            states_path = _resolve(panel_row["measurement_states_path"])
            expected_states_hash = str(panel_row["measurement_states_sha256"])
            if sha256_file(states_path) != expected_states_hash:
                raise RuntimeError(f"E23 measurement panel hash differs: seed {policy_seed}")
            with np.load(states_path, allow_pickle=False) as loaded:
                state_ids = np.asarray(loaded["state_id"], dtype=np.int64)
                observations = np.asarray(loaded["observation"], dtype=np.float64)
            if state_ids.shape != (800,) or observations.shape != (800, 13):
                raise RuntimeError(f"E23 measurement panel shape differs: seed {policy_seed}")

            condition = f"{backend}_{variant_id}"
            predictor = RemoteBatchPredictor(
                _backend_config(f"e23_measure_s{policy_seed}_{condition}", row),
                temporary,
                f"e23_measure_s{policy_seed}_{condition}_{_git_head()[:12]}",
            )
            actions = [predictor(observations, state_ids, 200 + repeat) for repeat in range(2)]
            maximum_difference = float(np.max(np.abs(actions[0] - actions[1])))
            if maximum_difference != 0.0:
                failure = output_dir / f"seed{policy_seed}_{condition}_repeatability_failure.json"
                _write_json(
                    failure,
                    {
                        "policy_seed": policy_seed,
                        "condition": condition,
                        "maximum_absolute_action_difference": maximum_difference,
                    },
                )
                raise RuntimeError(
                    f"E23 measurement repeatability failed: seed {policy_seed}, {condition}"
                )
            cell_dir = output_dir / f"seed{policy_seed}" / condition
            repeat_paths = []
            repeat_hashes = []
            for repeat, values in enumerate(actions):
                path = cell_dir / f"repeat{repeat}.jsonl"
                _write_dump(path, state_ids, values)
                repeat_paths.append(str(path.relative_to(REPO_ROOT)))
                repeat_hashes.append(sha256_file(path))
            records.append(
                {
                    "policy_seed": policy_seed,
                    "backend": backend,
                    "variant_id": variant_id,
                    "measurement_states_path": str(states_path.relative_to(REPO_ROOT)),
                    "measurement_states_sha256": expected_states_hash,
                    "repeat_paths": repeat_paths,
                    "repeat_sha256": repeat_hashes,
                    "maximum_repeat_action_difference": maximum_difference,
                }
            )
            print(
                f"[E23 measurement] completed seed {policy_seed} {condition}",
                file=sys.stderr,
                flush=True,
            )

    manifest = {
        "schema_version": 1,
        "experiment_id": outcome["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "measurement_dumps_complete_no_task_outcomes",
        "git_commit": _git_head(),
        "execution_config_path": str(execution_config_path.relative_to(REPO_ROOT)),
        "execution_config_sha256": sha256_file(execution_config_path),
        "diagnostic_config_path": str(diagnostic_path.relative_to(REPO_ROOT)),
        "diagnostic_config_sha256": sha256_file(diagnostic_path),
        "qualified_policy_seeds": policies,
        "state_count_per_policy": 800,
        "repeat_count": 2,
        "dumps": records,
        "remote_integrity": remote_integrity,
        "task_outcomes_accessed": False,
        "outcome_family_changed": False,
        "next_action": "run only the locked E23 measurement diagnostic",
    }
    manifest_path = output_dir / "e23_measurement_dump_manifest.json"
    _write_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(_resolve(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
