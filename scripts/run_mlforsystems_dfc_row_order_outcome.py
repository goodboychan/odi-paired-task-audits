#!/usr/bin/env python3
"""Run the prospectively locked ML for Systems DFC row-order task audit."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import seed_block, sha256_file  # noqa: E402
from aep.mlforsystems.dfc_row_order import analyze_outcomes  # noqa: E402
from aep.robotics import make_fetch_goal_env  # noqa: E402
from scripts.run_fetch_goal_measured_error_injection import _load_policy_model  # noqa: E402
from scripts.run_iclr27_e18_fetchreach_full_episode import (  # noqa: E402
    _backend_config,
    _fp32_predictor,
    _git_head,
    _read_json,
    _remote_hashes,
    _resolve,
    _rollout_condition,
    _tracked_status,
    _write_csv,
)
from scripts.run_iclr27_e21_fetchreach_artifact_family import (  # noqa: E402
    _validate_shard,
    _write_json,
)
from scripts.run_online_backend_rollout_sanity import RemoteBatchPredictor  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m2_dfc_row_order_v1.json"


def _validate_lock(config: Mapping[str, Any]) -> None:
    if not bool(config["scope"]["task_outcomes_authorized"]):
        raise ValueError("row-order config does not authorize task outcomes")
    if bool(config["outcome_access_disclosure"]["fresh_m2_outcomes_accessed"]):
        raise ValueError("row-order lock says fresh outcomes were already accessed")
    for record in config["locked_evidence"]:
        path = _resolve(record["path"])
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            raise ValueError(f"locked evidence differs: {record['path']}")
    runner = config["locked_local_runner"]
    runner_path = _resolve(runner["path"])
    if sha256_file(runner_path) != runner["sha256"]:
        raise ValueError("row-order runner differs from the lock")


def _validate_artifacts(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    artifacts = {str(key): dict(value) for key, value in config["artifacts"].items()}
    expected = set(config["evaluation"]["condition_order"]).difference({"fp32"})
    if set(artifacts) != expected:
        raise ValueError("row-order artifact set differs from the condition lock")
    for condition, artifact in artifacts.items():
        for path_key, hash_key in (
            ("local_model_path", "model_sha256"),
            ("calibration_path", "calibration_sha256"),
        ):
            path = _resolve(artifact[path_key])
            if not path.is_file() or sha256_file(path) != artifact[hash_key]:
                raise ValueError(f"local row-order input differs: {condition}/{path_key}")
    return artifacts


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before row-order outcome access")
    config = _read_json(config_path)
    _validate_lock(config)
    artifacts = _validate_artifacts(config)

    policy = config["policy"]
    for path_key, hash_key in (
        ("model_path", "model_sha256"),
        ("normalization_path", "normalization_sha256"),
        ("action_scale_path", "action_scale_sha256"),
    ):
        path = _resolve(policy[path_key])
        if sha256_file(path) != policy[hash_key]:
            raise ValueError(f"fixed policy input differs: {path_key}")
    remote_hashes = {
        condition: _remote_hashes(artifact) for condition, artifact in artifacts.items()
    }

    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    episode_cap = int(evaluation["episode_cap"])
    run_root = _resolve(config["paths"]["run_root"])
    execution_dir = run_root / "execution"
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    if outcome_dir.exists():
        raise FileExistsError(f"refusing to overwrite row-order outcomes: {outcome_dir}")
    execution_dir.mkdir(parents=True, exist_ok=True)

    execution_lock = {
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "git_commit": _git_head(),
        "seed_start": int(evaluation["seed_start"]),
        "seed_count": len(seeds),
        "condition_order": list(evaluation["condition_order"]),
    }
    execution_lock_path = execution_dir / "execution_lock.json"
    if execution_lock_path.exists():
        if _read_json(execution_lock_path) != execution_lock:
            raise RuntimeError("existing row-order execution lock differs")
    else:
        _write_json(execution_lock_path, execution_lock)

    model = _load_policy_model(_resolve(policy["model_path"]), str(policy["kind"]))
    environment = config["environment"]
    env = make_fetch_goal_env(str(environment["id"]))
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    all_rows: list[dict[str, Any] | dict[str, str]] = []
    repeatability: dict[str, Any] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="aep_mlfs_m2_outcome_") as temporary:
            temp = Path(temporary)
            for condition_index, condition_value in enumerate(evaluation["condition_order"]):
                condition = str(condition_value)
                shard_path = execution_dir / f"{condition}.csv"
                repeatability_path = execution_dir / f"{condition}_repeatability.json"
                if shard_path.exists():
                    shard = _validate_shard(
                        shard_path,
                        condition=condition,
                        seeds=seeds,
                        episode_cap=episode_cap,
                    )
                    all_rows.extend(shard)
                    if condition != "fp32":
                        repeatability[condition] = _read_json(repeatability_path)
                    print(f"[MLFS-M2] reused shard: {condition}", file=sys.stderr)
                    continue

                if condition == "fp32":
                    predictor = _fp32_predictor(model)
                else:
                    artifact = artifacts[condition]
                    predictor = RemoteBatchPredictor(
                        _backend_config(condition, artifact),
                        temp,
                        f"mlfs_m2_outcome_{condition}_{_git_head()[:12]}",
                    )
                    probes = []
                    for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                        observation, _ = env.reset(seed=int(seed))
                        probes.append(np.asarray(observation, dtype=np.float64))
                    probe = np.stack(probes)
                    probe_ids = (
                        np.arange(probe.shape[0], dtype=np.int64)
                        + 32_000_000
                        + condition_index * 100_000
                    )
                    first = predictor(probe, probe_ids, 700)
                    second = predictor(probe, probe_ids, 701)
                    maximum_difference = float(np.max(np.abs(first - second)))
                    repeatability[condition] = {
                        "probe_count": int(probe.shape[0]),
                        "maximum_absolute_action_difference": maximum_difference,
                        "pass": maximum_difference
                        <= float(evaluation["repeatability_max_abs_action_difference"]),
                    }
                    if not repeatability[condition]["pass"]:
                        _write_json(
                            execution_dir / f"{condition}_repeatability_failure.json",
                            repeatability[condition],
                        )
                        raise RuntimeError(f"row-order repeatability failed: {condition}")
                    _write_json(repeatability_path, repeatability[condition])

                rows = _rollout_condition(
                    env=env,
                    seeds=seeds,
                    condition=condition,
                    predictor=predictor,
                    episode_cap=episode_cap,
                    success_distance=float(environment["success_distance_m"]),
                    action_low=action_low,
                    action_high=action_high,
                    progress_interval=progress_interval,
                )
                _write_csv(shard_path, rows)
                _validate_shard(
                    shard_path,
                    condition=condition,
                    seeds=seeds,
                    episode_cap=episode_cap,
                )
                all_rows.extend(rows)
                print(f"[MLFS-M2] completed shard: {condition}", file=sys.stderr, flush=True)
    finally:
        env.close()

    decision, condition_rows = analyze_outcomes(all_rows, config)
    outcome_dir.mkdir(parents=True)
    episode_path = outcome_dir / "m2_dfc_row_order_episode_table.csv"
    condition_path = outcome_dir / "m2_dfc_row_order_condition_summary.csv"
    decision_path = outcome_dir / "m2_dfc_row_order_decision.json"
    _write_csv(episode_path, list(all_rows))
    _write_csv(condition_path, condition_rows)
    _write_json(decision_path, decision)
    result = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "stage": "fresh_dfc_row_order_task_outcome",
        "git_commit": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "remote_hashes": remote_hashes,
        "repeatability": repeatability,
        "episode_table_path": str(episode_path.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(episode_path),
        "condition_summary_path": str(condition_path.relative_to(REPO_ROOT)),
        "condition_summary_sha256": sha256_file(condition_path),
        "decision_path": str(decision_path.relative_to(REPO_ROOT)),
        "decision_sha256": sha256_file(decision_path),
        "primary_pass": decision["primary_pass"],
        "interpretation": decision["interpretation"],
    }
    result_path = outcome_dir / "m2_dfc_row_order_result_manifest.json"
    _write_json(result_path, result)
    result["result_path"] = str(result_path.relative_to(REPO_ROOT))
    result["result_sha256"] = sha256_file(result_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--progress-interval", type=int, default=128)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    result = run(config_path.resolve(), progress_interval=args.progress_interval)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
