#!/usr/bin/env python3
"""Run the final locked E23 cross-policy FetchReach artifact family."""

from __future__ import annotations

import argparse
import csv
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

from aep.iclr27.e18 import seed_block, sha256_file, validate_hashed_files  # noqa: E402
from aep.iclr27.e23_execution import policy_conditions, validate_outcome_lock  # noqa: E402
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
from scripts.run_online_backend_rollout_sanity import RemoteBatchPredictor  # noqa: E402


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _artifact_specs(config: Mapping[str, Any]) -> dict[tuple[int, str], dict[str, Any]]:
    specs: dict[tuple[int, str], dict[str, Any]] = {}
    for row in config["artifacts"]:
        policy_seed = int(row["policy_seed"])
        condition = f"{row['backend']}_{row['variant_id']}"
        key = (policy_seed, condition)
        if key in specs:
            raise RuntimeError(f"duplicate E23 artifact spec: {key}")
        artifact = dict(row)
        local_path = _resolve(artifact["local_model_path"])
        if sha256_file(local_path) != str(artifact["model_sha256"]):
            raise RuntimeError(f"local E23 artifact hash differs: {key}")
        specs[key] = artifact
    return specs


def _validate_shard(
    path: Path,
    *,
    policy_seed: int,
    condition: str,
    seeds: list[int],
    episode_cap: int,
) -> list[dict[str, str]]:
    rows = _read_csv(path)
    if [int(row["policy_seed"]) for row in rows] != [policy_seed] * len(seeds):
        raise RuntimeError(f"E23 shard policy differs: {policy_seed}, {condition}")
    if [row["condition"] for row in rows] != [condition] * len(seeds):
        raise RuntimeError(f"E23 shard condition differs: {policy_seed}, {condition}")
    if [int(row["episode_seed"]) for row in rows] != seeds:
        raise RuntimeError(f"E23 shard seed support differs: {policy_seed}, {condition}")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError(f"E23 shard contains non-finite execution: {policy_seed}, {condition}")
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError(f"E23 shard contains short episode: {policy_seed}, {condition}")
    if any(abs(float(row["dense_reward_distance_residual"])) > 1.0e-8 for row in rows):
        raise RuntimeError(f"E23 dense-reward identity failed: {policy_seed}, {condition}")
    return rows


def _policy_models(config: Mapping[str, Any]) -> dict[int, Path]:
    models: dict[int, Path] = {}
    for row in config["policies"]:
        seed = int(row["policy_seed"])
        path = _resolve(row["model_path"])
        if sha256_file(path) != str(row["model_sha256"]):
            raise RuntimeError(f"E23 policy model hash differs: seed {seed}")
        models[seed] = path
    return models


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E23 backend outcome access")
    config = _read_json(config_path)
    checks = validate_outcome_lock(config)
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="E23 fixed input")
    inference_path = _resolve(config["inference_config_path"])
    if sha256_file(inference_path) != str(config["inference_config_sha256"]):
        raise RuntimeError("E23 inference config hash differs")
    compile_manifest_path = _resolve(config["compile_manifest_path"])
    if sha256_file(compile_manifest_path) != str(config["compile_manifest_sha256"]):
        raise RuntimeError("E23 compile manifest hash differs")

    policies = _policy_models(config)
    artifacts = _artifact_specs(config)
    remote_hashes = {
        f"seed{policy_seed}:{condition}": _remote_hashes(artifact)
        for (policy_seed, condition), artifact in artifacts.items()
    }
    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    episode_cap = int(evaluation["episode_cap"])
    environment = config["environment"]
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    run_root = _resolve(config["paths"]["run_root"])
    execution_dir = run_root / "execution"
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    if outcome_dir.exists():
        raise FileExistsError(f"refusing to overwrite E23 outcome directory: {outcome_dir}")
    execution_dir.mkdir(parents=True, exist_ok=True)
    failure_markers = sorted(execution_dir.glob("*_repeatability_failure.json"))
    if failure_markers:
        raise RuntimeError(f"E23 has a locked repeatability failure: {failure_markers[0]}")
    execution_lock = {
        "experiment_id": config["experiment_id"],
        "config_sha256": sha256_file(config_path),
        "qualified_policy_seeds": list(config["qualified_policy_seeds"]),
        "seed_start": int(evaluation["seed_start"]),
        "seed_count": len(seeds),
        "conditions_per_policy": list(policy_conditions()),
    }
    execution_lock_path = execution_dir / "execution_lock.json"
    if execution_lock_path.exists():
        if _read_json(execution_lock_path) != execution_lock:
            raise RuntimeError("existing E23 execution lock differs")
    else:
        _write_json(execution_lock_path, execution_lock)

    all_rows: list[dict[str, Any] | dict[str, str]] = []
    repeatability: dict[str, Any] = {}
    maximum_initial_mismatch = 0.0
    with tempfile.TemporaryDirectory(prefix="aep_e23_fetchreach_") as temporary_name:
        temporary = Path(temporary_name)
        for policy_seed in config["qualified_policy_seeds"]:
            policy_seed = int(policy_seed)
            model = _load_policy_model(policies[policy_seed], "sac")
            env = make_fetch_goal_env(str(environment["id"]))
            if not np.array_equal(action_low, np.asarray(env.action_space.low, dtype=np.float64)):
                raise RuntimeError("E23 action lower bounds differ from FetchReach")
            if not np.array_equal(action_high, np.asarray(env.action_space.high, dtype=np.float64)):
                raise RuntimeError("E23 action upper bounds differ from FetchReach")
            policy_rows: dict[str, list[dict[str, Any] | dict[str, str]]] = {}
            try:
                for condition_index, condition in enumerate(policy_conditions()):
                    shard_path = execution_dir / f"seed{policy_seed}_{condition}.csv"
                    repeatability_path = (
                        execution_dir / f"seed{policy_seed}_{condition}_repeatability.json"
                    )
                    if shard_path.exists():
                        shard = _validate_shard(
                            shard_path,
                            policy_seed=policy_seed,
                            condition=condition,
                            seeds=seeds,
                            episode_cap=episode_cap,
                        )
                        policy_rows[condition] = shard
                        all_rows.extend(shard)
                        if condition != "fp32":
                            repeatability[f"seed{policy_seed}:{condition}"] = _read_json(
                                repeatability_path
                            )
                        print(
                            f"[E23] reused seed {policy_seed} {condition}",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue

                    if condition == "fp32":
                        predictor = _fp32_predictor(model)
                    else:
                        artifact = artifacts[(policy_seed, condition)]
                        predictor = RemoteBatchPredictor(
                            _backend_config(f"e23_s{policy_seed}_{condition}", artifact),
                            temporary,
                            f"e23_s{policy_seed}_{condition}_{_git_head()[:12]}",
                        )
                        probe = []
                        for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                            observation, _ = env.reset(seed=int(seed))
                            probe.append(np.asarray(observation, dtype=np.float64))
                        probe_array = np.stack(probe)
                        probe_ids = (
                            np.arange(probe_array.shape[0], dtype=np.int64)
                            + 23_000_000
                            + (policy_seed - 9500) * 100_000
                            + condition_index * 1_000
                        )
                        first = predictor(probe_array, probe_ids, 100)
                        second = predictor(probe_array, probe_ids, 101)
                        maximum_difference = float(np.max(np.abs(first - second)))
                        record = {
                            "probe_count": int(probe_array.shape[0]),
                            "maximum_absolute_action_difference": maximum_difference,
                            "pass": maximum_difference
                            <= float(evaluation["repeatability_max_abs_action_difference"]),
                        }
                        repeatability[f"seed{policy_seed}:{condition}"] = record
                        if not record["pass"]:
                            failure_path = (
                                execution_dir
                                / f"seed{policy_seed}_{condition}_repeatability_failure.json"
                            )
                            _write_json(failure_path, record)
                            raise RuntimeError(
                                f"E23 repeatability failed: seed {policy_seed}, {condition}"
                            )
                        _write_json(repeatability_path, record)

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
                    normalized = [{"policy_seed": policy_seed, **row} for row in rows]
                    _write_csv(shard_path, normalized)
                    _validate_shard(
                        shard_path,
                        policy_seed=policy_seed,
                        condition=condition,
                        seeds=seeds,
                        episode_cap=episode_cap,
                    )
                    policy_rows[condition] = normalized
                    all_rows.extend(normalized)
                    print(
                        f"[E23] completed seed {policy_seed} {condition}",
                        file=sys.stderr,
                        flush=True,
                    )
            finally:
                env.close()

            fp32_rows = policy_rows["fp32"]
            for condition in policy_conditions()[1:]:
                mismatch = max(
                    abs(
                        float(policy_rows[condition][index]["initial_goal_distance_m"])
                        - float(fp32_rows[index]["initial_goal_distance_m"])
                    )
                    for index in range(len(seeds))
                )
                maximum_initial_mismatch = max(maximum_initial_mismatch, mismatch)
    if maximum_initial_mismatch > 1.0e-12:
        raise RuntimeError("E23 paired initial goal distances differ")

    expected_rows = (
        len(config["qualified_policy_seeds"]) * len(policy_conditions()) * len(seeds)
    )
    if len(all_rows) != expected_rows:
        raise RuntimeError(f"E23 outcome row count differs: {len(all_rows)} != {expected_rows}")
    outcome_dir.mkdir(parents=True)
    episode_table = outcome_dir / "e23_fetchreach_policy_artifact_episode_table.csv"
    normalized_rows = [dict(row) for row in all_rows]
    _write_csv(episode_table, normalized_rows)
    maximum_reward_residual = max(
        abs(float(row["dense_reward_distance_residual"])) for row in normalized_rows
    )
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "outcome_complete_pending_locked_analysis",
        "git_commit": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "inference_config_path": str(inference_path.relative_to(REPO_ROOT)),
        "inference_config_sha256": sha256_file(inference_path),
        "compile_manifest_path": str(compile_manifest_path.relative_to(REPO_ROOT)),
        "compile_manifest_sha256": sha256_file(compile_manifest_path),
        "lock_checks": checks,
        "qualified_policy_seeds": list(config["qualified_policy_seeds"]),
        "conditions_per_policy": list(policy_conditions()),
        "paired_seed_start": int(evaluation["seed_start"]),
        "paired_seed_count": len(seeds),
        "row_count": len(normalized_rows),
        "remote_hashes": remote_hashes,
        "repeatability": repeatability,
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "episode_table_path": str(episode_table.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(episode_table),
        "next_action": "run only the locked policy-level E23 analyzer",
    }
    summary_path = outcome_dir / "e23_outcome_summary.json"
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--progress-interval", type=int, default=10)
    args = parser.parse_args()
    run(_resolve(args.config), progress_interval=args.progress_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
