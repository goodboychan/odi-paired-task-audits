#!/usr/bin/env python3
"""Run the prospectively locked E21 FetchReach artifact-family audit."""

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

from aep.iclr27.e18 import (  # noqa: E402
    seed_block,
    sha256_file,
    validate_hashed_files,
)
from aep.iclr27.e21 import (  # noqa: E402
    CONDITIONS,
    E20_CANDIDATE_IDS,
    REFERENCE_CONDITIONS,
    condition_summary,
    condition_for_candidate,
    validate_outcome_lock,
)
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


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e21_fetchreach_artifact_family_v1.json"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _validate_artifact_manifest(config: Mapping[str, Any]) -> None:
    record = config["artifact_manifest"]
    manifest_path = _resolve(record["path"])
    if sha256_file(manifest_path) != str(record["sha256"]):
        raise RuntimeError("E21 artifact manifest hash differs")
    entries: list[dict[str, str]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        entries.append({"path": relative.strip(), "sha256": digest})
    if int(record["file_count"]) != len(entries):
        raise RuntimeError("E21 artifact manifest file count differs")
    validate_hashed_files(entries, repo_root=REPO_ROOT, label="E21 artifact")


def _e20_artifacts(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    family = config["fixed_family"]
    metrics_path = _resolve(family["candidate_metrics_path"])
    if sha256_file(metrics_path) != str(family["candidate_metrics_sha256"]):
        raise RuntimeError("E21 candidate metrics hash differs")
    rows = {str(row["candidate_id"]): row for row in _read_csv(metrics_path)}
    if set(rows) != set(E20_CANDIDATE_IDS):
        raise RuntimeError("E21 candidate metrics do not contain the fixed 16-artifact family")

    compile_root = _resolve(family["local_compile_root"])
    remote_root = str(family["remote_compile_root"]).rstrip("/")
    specs: dict[str, dict[str, Any]] = {}
    for candidate_id in E20_CANDIDATE_IDS:
        backend, variant = candidate_id.split(".", maxsplit=1)
        host = dict(config["runtime_hosts"][backend])
        if backend == "edgetpu":
            relative = Path(variant) / "edgetpu" / f"{variant}_full_int8_edgetpu.tflite"
        else:
            relative = Path(variant) / "hailo" / f"aep_e20_{variant}.hef"
        local_path = compile_root / relative
        expected_hash = str(rows[candidate_id]["artifact_sha256"])
        if sha256_file(local_path) != expected_hash:
            raise RuntimeError(f"local E21 artifact hash differs: {candidate_id}")
        host.update(
            {
                "source_candidate_id": candidate_id,
                "calibration_rule": variant,
                "local_model_path": str(local_path.relative_to(REPO_ROOT)),
                "model_sha256": expected_hash,
                "remote_model_path": f"{remote_root}/{relative.as_posix()}",
            }
        )
        specs[condition_for_candidate(candidate_id)] = host
    return specs


def _artifact_specs(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    references = {
        condition: dict(config["reference_artifacts"][condition])
        for condition in REFERENCE_CONDITIONS
    }
    specs = {**references, **_e20_artifacts(config)}
    expected = set(CONDITIONS).difference({"fp32"})
    if set(specs) != expected:
        raise RuntimeError("E21 artifact condition set differs from the lock")
    for condition, artifact in specs.items():
        if sha256_file(_resolve(artifact["local_model_path"])) != str(
            artifact["model_sha256"]
        ):
            raise RuntimeError(f"local E21 artifact hash differs: {condition}")
    return specs


def _validate_shard(
    path: Path,
    *,
    condition: str,
    seeds: list[int],
    episode_cap: int,
) -> list[dict[str, str]]:
    rows = _read_csv(path)
    observed_seeds = [int(row["episode_seed"]) for row in rows]
    if [row["condition"] for row in rows] != [condition] * len(seeds):
        raise RuntimeError(f"E21 shard condition differs: {condition}")
    if observed_seeds != seeds:
        raise RuntimeError(f"E21 shard seed support differs: {condition}")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError(f"E21 shard contains non-finite execution: {condition}")
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError(f"E21 shard contains short episode: {condition}")
    if any(abs(float(row["dense_reward_distance_residual"])) > 1.0e-8 for row in rows):
        raise RuntimeError(f"E21 shard fails dense-reward identity: {condition}")
    return rows


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E21 task-outcome access")
    config = _read_json(config_path)
    lock_checks = validate_outcome_lock(config)
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="fixed input")
    validate_hashed_files(config["locked_runtime_files"], repo_root=REPO_ROOT, label="runtime")
    _validate_artifact_manifest(config)

    policy = config["policy"]
    for key, hash_key in (
        ("model_path", "model_sha256"),
        ("normalization_path", "normalization_sha256"),
        ("action_scale_path", "action_scale_sha256"),
    ):
        if sha256_file(_resolve(policy[key])) != str(policy[hash_key]):
            raise RuntimeError(f"fixed E21 policy input differs: {key}")
    normalization = _read_json(_resolve(policy["normalization_path"]))
    if normalization.get("mode") != "identity" or bool(normalization.get("in_graph")):
        raise RuntimeError("E21 requires the locked identity normalization contract")

    artifacts = _artifact_specs(config)
    remote_hashes = {
        condition: _remote_hashes(artifact) for condition, artifact in artifacts.items()
    }

    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    episode_cap = int(evaluation["episode_cap"])
    root = _resolve(config["paths"]["run_root"])
    execution_dir = root / "execution"
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    if outcome_dir.exists():
        raise FileExistsError("refusing to overwrite completed E21 outcome directory")
    execution_dir.mkdir(parents=True, exist_ok=True)
    failure_markers = sorted(execution_dir.glob("*_repeatability_failure.json"))
    if failure_markers:
        raise RuntimeError(f"E21 has a locked repeatability failure: {failure_markers[0]}")
    execution_lock_path = execution_dir / "execution_lock.json"
    execution_lock = {
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "seed_start": int(evaluation["seed_start"]),
        "seed_count": len(seeds),
        "conditions": list(CONDITIONS),
    }
    if execution_lock_path.exists():
        if _read_json(execution_lock_path) != execution_lock:
            raise RuntimeError("existing E21 execution lock differs")
    else:
        _write_json(execution_lock_path, execution_lock)

    model = _load_policy_model(_resolve(policy["model_path"]), str(policy["kind"]))
    environment = config["environment"]
    env = make_fetch_goal_env(str(environment["id"]))
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    if not np.array_equal(action_low, np.asarray(env.action_space.low, dtype=np.float64)):
        raise RuntimeError("locked action lower bounds differ from FetchReach")
    if not np.array_equal(action_high, np.asarray(env.action_space.high, dtype=np.float64)):
        raise RuntimeError("locked action upper bounds differ from FetchReach")

    repeatability: dict[str, Any] = {}
    all_rows: list[dict[str, Any] | dict[str, str]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="aep_e21_fetchreach_") as temp:
            temporary = Path(temp)
            for condition_index, condition in enumerate(CONDITIONS):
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
                    print(f"[E21] reused completed shard: {condition}", file=sys.stderr)
                    continue

                if condition == "fp32":
                    predictor = _fp32_predictor(model)
                else:
                    artifact = artifacts[condition]
                    predictor = RemoteBatchPredictor(
                        _backend_config(condition, artifact),
                        temporary,
                        f"e21_{condition}_{_git_head()[:12]}",
                    )
                    probe_observations = []
                    for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                        observation, _ = env.reset(seed=int(seed))
                        probe_observations.append(np.asarray(observation, dtype=np.float64))
                    probe = np.stack(probe_observations)
                    probe_ids = (
                        np.arange(probe.shape[0], dtype=np.int64)
                        + 21_000_000
                        + condition_index * 100_000
                    )
                    first = predictor(probe, probe_ids, 100)
                    second = predictor(probe, probe_ids, 101)
                    maximum_difference = float(np.max(np.abs(first - second)))
                    repeatability[condition] = {
                        "probe_count": int(probe.shape[0]),
                        "maximum_absolute_action_difference": maximum_difference,
                        "pass": maximum_difference
                        <= float(evaluation["repeatability_max_abs_action_difference"]),
                    }
                    if not repeatability[condition]["pass"]:
                        failure_path = execution_dir / f"{condition}_repeatability_failure.json"
                        _write_json(failure_path, repeatability[condition])
                        raise RuntimeError(f"E21 repeatability gate failed: {condition}")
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
                print(f"[E21] completed shard: {condition}", file=sys.stderr, flush=True)
    finally:
        env.close()

    by_condition = {
        condition: [row for row in all_rows if row["condition"] == condition]
        for condition in CONDITIONS
    }
    if any(len(rows) != len(seeds) for rows in by_condition.values()):
        raise RuntimeError("E21 condition support differs from the lock")
    maximum_initial_mismatch = max(
        abs(
            float(by_condition[condition][index]["initial_goal_distance_m"])
            - float(by_condition["fp32"][index]["initial_goal_distance_m"])
        )
        for condition in CONDITIONS[1:]
        for index in range(len(seeds))
    )
    if maximum_initial_mismatch > 1.0e-12:
        raise RuntimeError("E21 paired initial goal distances differ")

    outcome_dir.mkdir(parents=True, exist_ok=False)
    table_path = outcome_dir / "e21_fetchreach_artifact_family_episode_table.csv"
    normalized_rows = [dict(row) for row in all_rows]
    _write_csv(table_path, normalized_rows)
    maximum_reward_residual = max(
        abs(float(row["dense_reward_distance_residual"])) for row in normalized_rows
    )
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "outcome_complete_pending_locked_analysis",
        "experiment_id": config["experiment_id"],
        "git_commit": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "lock_checks": lock_checks,
        "remote_hashes": remote_hashes,
        "repeatability": repeatability,
        "conditions": {
            condition: condition_summary(by_condition[condition]) for condition in CONDITIONS
        },
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "episode_table": str(table_path.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(table_path),
        "next_action": "run only the locked E21 analyzer without family or seed extension",
    }
    summary_path = outcome_dir / "e21_fetchreach_artifact_family_outcome_summary.json"
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--progress-interval", type=int, default=10)
    args = parser.parse_args()
    run(_resolve(args.config), progress_interval=args.progress_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
