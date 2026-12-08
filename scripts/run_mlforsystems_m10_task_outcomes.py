#!/usr/bin/env python3
"""Run the locked M10 level-ladder FetchReach task outcomes.

Conditions are sharded per (policy, rule, level) and resumable: an existing
shard is revalidated rather than re-executed, so a long device run can be
interrupted and continued without re-opening completed work.
"""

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

from aep.iclr27.e18 import sha256_file, validate_hashed_files  # noqa: E402
from aep.robotics import make_fetch_goal_env  # noqa: E402
from scripts.run_iclr27_e18_fetchreach_full_episode import (  # noqa: E402
    _backend_config,
    _git_head,
    _read_json,
    _remote_hashes,
    _resolve,
    _rollout_condition,
    _tracked_status,
    _write_csv,
)
from scripts.run_online_backend_rollout_sanity import RemoteBatchPredictor  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_b_v1.json"


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean: {value}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _seeds(record: Mapping[str, Any]) -> list[int]:
    start = int(record["seed_start"])
    return list(range(start, start + int(record["seed_count"])))


def _artifact_index(config: Mapping[str, Any]) -> dict[tuple[int, str, str], dict[str, Any]]:
    expected = int(config["evaluation"]["expected_condition_count"])
    index: dict[tuple[int, str, str], dict[str, Any]] = {}
    for row in config["artifacts"]:
        key = (int(row["policy_seed"]), str(row["variant_id"]), str(row["build_spec"]))
        if key in index:
            raise RuntimeError(f"duplicate M10 artifact: {key}")
        path = _resolve(row["local_model_path"])
        if sha256_file(path) != str(row["model_sha256"]):
            raise RuntimeError(f"M10 local artifact hash differs: {key}")
        index[key] = dict(row)
    if len(index) != expected:
        raise RuntimeError(
            f"M10 artifact index is incomplete: {len(index)} != {expected}"
        )
    return index


def _validate_shard(
    path: Path,
    *,
    cohort: str,
    policy_seed: int,
    variant_id: str,
    level: str,
    seeds: list[int],
    episode_cap: int,
) -> list[dict[str, str]]:
    rows = _read_csv(path)
    expected_condition = f"{variant_id}_{level}"
    if [row["cohort"] for row in rows] != [cohort] * len(seeds):
        raise RuntimeError(f"M10 shard cohort differs: {path}")
    if [int(row["policy_seed"]) for row in rows] != [policy_seed] * len(seeds):
        raise RuntimeError(f"M10 shard policy differs: {path}")
    if [row["condition"] for row in rows] != [expected_condition] * len(seeds):
        raise RuntimeError(f"M10 shard condition differs: {path}")
    if [int(row["episode_seed"]) for row in rows] != seeds:
        raise RuntimeError(f"M10 shard reset-seed support differs: {path}")
    if any(_as_bool(row["nonfinite"]) for row in rows):
        raise RuntimeError(f"M10 shard contains non-finite execution: {path}")
    if any(int(row["length"]) != episode_cap for row in rows):
        raise RuntimeError(f"M10 shard contains short execution: {path}")
    if any(abs(float(row["dense_reward_distance_residual"])) > 1e-8 for row in rows):
        raise RuntimeError(f"M10 shard fails dense-reward identity: {path}")
    return rows


def _condition_specs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    evaluation = config["evaluation"]
    specs = [str(value) for value in evaluation["build_specs"]]
    family = evaluation["single_policy_family"]
    conditions = [
        {
            "cohort": "single_policy_eight_rule_family",
            "policy_seed": int(family["policy_seed"]),
            "variant_id": str(variant),
            "level": spec,
            "seeds": _seeds(family),
        }
        for variant in family["variants"]
        for spec in specs
    ]
    expected = int(evaluation["expected_condition_count"])
    if len(conditions) != expected:
        raise RuntimeError(
            f"M10 outcome condition family is incomplete: {len(conditions)} != {expected}"
        )
    return conditions


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before M10 task-outcome access")
    config = _read_json(config_path)
    if config["status"] != "locked_before_m10_task_outcomes":
        raise RuntimeError("M10 Stage-B config is not locked")
    if not bool(config["task_outcomes_authorized"]):
        raise RuntimeError("M10 Stage-B config does not authorize task outcomes")
    if bool(config["outcome_access_disclosure"]["m10_task_outcomes_accessed"]):
        raise RuntimeError("M10 config reports prior M10 outcome access")
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="M10 fixed input")
    validate_hashed_files(
        config["locked_runtime_files"], repo_root=REPO_ROOT, label="M10 runtime"
    )
    for row in config["policies"]:
        if sha256_file(_resolve(row["model_path"])) != str(row["model_sha256"]):
            raise RuntimeError(f"M10 policy hash differs: seed {row['policy_seed']}")

    artifacts = _artifact_index(config)
    specs = _condition_specs(config)
    remote_integrity = {
        f"seed{spec['policy_seed']}:{spec['variant_id']}:{spec['level']}": _remote_hashes(
            artifacts[(spec["policy_seed"], spec["variant_id"], spec["level"])]
        )
        for spec in specs
    }
    environment = config["environment"]
    episode_cap = int(environment["episode_cap"])
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    evaluation = config["evaluation"]
    run_root = _resolve(config["paths"]["run_root"])
    execution_dir = run_root / "execution"
    outcome_dir = _resolve(config["paths"]["outcome_dir"])
    if outcome_dir.exists():
        raise FileExistsError(f"refusing to overwrite M10 outcomes: {outcome_dir}")
    execution_dir.mkdir(parents=True, exist_ok=True)
    if sorted(execution_dir.glob("*_repeatability_failure.json")):
        raise RuntimeError("M10 execution contains a prior repeatability failure")
    execution_lock = {
        "experiment_id": config["experiment_id"],
        "config_sha256": sha256_file(config_path),
        "condition_count": len(specs),
        "conditions": [
            {
                "cohort": spec["cohort"],
                "policy_seed": spec["policy_seed"],
                "variant_id": spec["variant_id"],
                "level": spec["level"],
                "seed_start": spec["seeds"][0],
                "seed_count": len(spec["seeds"]),
            }
            for spec in specs
        ],
    }
    execution_lock_path = execution_dir / "execution_lock.json"
    if execution_lock_path.exists():
        if _read_json(execution_lock_path) != execution_lock:
            raise RuntimeError("existing M10 execution lock differs")
    else:
        _write_json(execution_lock_path, execution_lock)

    all_rows: list[dict[str, Any] | dict[str, str]] = []
    repeatability: dict[str, Any] = {}
    initial_by_group: dict[tuple[str, int], np.ndarray] = {}
    maximum_initial_mismatch = 0.0
    with tempfile.TemporaryDirectory(prefix="aep_m10_task_") as temporary_name:
        temporary = Path(temporary_name)
        for condition_index, spec in enumerate(specs):
            cohort = str(spec["cohort"])
            policy_seed = int(spec["policy_seed"])
            variant = str(spec["variant_id"])
            level = str(spec["level"])
            seeds = [int(value) for value in spec["seeds"]]
            condition = f"{variant}_{level}"
            stem = f"seed{policy_seed}_{variant}_{level}"
            shard_path = execution_dir / f"{stem}.csv"
            repeatability_path = execution_dir / f"{stem}_repeatability.json"
            if shard_path.exists():
                rows = _validate_shard(
                    shard_path,
                    cohort=cohort,
                    policy_seed=policy_seed,
                    variant_id=variant,
                    level=level,
                    seeds=seeds,
                    episode_cap=episode_cap,
                )
                repeatability[stem] = _read_json(repeatability_path)
                print(
                    f"[M10 task] reused {condition_index + 1}/{len(specs)} {stem}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                env = make_fetch_goal_env(str(environment["id"]))
                try:
                    if not np.array_equal(
                        action_low, np.asarray(env.action_space.low, dtype=np.float64)
                    ) or not np.array_equal(
                        action_high, np.asarray(env.action_space.high, dtype=np.float64)
                    ):
                        raise RuntimeError("M10 action bounds differ from FetchReach")
                    artifact = artifacts[(policy_seed, variant, level)]
                    predictor = RemoteBatchPredictor(
                        _backend_config(f"m10_{stem}", artifact),
                        temporary,
                        f"m10_{stem}_{_git_head()[:12]}",
                    )
                    probes = []
                    for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                        observation, _ = env.reset(seed=seed)
                        probes.append(np.asarray(observation, dtype=np.float64))
                    probe = np.stack(probes)
                    probe_ids = (
                        np.arange(probe.shape[0], dtype=np.int64)
                        + 80_000_000
                        + condition_index * 100_000
                    )
                    first = predictor(probe, probe_ids, 100)
                    second = predictor(probe, probe_ids, 101)
                    maximum_difference = float(np.max(np.abs(first - second)))
                    record = {
                        "probe_count": int(probe.shape[0]),
                        "maximum_absolute_action_difference": maximum_difference,
                        "pass": maximum_difference
                        <= float(evaluation["repeatability_max_abs_action_difference"]),
                    }
                    repeatability[stem] = record
                    if not record["pass"]:
                        _write_json(
                            execution_dir / f"{stem}_repeatability_failure.json", record
                        )
                        raise RuntimeError(f"M10 repeatability failed: {stem}")
                    _write_json(repeatability_path, record)
                    rollout_rows = _rollout_condition(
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
                finally:
                    env.close()
                normalized = [
                    {
                        "cohort": cohort,
                        "policy_seed": policy_seed,
                        "variant_id": variant,
                        "build_spec": level,
                        **row,
                    }
                    for row in rollout_rows
                ]
                _write_csv(shard_path, normalized)
                rows = _validate_shard(
                    shard_path,
                    cohort=cohort,
                    policy_seed=policy_seed,
                    variant_id=variant,
                    level=level,
                    seeds=seeds,
                    episode_cap=episode_cap,
                )
                print(
                    f"[M10 task] completed {condition_index + 1}/{len(specs)} {stem}",
                    file=sys.stderr,
                    flush=True,
                )
            initial = np.asarray(
                [float(row["initial_goal_distance_m"]) for row in rows], dtype=np.float64
            )
            group = (cohort, policy_seed)
            if group not in initial_by_group:
                initial_by_group[group] = initial
            else:
                maximum_initial_mismatch = max(
                    maximum_initial_mismatch,
                    float(np.max(np.abs(initial - initial_by_group[group]))),
                )
            all_rows.extend(rows)

    if maximum_initial_mismatch > 1e-12:
        raise RuntimeError("M10 paired initial states differ")
    expected_rows = int(config["evaluation"]["expected_episode_count"])
    if len(all_rows) != expected_rows:
        raise RuntimeError(f"M10 outcome row count differs: {len(all_rows)} != {expected_rows}")
    outcome_dir.mkdir(parents=True)
    episode_table = outcome_dir / "m10_calibration_budget_episode_table.csv"
    normalized_rows = [dict(row) for row in all_rows]
    _write_csv(episode_table, normalized_rows)
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "outcome_complete_pending_locked_analysis",
        "git_commit": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "condition_count": len(specs),
        "row_count": len(normalized_rows),
        "remote_integrity": remote_integrity,
        "repeatability": repeatability,
        "maximum_initial_goal_distance_mismatch": maximum_initial_mismatch,
        "maximum_dense_reward_distance_residual": max(
            abs(float(row["dense_reward_distance_residual"])) for row in normalized_rows
        ),
        "episode_table_path": str(episode_table.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(episode_table),
        "next_action": "run only the locked M10 analyzer",
    }
    summary_path = outcome_dir / "m10_task_outcome_summary.json"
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
