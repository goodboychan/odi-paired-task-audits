#!/usr/bin/env python3
"""Run the locked E20 scalar-matched FetchReach artifact-pair audit."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import (  # noqa: E402
    condition_summary,
    seed_block,
    sha256_file,
    validate_hashed_files,
)
from aep.iclr27.e20_outcome import (  # noqa: E402
    CANDIDATE_IDS,
    CONDITIONS,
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
from scripts.run_online_backend_rollout_sanity import (  # noqa: E402
    RemoteBatchPredictor,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e20_fetchreach_scalar_matched_outcome_v1.json"


def _validate_precheck(config: dict[str, Any]) -> dict[str, Any]:
    record = config["outcome_blind_precheck"]
    summary_path = _resolve(record["summary_path"])
    if sha256_file(summary_path) != str(record["summary_sha256"]):
        raise RuntimeError("E20 outcome-blind precheck summary hash differs")
    summary = _read_json(summary_path)
    selected = summary.get("selected_pair")
    if not isinstance(selected, dict):
        raise RuntimeError("E20 precheck does not contain a selected pair")
    expected = {
        "candidate_a": record["selected_candidate_a"],
        "candidate_b": record["selected_candidate_b"],
        "selection_tier": "same_runtime",
        "eligible_for_e20_outcome_lock": True,
    }
    for key, value in expected.items():
        if selected.get(key) != value:
            raise RuntimeError(f"E20 selected-pair field differs: {key}")
    if summary.get("outcome_files_read") != []:
        raise RuntimeError("E20 precheck reports task-outcome access")
    return summary


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E20 task-outcome access")
    config = _read_json(config_path)
    lock_checks = validate_outcome_lock(config)
    validate_hashed_files(config["fixed_inputs"], repo_root=REPO_ROOT, label="fixed input")
    validate_hashed_files(config["locked_runtime_files"], repo_root=REPO_ROOT, label="runtime")
    precheck_summary = _validate_precheck(config)

    policy = config["policy"]
    for key, hash_key in (
        ("model_path", "model_sha256"),
        ("normalization_path", "normalization_sha256"),
        ("action_scale_path", "action_scale_sha256"),
    ):
        if sha256_file(_resolve(policy[key])) != str(policy[hash_key]):
            raise RuntimeError(f"fixed E20 policy input differs: {key}")
    normalization = _read_json(_resolve(policy["normalization_path"]))
    if normalization.get("mode") != "identity" or bool(normalization.get("in_graph")):
        raise RuntimeError("E20 requires the locked identity external normalization contract")

    remote_hashes: dict[str, dict[str, str]] = {}
    for candidate_id in CANDIDATE_IDS:
        artifact = config["artifacts"][candidate_id]
        if sha256_file(_resolve(artifact["local_model_path"])) != str(artifact["model_sha256"]):
            raise RuntimeError(f"local {candidate_id} artifact hash differs")
        remote_hashes[candidate_id] = _remote_hashes(artifact)

    output_dir = _resolve(config["paths"]["outcome_dir"])
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite E20 outcome directory")

    model = _load_policy_model(_resolve(policy["model_path"]), str(policy["kind"]))
    environment = config["environment"]
    env = make_fetch_goal_env(str(environment["id"]))
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    if not np.array_equal(action_low, np.asarray(env.action_space.low, dtype=np.float64)):
        raise RuntimeError("locked action lower bounds differ from FetchReach")
    if not np.array_equal(action_high, np.asarray(env.action_space.high, dtype=np.float64)):
        raise RuntimeError("locked action upper bounds differ from FetchReach")

    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    rows: list[dict[str, Any]] = []
    repeatability: dict[str, Any] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="aep_e20_fetchreach_") as temp:
            temporary = Path(temp)
            rows.extend(
                _rollout_condition(
                    env=env,
                    seeds=seeds,
                    condition="fp32",
                    predictor=_fp32_predictor(model),
                    episode_cap=int(evaluation["episode_cap"]),
                    success_distance=float(environment["success_distance_m"]),
                    action_low=action_low,
                    action_high=action_high,
                    progress_interval=progress_interval,
                )
            )
            for candidate_index, candidate_id in enumerate(CANDIDATE_IDS):
                predictor = RemoteBatchPredictor(
                    _backend_config(candidate_id, config["artifacts"][candidate_id]),
                    temporary,
                    f"e20_fetchreach_{candidate_id}_{_git_head()[:12]}",
                )
                probe_observations = []
                for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                    observation, _ = env.reset(seed=int(seed))
                    probe_observations.append(np.asarray(observation, dtype=np.float64))
                probe = np.stack(probe_observations)
                probe_ids = (
                    np.arange(probe.shape[0], dtype=np.int64)
                    + 20_000_000
                    + candidate_index * 100_000
                )
                first = predictor(probe, probe_ids, 100)
                second = predictor(probe, probe_ids, 101)
                maximum_difference = float(np.max(np.abs(first - second)))
                repeatability[candidate_id] = {
                    "probe_count": int(probe.shape[0]),
                    "maximum_absolute_action_difference": maximum_difference,
                    "pass": maximum_difference
                    <= float(evaluation["repeatability_max_abs_action_difference"]),
                }
                if not repeatability[candidate_id]["pass"]:
                    raise RuntimeError(f"{candidate_id} online repeatability gate failed")
                rows.extend(
                    _rollout_condition(
                        env=env,
                        seeds=seeds,
                        condition=candidate_id,
                        predictor=predictor,
                        episode_cap=int(evaluation["episode_cap"]),
                        success_distance=float(environment["success_distance_m"]),
                        action_low=action_low,
                        action_high=action_high,
                        progress_interval=progress_interval,
                    )
                )
    finally:
        env.close()

    by_condition = {
        condition: [row for row in rows if row["condition"] == condition]
        for condition in CONDITIONS
    }
    if any(len(items) != len(seeds) for items in by_condition.values()):
        raise RuntimeError("E20 condition support differs from the locked 512 seeds")
    if any(bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E20 contains a non-finite episode; stop without replacement")
    if any(int(row["length"]) != int(evaluation["episode_cap"]) for row in rows):
        raise RuntimeError("E20 contains an episode shorter than the fixed task horizon")
    maximum_reward_residual = max(abs(float(row["dense_reward_distance_residual"])) for row in rows)
    if maximum_reward_residual > 1.0e-8:
        raise RuntimeError("FetchReach dense return no longer equals negative distance sum")

    output_dir.mkdir(parents=True, exist_ok=False)
    table_path = output_dir / "e20_fetchreach_scalar_matched_episode_table.csv"
    _write_csv(table_path, rows)
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "outcome_complete_pending_locked_analysis",
        "experiment_id": config["experiment_id"],
        "git_commit": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "lock_checks": lock_checks,
        "precheck_summary_sha256": sha256_file(
            _resolve(config["outcome_blind_precheck"]["summary_path"])
        ),
        "selected_pair": precheck_summary["selected_pair"],
        "remote_hashes": remote_hashes,
        "repeatability": repeatability,
        "conditions": {
            condition: condition_summary(by_condition[condition]) for condition in CONDITIONS
        },
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "episode_table": str(table_path.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(table_path),
        "next_action": "run only the locked E20 analyzer without extension",
    }
    summary_path = output_dir / "e20_fetchreach_scalar_matched_outcome_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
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
