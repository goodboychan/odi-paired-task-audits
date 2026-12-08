#!/usr/bin/env python3
"""Run the prospectively locked E17 FetchPush full-episode task audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e17 import (  # noqa: E402
    BACKEND_IDS,
    CONDITIONS,
    condition_summary,
    seed_block,
    sha256_file,
    validate_hashed_files,
    validate_outcome_lock,
)
from aep.robotics import (  # noqa: E402
    fetch_goal_distance,
    flatten_fetch_observation,
    make_fetch_goal_env,
)
from scripts.run_fetch_goal_measured_error_injection import (  # noqa: E402
    _load_policy_model,
    _predict_action,
)
from scripts.run_online_backend_rollout_sanity import (  # noqa: E402
    RemoteBackendConfig,
    RemoteBatchPredictor,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e17_fetchpush_full_episode_v1.json"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _tracked_status() -> str:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _remote_hashes(artifact: Mapping[str, Any]) -> dict[str, str]:
    paths = {
        str(artifact["remote_model_path"]): str(artifact["model_sha256"]),
        str(artifact["remote_runner_path"]): str(artifact["remote_runner_sha256"]),
    }
    command = "sha256sum " + " ".join(shlex.quote(path) for path in paths)
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            str(artifact["host"]),
            command,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    observed = {
        fields[1]: fields[0]
        for line in result.stdout.splitlines()
        if len(fields := line.split()) >= 2
    }
    for path, expected in paths.items():
        if observed.get(path) != expected:
            raise RuntimeError(f"remote integrity mismatch: {path}")
    return observed


def _backend_config(backend_id: str, artifact: Mapping[str, Any]) -> RemoteBackendConfig:
    return RemoteBackendConfig(
        backend_id=backend_id,
        runtime=str(artifact["runtime"]),
        host=str(artifact["host"]),
        remote_repo=str(artifact["remote_repo"]),
        remote_python=str(artifact["remote_python"]),
        remote_model_path=str(artifact["remote_model_path"]),
        remote_work_dir=str(artifact["remote_work_dir"]),
        input_key=str(artifact.get("input_key", "observation")),
        batch_size=int(artifact.get("batch_size", 64)),
        delegate_library=artifact.get("delegate_library"),
        delegate_device=artifact.get("delegate_device"),
        interface=artifact.get("interface"),
    )


def _state_ids(condition: str, seeds: np.ndarray, step: int) -> np.ndarray:
    values = []
    for seed in seeds:
        payload = f"e17-fetchpush:{condition}:{int(seed)}:{step}".encode()
        values.append(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 9_000_000_000)
    return np.asarray(values, dtype=np.int64)


def _fp32_predictor(model: Any) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    def predict(observations: np.ndarray, _state_ids: np.ndarray, _step: int) -> np.ndarray:
        return np.asarray([_predict_action(model, item) for item in observations], dtype=np.float64)

    return predict


def _standardized_backend_predictor(
    predictor: RemoteBatchPredictor,
    *,
    mean: np.ndarray,
    std: np.ndarray,
) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    mean_row = np.asarray(mean, dtype=np.float32).reshape(1, -1)
    std_row = np.asarray(std, dtype=np.float32).reshape(1, -1)

    def predict(observations: np.ndarray, state_ids: np.ndarray, step: int) -> np.ndarray:
        raw = np.asarray(observations, dtype=np.float32)
        return predictor((raw - mean_row) / std_row, state_ids, step)

    return predict


def _rollout_condition(
    *,
    env: Any,
    seeds: list[int],
    condition: str,
    predictor: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    episode_cap: int,
    success_distance: float,
    action_low: np.ndarray,
    action_high: np.ndarray,
    progress_interval: int,
) -> list[dict[str, Any]]:
    count = len(seeds)
    seed_array = np.asarray(seeds, dtype=np.int64)
    observations: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    qvel: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    initial_distance = np.empty(count, dtype=np.float64)
    for index, seed in enumerate(seeds):
        observation, _ = env.reset(seed=int(seed))
        raw = env.unwrapped._get_obs()
        observations.append(np.asarray(observation, dtype=np.float64))
        qpos.append(np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy())
        qvel.append(np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy())
        goals.append(np.asarray(env.unwrapped.goal, dtype=np.float64).copy())
        initial_distance[index] = fetch_goal_distance(raw)

    current = np.stack(observations)
    active = np.ones(count, dtype=bool)
    returns = np.zeros(count, dtype=np.float64)
    lengths = np.zeros(count, dtype=np.int64)
    final_distance = initial_distance.copy()
    minimum_distance = initial_distance.copy()
    distance_sum = np.zeros(count, dtype=np.float64)
    ever_success = initial_distance <= success_distance
    native_termination = np.zeros(count, dtype=bool)
    native_truncation = np.zeros(count, dtype=bool)
    nonfinite = np.zeros(count, dtype=bool)
    saturated = np.zeros(count, dtype=np.int64)
    action_components = np.zeros(count, dtype=np.int64)

    for step in range(episode_cap):
        if not np.any(active):
            break
        active_index = np.flatnonzero(active)
        batch = np.asarray(
            predictor(
                current[active_index],
                _state_ids(condition, seed_array[active_index], step),
                step,
            ),
            dtype=np.float64,
        )
        expected_shape = (active_index.size, action_low.size)
        if batch.shape != expected_shape or not np.all(np.isfinite(batch)):
            raise RuntimeError(
                f"{condition} returned invalid action batch {batch.shape}; expected {expected_shape}"
            )
        commands = np.clip(batch, action_low, action_high)
        for local_index, episode_index in enumerate(active_index):
            command = commands[local_index]
            saturated[episode_index] += int(np.sum(np.abs(command) >= 0.999))
            action_components[episode_index] += int(command.size)
            try:
                env.unwrapped.goal = goals[episode_index].copy()
                env.unwrapped.data.qpos[:] = qpos[episode_index]
                env.unwrapped.data.qvel[:] = qvel[episode_index]
                env.unwrapped._mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)
                raw_next, reward, terminated, truncated, _info = env.unwrapped.step(command)
            except Exception:
                nonfinite[episode_index] = True
                active[episode_index] = False
                continue
            next_observation = np.asarray(
                flatten_fetch_observation(raw_next),
                dtype=np.float64,
            )
            reward_value = float(reward)
            distance = fetch_goal_distance(raw_next)
            if (
                next_observation.shape != current[episode_index].shape
                or not np.all(np.isfinite(next_observation))
                or not np.isfinite(reward_value)
                or not np.isfinite(distance)
            ):
                nonfinite[episode_index] = True
                active[episode_index] = False
                continue
            current[episode_index] = next_observation
            qpos[episode_index] = np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy()
            qvel[episode_index] = np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy()
            goals[episode_index] = np.asarray(env.unwrapped.goal, dtype=np.float64).copy()
            returns[episode_index] += reward_value
            lengths[episode_index] += 1
            final_distance[episode_index] = distance
            minimum_distance[episode_index] = min(minimum_distance[episode_index], distance)
            distance_sum[episode_index] += distance
            ever_success[episode_index] = (
                ever_success[episode_index] or distance <= success_distance
            )
            if bool(terminated):
                native_termination[episode_index] = True
                active[episode_index] = False
            elif bool(truncated):
                native_truncation[episode_index] = True
                active[episode_index] = False
        if progress_interval > 0 and (step + 1) % progress_interval == 0:
            print(
                f"[E17] {condition}: step {step + 1}/{episode_cap}; "
                f"active={int(np.sum(active))}/{count}",
                file=sys.stderr,
                flush=True,
            )

    rows: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        rows.append(
            {
                "condition": condition,
                "episode_seed": int(seed),
                "return": float(returns[index]),
                "length": int(lengths[index]),
                "initial_goal_distance_m": float(initial_distance[index]),
                "final_goal_distance_m": float(final_distance[index]),
                "minimum_goal_distance_m": float(minimum_distance[index]),
                "mean_poststep_goal_distance_m": float(distance_sum[index] / lengths[index])
                if lengths[index] > 0
                else float(initial_distance[index]),
                "dense_reward_distance_residual": float(returns[index] + distance_sum[index]),
                "terminal_success": bool(final_distance[index] <= success_distance),
                "ever_success": bool(ever_success[index]),
                "native_termination": bool(native_termination[index]),
                "native_truncation": bool(native_truncation[index]),
                "nonfinite": bool(nonfinite[index]),
                "saturated_action_components": int(saturated[index]),
                "action_components": int(action_components[index]),
                "action_saturation_fraction": float(saturated[index] / action_components[index])
                if action_components[index] > 0
                else 0.0,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E17 outcome access")
    config = _read_json(config_path)
    lock_checks = validate_outcome_lock(config)
    validate_hashed_files(
        config["fixed_inputs"],
        repo_root=REPO_ROOT,
        label="fixed input",
    )
    validate_hashed_files(
        config["locked_runtime_files"],
        repo_root=REPO_ROOT,
        label="runtime",
    )

    policy = config["policy"]
    for key, hash_key in (
        ("model_path", "model_sha256"),
        ("normalization_path", "normalization_sha256"),
        ("action_scale_path", "action_scale_sha256"),
    ):
        if sha256_file(_resolve(policy[key])) != str(policy[hash_key]):
            raise RuntimeError(f"fixed E17 policy input differs: {key}")

    remote_hashes: dict[str, dict[str, str]] = {}
    for backend_id in BACKEND_IDS:
        artifact = config["artifacts"][backend_id]
        if sha256_file(_resolve(artifact["local_model_path"])) != str(artifact["model_sha256"]):
            raise RuntimeError(f"local {backend_id} artifact hash differs")
        remote_hashes[backend_id] = _remote_hashes(artifact)

    output_dir = _resolve(config["paths"]["outcome_dir"])
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite E17 outcome directory")

    normalization = _read_json(_resolve(policy["normalization_path"]))
    mean = np.asarray(normalization["mean"], dtype=np.float32)
    std = np.asarray(normalization["std"], dtype=np.float32)
    if mean.shape != std.shape or np.any(std <= 0.0):
        raise RuntimeError("invalid fixed E17 standardization")
    model = _load_policy_model(_resolve(policy["model_path"]), str(policy["kind"]))
    environment = config["environment"]
    env = make_fetch_goal_env(str(environment["id"]))
    action_low = np.asarray(environment["action_low"], dtype=np.float64)
    action_high = np.asarray(environment["action_high"], dtype=np.float64)
    if not np.array_equal(action_low, np.asarray(env.action_space.low, dtype=np.float64)):
        raise RuntimeError("locked action lower bounds differ from FetchPush")
    if not np.array_equal(action_high, np.asarray(env.action_space.high, dtype=np.float64)):
        raise RuntimeError("locked action upper bounds differ from FetchPush")

    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    rows: list[dict[str, Any]] = []
    repeatability: dict[str, Any] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="aep_e17_fetchpush_") as temp:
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
            for backend_id in BACKEND_IDS:
                remote = RemoteBatchPredictor(
                    _backend_config(backend_id, config["artifacts"][backend_id]),
                    temporary,
                    f"e17_fetchpush_{backend_id}_{_git_head()[:12]}",
                )
                predictor = _standardized_backend_predictor(remote, mean=mean, std=std)
                probe_observations = []
                for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                    observation, _ = env.reset(seed=int(seed))
                    probe_observations.append(np.asarray(observation, dtype=np.float64))
                probe = np.stack(probe_observations)
                probe_ids = np.arange(probe.shape[0], dtype=np.int64) + 17_000_000
                first = predictor(probe, probe_ids, 100)
                second = predictor(probe, probe_ids, 101)
                maximum_difference = float(np.max(np.abs(first - second)))
                repeatability[backend_id] = {
                    "probe_count": int(probe.shape[0]),
                    "maximum_absolute_action_difference": maximum_difference,
                    "pass": maximum_difference
                    <= float(evaluation["repeatability_max_abs_action_difference"]),
                }
                if not repeatability[backend_id]["pass"]:
                    raise RuntimeError(f"{backend_id} repeatability gate failed")
                rows.extend(
                    _rollout_condition(
                        env=env,
                        seeds=seeds,
                        condition=backend_id,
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
        raise RuntimeError("E17 condition support differs from the locked 512 seeds")
    if any(bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E17 contains a non-finite episode; stop without replacement")
    if any(int(row["length"]) != int(evaluation["episode_cap"]) for row in rows):
        raise RuntimeError("E17 contains an episode shorter than the fixed task horizon")
    maximum_reward_residual = max(abs(float(row["dense_reward_distance_residual"])) for row in rows)
    if maximum_reward_residual > 1.0e-8:
        raise RuntimeError("FetchPush dense return no longer equals negative distance sum")

    output_dir.mkdir(parents=True, exist_ok=False)
    table_path = output_dir / "e17_fetchpush_full_episode_table.csv"
    _write_csv(table_path, rows)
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
        "maximum_dense_reward_distance_residual": maximum_reward_residual,
        "episode_table": str(table_path.relative_to(REPO_ROOT)),
        "episode_table_sha256": sha256_file(table_path),
        "next_action": "run only the prospectively locked E17 analyzer without extension",
    }
    summary_path = output_dir / "e17_fetchpush_outcome_summary.json"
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
