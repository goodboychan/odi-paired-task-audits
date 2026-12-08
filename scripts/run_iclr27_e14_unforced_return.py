#!/usr/bin/env python3
"""Run the prospectively locked E14 unforced online-artifact return audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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

from aep.iclr27.e14 import (  # noqa: E402
    BACKEND_IDS,
    CONDITIONS,
    REWARD_COMPONENTS,
    condition_summary,
    seed_block,
    sha256_file,
    validate_lock,
    validate_runtime_hashes,
)
from scripts.run_online_backend_rollout_sanity import (  # noqa: E402
    RemoteBackendConfig,
    RemoteBatchPredictor,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e14_ant73102_unforced_return_v1.json"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_json(path: Path) -> dict[str, Any]:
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


def _health(env: Any, healthy_range: tuple[float, float]) -> tuple[bool, float]:
    qpos = np.asarray(env.unwrapped.data.qpos, dtype=np.float64)
    qvel = np.asarray(env.unwrapped.data.qvel, dtype=np.float64)
    finite = bool(np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel)))
    z = float(qpos[2]) if finite else math.nan
    margin = min(z - healthy_range[0], healthy_range[1] - z) if finite else -math.inf
    return bool(finite and margin >= 0.0), float(margin)


def _state_ids(condition: str, seeds: np.ndarray, step: int) -> np.ndarray:
    values = []
    for seed in seeds:
        payload = f"e14-unforced:{condition}:{int(seed)}:{step}".encode()
        values.append(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 9_000_000_000)
    return np.asarray(values, dtype=np.int64)


def _fp32_predictor(model: Any) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    def predict(observations: np.ndarray, _state_ids: np.ndarray, _step: int) -> np.ndarray:
        actions, _ = model.predict(np.asarray(observations), deterministic=True)
        return np.asarray(actions, dtype=np.float64)

    return predict


def _rollout_condition(
    *,
    env: Any,
    seeds: list[int],
    condition: str,
    predictor: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    episode_cap: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    healthy_range: tuple[float, float],
    progress_interval: int,
) -> list[dict[str, Any]]:
    count = len(seeds)
    seed_array = np.asarray(seeds, dtype=np.int64)
    observations: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    qvel: list[np.ndarray] = []
    initial_x = np.empty(count, dtype=np.float64)
    for index, seed in enumerate(seeds):
        observation, _ = env.reset(seed=int(seed))
        observations.append(np.asarray(observation, dtype=np.float64))
        qpos.append(np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy())
        qvel.append(np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy())
        initial_x[index] = float(qpos[-1][0])

    current = np.stack(observations)
    active = np.ones(count, dtype=bool)
    returns = np.zeros(count, dtype=np.float64)
    lengths = np.zeros(count, dtype=np.int64)
    native_term = np.zeros(count, dtype=bool)
    nonfinite = np.zeros(count, dtype=bool)
    minimum_margin = np.full(count, np.inf, dtype=np.float64)
    saturated = np.zeros(count, dtype=np.int64)
    action_components = np.zeros(count, dtype=np.int64)
    reward_components = {
        name: np.zeros(count, dtype=np.float64) for name in REWARD_COMPONENTS
    }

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
            saturated[episode_index] += int(np.sum(np.abs(command) >= 0.99))
            action_components[episode_index] += int(command.size)
            try:
                env.unwrapped.set_state(qpos[episode_index], qvel[episode_index])
                next_observation, reward, terminated, truncated, info = env.unwrapped.step(command)
            except Exception:
                nonfinite[episode_index] = True
                active[episode_index] = False
                continue
            next_observation = np.asarray(next_observation, dtype=np.float64)
            reward_value = float(reward)
            component_values = {name: float(info[name]) for name in REWARD_COMPONENTS}
            if (
                next_observation.shape != current[episode_index].shape
                or not np.all(np.isfinite(next_observation))
                or not np.isfinite(reward_value)
                or not all(np.isfinite(value) for value in component_values.values())
            ):
                nonfinite[episode_index] = True
                active[episode_index] = False
                continue
            current[episode_index] = next_observation
            qpos[episode_index] = np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy()
            qvel[episode_index] = np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy()
            returns[episode_index] += reward_value
            for name, value in component_values.items():
                reward_components[name][episode_index] += value
            lengths[episode_index] += 1
            healthy, margin = _health(env, healthy_range)
            minimum_margin[episode_index] = min(minimum_margin[episode_index], margin)
            if not healthy or bool(terminated):
                native_term[episode_index] = True
                active[episode_index] = False
            elif bool(truncated):
                active[episode_index] = False
        if progress_interval > 0 and (step + 1) % progress_interval == 0:
            print(
                f"[E14] {condition}: step {step + 1}/{episode_cap}; "
                f"active={int(np.sum(active))}/{count}",
                file=sys.stderr,
                flush=True,
            )

    rows: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        row: dict[str, Any] = {
            "condition": condition,
            "episode_seed": int(seed),
            "return": float(returns[index]),
            "forward_progress_m": float(qpos[index][0] - initial_x[index]),
            "length": int(lengths[index]),
            "native_health_termination": bool(native_term[index]),
            "nonfinite": bool(nonfinite[index]),
            "minimum_signed_health_margin": float(minimum_margin[index]),
            "saturated_action_components": int(saturated[index]),
            "action_components": int(action_components[index]),
        }
        for name in REWARD_COMPONENTS:
            row[f"{name}_total"] = float(reward_components[name][index])
        row["reward_component_residual"] = float(
            row["return"] - sum(row[f"{name}_total"] for name in REWARD_COMPONENTS)
        )
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(config_path: Path, *, progress_interval: int) -> dict[str, Any]:
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before E14 outcome access")
    config = _load_json(config_path)
    lock_checks = validate_lock(config)
    validate_runtime_hashes(config, repo_root=REPO_ROOT)

    for record in config["fixed_inputs"]:
        path = _resolve(record["path"])
        if not path.is_file() or sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"fixed E14 input differs: {path}")

    remote_hashes: dict[str, dict[str, str]] = {}
    for backend_id in BACKEND_IDS:
        artifact = config["artifacts"][backend_id]
        local_model = _resolve(artifact["local_model_path"])
        if sha256_file(local_model) != str(artifact["model_sha256"]):
            raise RuntimeError(f"local {backend_id} artifact hash differs")
        remote_hashes[backend_id] = _remote_hashes(artifact)

    output_dir = _resolve(config["paths"]["outcome_dir"])
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite E14 outcome directory")

    import gymnasium as gym
    from stable_baselines3 import SAC

    environment = config["environment"]
    env = gym.make(environment["id"], **environment["kwargs"])
    model = SAC.load(str(_resolve(config["policy"]["model_path"])), device="cpu")
    action_low = np.asarray(env.action_space.low, dtype=np.float64).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float64).reshape(-1)
    healthy_range = tuple(float(value) for value in environment["healthy_z_range"])
    evaluation = config["evaluation"]
    seeds = seed_block(evaluation)
    rows: list[dict[str, Any]] = []
    repeatability: dict[str, Any] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="aep_e14_unforced_") as temp:
            temporary = Path(temp)
            rows.extend(
                _rollout_condition(
                    env=env,
                    seeds=seeds,
                    condition="fp32",
                    predictor=_fp32_predictor(model),
                    episode_cap=int(evaluation["episode_cap"]),
                    action_low=action_low,
                    action_high=action_high,
                    healthy_range=healthy_range,
                    progress_interval=progress_interval,
                )
            )
            for backend_id in BACKEND_IDS:
                predictor = RemoteBatchPredictor(
                    _backend_config(backend_id, config["artifacts"][backend_id]),
                    temporary,
                    f"e14_unforced_{backend_id}_{_git_head()[:12]}",
                )
                probe_observations = []
                for seed in seeds[: int(evaluation["repeatability_probe_count"])]:
                    observation, _ = env.reset(seed=int(seed))
                    probe_observations.append(np.asarray(observation, dtype=np.float64))
                probe = np.stack(probe_observations)
                probe_ids = np.arange(probe.shape[0], dtype=np.int64) + 14_000_000
                first = predictor(probe, probe_ids, -2)
                second = predictor(probe, probe_ids, -1)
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
                        action_low=action_low,
                        action_high=action_high,
                        healthy_range=healthy_range,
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
        raise RuntimeError("E14 condition support differs from the locked 320 seeds")
    if any(bool(row["nonfinite"]) for row in rows):
        raise RuntimeError("E14 contains a non-finite episode; report stop without replacement")
    maximum_residual = max(abs(float(row["reward_component_residual"])) for row in rows)
    if maximum_residual > 1.0e-8:
        raise RuntimeError(f"reward decomposition residual is too large: {maximum_residual}")

    output_dir.mkdir(parents=True, exist_ok=False)
    table_path = output_dir / "e14_unforced_return_episode_table.csv"
    _write_csv(table_path, rows)
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "outcome_complete_pending_locked_analysis",
        "experiment_id": config["experiment_id"],
        "git_commit": _git_head(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "lock_checks": lock_checks,
        "remote_hashes": remote_hashes,
        "repeatability": repeatability,
        "conditions": {
            condition: condition_summary(by_condition[condition]) for condition in CONDITIONS
        },
        "maximum_reward_component_residual": maximum_residual,
        "episode_table": str(table_path),
        "episode_table_sha256": sha256_file(table_path),
        "next_action": "run only the prospectively locked E14 analyzer without extension",
    }
    summary_path = output_dir / "e14_unforced_return_outcome_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--progress-interval", type=int, default=100)
    args = parser.parse_args()
    run(_resolve(args.config), progress_interval=args.progress_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
