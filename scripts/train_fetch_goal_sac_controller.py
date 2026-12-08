#!/usr/bin/env python3
"""Train a flat-input SB3 SAC controller for Fetch goal-task smoke gates."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.gate0.policy_artifacts import sha256_file  # noqa: E402
from aep.robotics import fetch_goal_distance, make_fetch_goal_env, snapshot_fetch_state  # noqa: E402


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _parse_hidden_dims(value: str) -> tuple[int, ...]:
    dims = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not dims:
        raise ValueError("--hidden-dims must contain at least one dimension")
    return dims


def _infer_task_kind(env_id: str) -> str:
    lower = env_id.lower()
    if "reach" in lower:
        return "reach"
    if "push" in lower:
        return "push"
    if "slide" in lower:
        return "slide"
    return "fetch_goal"


def _action_metrics(actions: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(actions, dtype=np.float32)
    flat = np.abs(arr).reshape(-1)
    metrics: dict[str, Any] = {
        "action_mean": np.mean(arr, axis=0).astype(float).tolist(),
        "action_std": np.std(arr, axis=0).astype(float).tolist(),
        "action_abs_mean": float(np.mean(flat)),
        "action_abs_quantiles": {
            "p50": float(np.quantile(flat, 0.50)),
            "p90": float(np.quantile(flat, 0.90)),
            "p99": float(np.quantile(flat, 0.99)),
            "p999": float(np.quantile(flat, 0.999)),
            "max": float(np.max(flat)),
        },
    }
    if arr.shape[1] >= 4:
        gripper_abs = np.abs(arr[:, 3])
        metrics["gripper_action_abs_quantiles"] = {
            "p50": float(np.quantile(gripper_abs, 0.50)),
            "p90": float(np.quantile(gripper_abs, 0.90)),
            "p99": float(np.quantile(gripper_abs, 0.99)),
            "max": float(np.max(gripper_abs)),
        }
    return metrics


def _evaluate_policy(model: Any, env: Any, *, episodes: int, seed: int) -> dict[str, Any]:
    returns: list[float] = []
    lengths: list[int] = []
    initial_distances: list[float] = []
    final_distances: list[float] = []
    min_distances: list[float] = []
    improvements: list[float] = []
    for episode in range(episodes):
        obs, _info = env.reset(seed=seed + episode)
        raw_obs = env.unwrapped._get_obs()
        initial_distance = fetch_goal_distance(raw_obs)
        distances = [initial_distance]
        total = 0.0
        length = 0
        while True:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _info = env.step(action)
            raw_obs = env.unwrapped._get_obs()
            distances.append(fetch_goal_distance(raw_obs))
            total += float(reward)
            length += 1
            if bool(terminated) or bool(truncated):
                break
        final_distance = float(distances[-1])
        returns.append(total)
        lengths.append(length)
        initial_distances.append(float(initial_distance))
        final_distances.append(final_distance)
        min_distances.append(float(np.min(distances)))
        improvements.append(float(initial_distance - final_distance))
    return {
        "episodes": int(episodes),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "length_mean": float(np.mean(lengths)),
        "initial_goal_distance_mean": float(np.mean(initial_distances)),
        "final_goal_distance_mean": float(np.mean(final_distances)),
        "minimum_goal_distance_mean": float(np.mean(min_distances)),
        "mean_goal_distance_improvement": float(np.mean(improvements)),
        "improved_episode_fraction": float(np.mean(np.asarray(improvements) > 0.0)),
    }


def _gripper_object_distance(observation: dict[str, np.ndarray], task_kind: str) -> float:
    if task_kind == "reach":
        return float("nan")
    gripper = np.asarray(observation["observation"], dtype=np.float64).reshape(-1)[:3]
    achieved = np.asarray(observation["achieved_goal"], dtype=np.float64).reshape(-1)
    if gripper.shape != achieved.shape:
        return float("nan")
    return float(np.linalg.norm(gripper - achieved))


def _collect_probe_panel(
    model: Any,
    env: Any,
    *,
    count: int,
    seed: int,
    task_kind: str,
) -> dict[str, np.ndarray]:
    actor_inputs: list[np.ndarray] = []
    fetch_observations: list[np.ndarray] = []
    achieved_goals: list[np.ndarray] = []
    desired_goals: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    episode_ids: list[int] = []
    timesteps: list[int] = []
    goal_distances: list[float] = []
    gripper_object_distances: list[float] = []
    qpos_rows: list[np.ndarray] = []
    qvel_rows: list[np.ndarray] = []
    goal_rows: list[np.ndarray] = []
    episode = 0
    timestep = 0
    obs, _info = env.reset(seed=seed)
    while len(actor_inputs) < count:
        raw_obs = env.unwrapped._get_obs()
        state = snapshot_fetch_state(env)
        action, _state = model.predict(obs, deterministic=True)
        actor_inputs.append(np.asarray(obs, dtype=np.float32).reshape(-1).copy())
        fetch_observations.append(np.asarray(raw_obs["observation"], dtype=np.float32).copy())
        achieved_goals.append(np.asarray(raw_obs["achieved_goal"], dtype=np.float32).copy())
        desired_goals.append(np.asarray(raw_obs["desired_goal"], dtype=np.float32).copy())
        actions.append(np.asarray(action, dtype=np.float32).reshape(-1).copy())
        episode_ids.append(episode)
        timesteps.append(timestep)
        goal_distances.append(fetch_goal_distance(raw_obs))
        gripper_object_distances.append(_gripper_object_distance(raw_obs, task_kind))
        qpos_rows.append(state["qpos"])
        qvel_rows.append(state["qvel"])
        goal_rows.append(state["goal"])
        obs, _reward, terminated, truncated, _info = env.step(action)
        timestep += 1
        if bool(terminated) or bool(truncated):
            episode += 1
            timestep = 0
            obs, _info = env.reset(seed=seed + episode)
    return {
        "actor_input": np.stack(actor_inputs, axis=0).astype(np.float32),
        "fetch_observation": np.stack(fetch_observations, axis=0).astype(np.float32),
        "achieved_goal": np.stack(achieved_goals, axis=0).astype(np.float32),
        "desired_goal": np.stack(desired_goals, axis=0).astype(np.float32),
        "action": np.stack(actions, axis=0).astype(np.float32),
        "episode_id": np.asarray(episode_ids, dtype=np.int64),
        "t": np.asarray(timesteps, dtype=np.int64),
        "goal_distance": np.asarray(goal_distances, dtype=np.float32),
        "gripper_object_distance": np.asarray(gripper_object_distances, dtype=np.float32),
        "qpos": np.stack(qpos_rows, axis=0).astype(np.float64),
        "qvel": np.stack(qvel_rows, axis=0).astype(np.float64),
        "goal": np.stack(goal_rows, axis=0).astype(np.float64),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-id", default="FetchReachDense-v4")
    parser.add_argument("--controller-id", default="robotics_fetchreach_sac_smoke_seed9400")
    parser.add_argument("--hidden-dims", default="256,256")
    parser.add_argument("--seed", type=int, default=9400)
    parser.add_argument("--panel-seed", type=int, default=9401)
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--probe-state-count", type=int, default=2048)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    import torch
    from stable_baselines3 import SAC

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    env = make_fetch_goal_env(args.env_id)
    try:
        env.reset(seed=args.seed)
        raw_reset_obs = env.unwrapped._get_obs()
        obs_dim = int(env.observation_space.shape[0])
        action_dim = int(env.action_space.shape[0])
        raw_observation_dim = int(np.asarray(raw_reset_obs["observation"]).reshape(-1).shape[0])
        desired_goal_dim = int(np.asarray(raw_reset_obs["desired_goal"]).reshape(-1).shape[0])
        achieved_goal_dim = int(np.asarray(raw_reset_obs["achieved_goal"]).reshape(-1).shape[0])
        hidden_dims = _parse_hidden_dims(args.hidden_dims)
        policy_kwargs = {
            "activation_fn": torch.nn.ReLU,
            "net_arch": list(hidden_dims),
        }
        model = SAC(
            "MlpPolicy",
            env,
            seed=args.seed,
            policy_kwargs=policy_kwargs,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            gamma=args.gamma,
            tau=args.tau,
            train_freq=args.train_freq,
            gradient_steps=args.gradient_steps,
            verbose=args.verbose,
        )
        task_kind = _infer_task_kind(args.env_id)
        model.learn(total_timesteps=args.total_timesteps)

        model_path = output / "sb3_sac_model.zip"
        model.save(str(model_path.with_suffix("")))
        panel = _collect_probe_panel(
            model,
            env,
            count=args.probe_state_count,
            seed=args.panel_seed,
            task_kind=task_kind,
        )
        states_path = output / "states.npz"
        state_count = int(panel["actor_input"].shape[0])
        initial_state_id = np.zeros(state_count, dtype=np.int64)
        current_start = 0
        for idx in range(state_count):
            if (
                idx == 0
                or panel["episode_id"][idx] != panel["episode_id"][idx - 1]
                or panel["t"][idx] != panel["t"][idx - 1] + 1
            ):
                current_start = idx
            initial_state_id[idx] = current_start
        np.savez(
            states_path,
            state_id=np.arange(state_count, dtype=np.int64),
            episode_id=panel["episode_id"],
            t=panel["t"],
            initial_state_id=initial_state_id,
            observation=panel["actor_input"],
            actor_input=panel["actor_input"],
            fetch_observation=panel["fetch_observation"],
            achieved_goal=panel["achieved_goal"],
            desired_goal=panel["desired_goal"],
            sim_state=panel["actor_input"],
            raw_observation=panel["actor_input"],
            pi_fp32=panel["action"],
            goal_distance=panel["goal_distance"],
            gripper_object_distance=panel["gripper_object_distance"],
            qpos=panel["qpos"],
            qvel=panel["qvel"],
            goal=panel["goal"],
            reward_fp32=np.zeros(state_count, dtype=np.float32),
            done_fp32=np.zeros(state_count, dtype=bool),
            env_id=np.asarray(args.env_id),
            task_kind=np.asarray(task_kind),
        )
        evaluation = _evaluate_policy(model, env, episodes=args.eval_episodes, seed=args.seed + 10_000)
        summary = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "controller_role": "robotics_fetch_goal_sac_controller_gate",
            "controller_id": args.controller_id,
            "env_id": args.env_id,
            "task_kind": task_kind,
            "gymnasium_robotics_version": importlib.metadata.version("gymnasium-robotics"),
            "seed": int(args.seed),
            "panel_seed": int(args.panel_seed),
            "total_timesteps": int(args.total_timesteps),
            "library": "stable_baselines3",
            "algorithm": "SAC",
            "hidden_dims": list(hidden_dims),
            "learning_rate": float(args.learning_rate),
            "buffer_size": int(args.buffer_size),
            "learning_starts": int(args.learning_starts),
            "batch_size": int(args.batch_size),
            "gamma": float(args.gamma),
            "tau": float(args.tau),
            "train_freq": int(args.train_freq),
            "gradient_steps": int(args.gradient_steps),
            "obs_dim": obs_dim,
            "actor_input_layout": ["observation", "desired_goal"],
            "raw_observation_dim": raw_observation_dim,
            "desired_goal_dim": desired_goal_dim,
            "achieved_goal_dim": achieved_goal_dim,
            "action_dim": action_dim,
            "action_low": np.asarray(env.action_space.low, dtype=float).tolist(),
            "action_high": np.asarray(env.action_space.high, dtype=float).tolist(),
            "model_path": model_path,
            "model_hash": sha256_file(model_path),
            "states_path": states_path,
            "states_hash": sha256_file(states_path),
            "state_count": state_count,
            "evaluation": evaluation,
            **_action_metrics(panel["action"]),
            "goal_distance_probe": {
                "p50": float(np.quantile(panel["goal_distance"], 0.50)),
                "p90": float(np.quantile(panel["goal_distance"], 0.90)),
                "p99": float(np.quantile(panel["goal_distance"], 0.99)),
                "min": float(np.min(panel["goal_distance"])),
                "max": float(np.max(panel["goal_distance"])),
            },
        }
        summary_path = output / "sac_controller_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        summary["summary_path"] = summary_path
        print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
