#!/usr/bin/env python3
"""Train an SB3 SAC MuJoCo controller for cheap controller-quality gates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.gate0 import check_mujoco_actor_dependencies  # noqa: E402
from aep.gate0.policy_artifacts import _write_json, sha256_file  # noqa: E402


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


def _parse_ent_coef(value: str) -> str | float:
    if value in {"auto", "auto_1.0"}:
        return value
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError("--ent-coef must be finite and non-negative, auto, or auto_1.0")
    return parsed


def _parse_env_kwargs(items: list[str]) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--env-kwarg must be KEY=VALUE, got {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("--env-kwarg key must not be empty")
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            lowered = raw_value.lower()
            if lowered == "true":
                value = True
            elif lowered == "false":
                value = False
            elif lowered == "null":
                value = None
            else:
                value = raw_value
        parsed[key] = value
    return parsed


def _action_metrics(actions: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(actions, dtype=np.float32)
    flat = np.abs(arr).reshape(-1)
    return {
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


def _evaluate_policy(model: Any, env: Any, *, episodes: int, seed: int) -> dict[str, Any]:
    returns = []
    lengths = []
    for episode in range(episodes):
        obs, _info = env.reset(seed=seed + episode)
        total = 0.0
        length = 0
        while True:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _info = env.step(action)
            total += float(reward)
            length += 1
            if bool(terminated) or bool(truncated):
                break
        returns.append(total)
        lengths.append(length)
    return {
        "episodes": int(episodes),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "length_mean": float(np.mean(lengths)),
    }


def _collect_observation_panel(
    model: Any, env: Any, *, count: int, seed: int
) -> dict[str, np.ndarray]:
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    episode_ids: list[int] = []
    timesteps: list[int] = []
    initial_indices: list[int] = []
    episode = 0
    timestep = 0
    episode_start_index = 0
    obs, _info = env.reset(seed=seed)
    while len(observations) < count:
        current_index = len(observations)
        action, _state = model.predict(obs, deterministic=True)
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(np.asarray(action, dtype=np.float32).reshape(-1).copy())
        episode_ids.append(episode)
        timesteps.append(timestep)
        initial_indices.append(episode_start_index)
        obs, _reward, terminated, truncated, _info = env.step(action)
        timestep += 1
        if bool(terminated) or bool(truncated):
            episode += 1
            timestep = 0
            episode_start_index = current_index + 1
            obs, _info = env.reset(seed=seed + episode)
    return {
        "observation": np.stack(observations, axis=0).astype(np.float32),
        "action": np.stack(actions, axis=0).astype(np.float32),
        "episode_id": np.asarray(episode_ids, dtype=np.int64),
        "t": np.asarray(timesteps, dtype=np.int64),
        "initial_state_id": np.asarray(initial_indices, dtype=np.int64),
    }


def _describe_sac_export_contract(model: Any) -> dict[str, Any]:
    actor = getattr(model.policy, "actor", None)
    modules = []
    if actor is not None:
        for name, module in actor.named_modules():
            if name:
                modules.append({"name": name, "type": module.__class__.__name__})
    return {
        "status": "blocked_for_current_gate0_export",
        "reason": (
            "SB3 SAC deterministic actions are tanh-squashed and scaled to the "
            "environment action box. The current AEP backend export contract is "
            "Gemm/ReLU with raw linear output and external clipping."
        ),
        "suggested_next_export_work": (
            "Add an explicit tanh-plus-action-scale ONNX contract and verify "
            "EdgeTPU/Hailo/TensorRT compiler support before silicon Gate 0."
        ),
        "actor_module_count": len(modules),
        "actor_modules_head": modules[:40],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-id", default="Ant-v5")
    parser.add_argument("--env-kwarg", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--controller-id", default="mujoco_ant_sac_controller")
    parser.add_argument("--obs-dim", type=int, default=None)
    parser.add_argument("--action-dim", type=int, default=None)
    parser.add_argument("--hidden-dims", default="256,256")
    parser.add_argument("--seed", type=int, default=8600)
    parser.add_argument("--panel-seed", type=int, default=8601)
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--ent-coef", default="auto")
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--gate-state-count", type=int, default=2048)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--progress-bar", action="store_true")
    args = parser.parse_args()

    if args.gate_state_count < 0:
        raise ValueError("--gate-state-count must be non-negative")
    if args.eval_episodes < 0:
        raise ValueError("--eval-episodes must be non-negative")
    if args.output_dir.exists():
        if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite existing output: {args.output_dir}")

    deps = check_mujoco_actor_dependencies()
    if deps["missing"]:
        print(json.dumps(deps, indent=2, sort_keys=True))
        return 2

    import gymnasium as gym
    import torch
    from stable_baselines3 import SAC

    env_kwargs = _parse_env_kwargs(args.env_kwarg)
    env = gym.make(args.env_id, **env_kwargs)
    try:
        obs_shape = getattr(env.observation_space, "shape", None)
        action_shape = getattr(env.action_space, "shape", None)
        if obs_shape is None or len(obs_shape) != 1:
            raise ValueError(f"{args.env_id} observation space must be a flat Box")
        if action_shape is None or len(action_shape) != 1:
            raise ValueError(f"{args.env_id} action space must be a flat Box")
        obs_dim = int(obs_shape[0])
        action_dim = int(action_shape[0])
        if args.obs_dim is not None and args.obs_dim != obs_dim:
            raise ValueError(f"env obs_dim={obs_dim} does not match --obs-dim={args.obs_dim}")
        if args.action_dim is not None and args.action_dim != action_dim:
            raise ValueError(
                f"env action_dim={action_dim} does not match --action-dim={args.action_dim}"
            )

        hidden_dims = _parse_hidden_dims(args.hidden_dims)
        ent_coef = _parse_ent_coef(args.ent_coef)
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
            ent_coef=ent_coef,
            train_freq=args.train_freq,
            gradient_steps=args.gradient_steps,
            device=args.device,
            verbose=args.verbose,
        )
        model.learn(total_timesteps=args.total_timesteps, progress_bar=args.progress_bar)

        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        model_path = output / "sb3_sac_model.zip"
        model.save(str(model_path.with_suffix("")))
        panel = None
        states_path = None
        state_count = 0
        if args.gate_state_count > 0:
            panel = _collect_observation_panel(
                model,
                env,
                count=args.gate_state_count,
                seed=args.panel_seed,
            )
            states_path = output / "states.npz"
            state_count = panel["observation"].shape[0]
            np.savez(
                states_path,
                state_id=np.arange(state_count, dtype=np.int64),
                episode_id=panel["episode_id"],
                t=panel["t"],
                initial_state_id=panel["initial_state_id"],
                observation=panel["observation"],
                actor_input=panel["observation"],
                sim_state=panel["observation"],
                raw_observation=panel["observation"],
                pi_fp32=panel["action"],
                reward_fp32=np.zeros(state_count, dtype=np.float32),
                done_fp32=np.zeros(state_count, dtype=bool),
            )
        evaluation = None
        if args.eval_episodes > 0:
            evaluation = _evaluate_policy(
                model,
                env,
                episodes=args.eval_episodes,
                seed=args.panel_seed + 10_000,
            )
        action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        panel_metrics = _action_metrics(panel["action"]) if panel is not None else {}
        summary = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "controller_role": "mujoco_sb3_sac_controller_gate",
            "controller_id": args.controller_id,
            "algorithm": "SAC",
            "library": "stable_baselines3",
            "env_id": args.env_id,
            "env_kwargs": env_kwargs,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden_dims": list(hidden_dims),
            "seed": args.seed,
            "panel_seed": args.panel_seed,
            "total_timesteps": args.total_timesteps,
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "tau": args.tau,
            "ent_coef": ent_coef,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "device": args.device,
            "evaluation": evaluation,
            "model_path": str(model_path),
            "model_hash": sha256_file(model_path),
            "states_path": str(states_path) if states_path is not None else None,
            "states_hash": sha256_file(states_path) if states_path is not None else None,
            "state_count": int(state_count),
            "action_low": action_low.astype(float).tolist(),
            "action_high": action_high.astype(float).tolist(),
            "observation_mean": (
                np.mean(panel["observation"], axis=0).astype(float).tolist()
                if panel is not None
                else None
            ),
            "observation_std": (
                np.std(panel["observation"], axis=0).astype(float).tolist()
                if panel is not None
                else None
            ),
            **panel_metrics,
            "export_contract": _describe_sac_export_contract(model),
        }
        summary_path = output / "sac_controller_summary.json"
        _write_json(summary_path, summary)
        summary["summary_path"] = str(summary_path)
        print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
