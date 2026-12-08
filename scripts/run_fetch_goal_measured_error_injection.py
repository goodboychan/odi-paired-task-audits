#!/usr/bin/env python3
"""Run measured backend-error injections for Fetch goal-conditioned tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aep.robotics import (  # noqa: E402
    fetch_goal_distance,
    flatten_fetch_observation,
    make_fetch_goal_env,
)
from scripts.build_walker2d_intervention_controls import (  # noqa: E402
    INTERVENTION_CONDITIONS,
    alignment_rotate_with_nominal_gramian,
    condition_rng_key,
    gaussian_matched_mse_errors,
    shuffled_same_norm_errors,
)


@dataclass(frozen=True)
class BackendSpec:
    backend_id: str
    raw_path: Path
    repeat_id: int = 0


@dataclass(frozen=True)
class FetchState:
    qpos: np.ndarray
    qvel: np.ndarray
    goal: np.ndarray


@dataclass
class Rollout:
    flat_observation: np.ndarray
    achieved_goal: np.ndarray
    desired_goal: np.ndarray
    goal_distance: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    raw_actions: np.ndarray
    actions: np.ndarray
    intended_errors: np.ndarray
    actual_deltas: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    goal: np.ndarray

    @property
    def environment_terminated(self) -> np.ndarray:
        return self.terminated | self.truncated


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p05": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


def _threshold_label(value: float) -> str:
    return f"{value:.3f}".replace(".", "p")


def _parse_thresholds(value: str) -> tuple[float, ...]:
    parsed = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("at least one threshold is required")
    if any(item <= 0.0 for item in parsed):
        raise ValueError("thresholds must be positive")
    return parsed


def _parse_backend(value: str) -> BackendSpec:
    fields: dict[str, str] = {}
    for item in value.split(","):
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"backend field must be key=value: {item!r}")
        fields[key.strip()] = raw.strip()
    missing = sorted({"id", "raw"}.difference(fields))
    if missing:
        raise ValueError(f"backend spec missing fields: {missing}")
    return BackendSpec(
        backend_id=fields["id"],
        raw_path=Path(fields["raw"]),
        repeat_id=int(fields.get("repeat", 0)),
    )


def _load_states(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    required = {
        "state_id",
        "episode_id",
        "t",
        "observation",
        "achieved_goal",
        "desired_goal",
        "qpos",
        "qvel",
        "goal",
        "pi_fp32",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"{path} missing arrays: {missing}")
    return arrays


def _load_backend_actions(spec: BackendSpec) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with spec.raw_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("repeat_id", 0)) != spec.repeat_id:
                continue
            if not bool(row.get("valid", True)):
                raise ValueError(f"{spec.raw_path} contains invalid rows")
            rows.append((int(row["state_id"]), np.asarray(row["pi_backend"], dtype=np.float64)))
    if not rows:
        raise ValueError(f"{spec.raw_path} has no rows with repeat_id={spec.repeat_id}")
    rows.sort(key=lambda item: item[0])
    return (
        np.asarray([state_id for state_id, _action in rows], dtype=np.int64),
        np.stack([action for _state_id, action in rows], axis=0).astype(np.float64),
    )


def _read_action_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    bounds = np.asarray(loaded["bounds"], dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(f"{path}: bounds must have shape [action_dim, 2]")
    return bounds[:, 0], bounds[:, 1]


def _set_fetch_state(env: Any, state: FetchState, *, seed: int) -> dict[str, np.ndarray]:
    env.reset(seed=int(seed))
    unwrapped = env.unwrapped
    unwrapped.goal = np.asarray(state.goal, dtype=np.float64).copy()
    unwrapped.data.qpos[:] = np.asarray(state.qpos, dtype=np.float64)
    unwrapped.data.qvel[:] = np.asarray(state.qvel, dtype=np.float64)
    unwrapped._mujoco.mj_forward(unwrapped.model, unwrapped.data)
    return unwrapped._get_obs()


def _snapshot(env: Any) -> FetchState:
    unwrapped = env.unwrapped
    return FetchState(
        qpos=np.asarray(unwrapped.data.qpos, dtype=np.float64).copy(),
        qvel=np.asarray(unwrapped.data.qvel, dtype=np.float64).copy(),
        goal=np.asarray(unwrapped.goal, dtype=np.float64).copy(),
    )


def _raw_observation(env: Any) -> dict[str, np.ndarray]:
    return env.unwrapped._get_obs()


def _flat(raw: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(flatten_fetch_observation(raw), dtype=np.float64).reshape(-1)


def _load_sac_model(model_path: Path) -> Any:
    from stable_baselines3 import SAC

    return SAC.load(model_path, env=None)


class FetchBCCheckpointPolicy:
    """Raw-output wrapper for flat Fetch BC student checkpoints."""

    def __init__(self, model_path: Path) -> None:
        import torch

        checkpoint = torch.load(model_path, map_location="cpu")
        obs_dim = int(checkpoint["obs_dim"])
        action_dim = int(checkpoint["action_dim"])
        hidden_dims = [int(dim) for dim in checkpoint["hidden_dims"]]
        dims = [obs_dim, *hidden_dims, action_dim]
        layers: list[Any] = []
        for idx in range(len(dims) - 2):
            layers.append(torch.nn.Linear(dims[idx], dims[idx + 1]))
            layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(dims[-2], dims[-1]))
        module = torch.nn.Sequential(*layers)
        module.load_state_dict(checkpoint["state_dict"])
        module.eval()
        self._torch = torch
        self._module = module
        standardization = checkpoint.get("input_standardization", {})
        if bool(standardization.get("enabled", False)):
            self._input_mean = np.asarray(standardization["mean"], dtype=np.float32).reshape(1, -1)
            self._input_std = np.asarray(standardization["std"], dtype=np.float32).reshape(1, -1)
        else:
            self._input_mean = None
            self._input_std = None

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        del deterministic
        obs = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        if self._input_mean is not None and self._input_std is not None:
            obs = (obs - self._input_mean) / self._input_std
        with self._torch.no_grad():
            action = self._module(self._torch.as_tensor(obs, dtype=self._torch.float32)).cpu().numpy()
        return action.reshape(-1).astype(np.float64), None


def _load_policy_model(model_path: Path, model_kind: str) -> Any:
    if model_kind == "sac":
        return _load_sac_model(model_path)
    if model_kind == "fetch_bc_checkpoint":
        return FetchBCCheckpointPolicy(model_path)
    raise ValueError(f"unknown model kind {model_kind!r}")


def _predict_action(model: Any, flat_observation: np.ndarray) -> np.ndarray:
    action, _state = model.predict(
        np.asarray(flat_observation, dtype=np.float32),
        deterministic=True,
    )
    return np.asarray(action, dtype=np.float64).reshape(-1)


def rollout(
    *,
    env: Any,
    model: Any,
    initial_state: FetchState,
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
    seed: int,
    error_sequence: np.ndarray | None = None,
) -> Rollout:
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    action_dim = int(action_low.shape[0])
    if error_sequence is None:
        errors = np.zeros((horizon, action_dim), dtype=np.float64)
    else:
        errors = np.asarray(error_sequence, dtype=np.float64)
        if errors.shape != (horizon, action_dim):
            raise ValueError(f"error_sequence must have shape {(horizon, action_dim)}, got {errors.shape}")

    raw = _set_fetch_state(env, initial_state, seed=seed)
    flat0 = _flat(raw)
    achieved_dim = int(np.asarray(raw["achieved_goal"]).reshape(-1).shape[0])
    flat_observation = np.zeros((horizon + 1, flat0.shape[0]), dtype=np.float64)
    achieved_goal = np.zeros((horizon + 1, achieved_dim), dtype=np.float64)
    desired_goal = np.zeros((horizon + 1, achieved_dim), dtype=np.float64)
    goal_distance = np.zeros(horizon + 1, dtype=np.float64)
    rewards = np.zeros(horizon, dtype=np.float64)
    terminated = np.zeros(horizon, dtype=bool)
    truncated = np.zeros(horizon, dtype=bool)
    raw_actions = np.zeros((horizon, action_dim), dtype=np.float64)
    actions = np.zeros((horizon, action_dim), dtype=np.float64)
    intended_errors = errors.copy()
    actual_deltas = np.zeros((horizon, action_dim), dtype=np.float64)
    qpos = np.zeros((horizon + 1, env.unwrapped.data.qpos.shape[0]), dtype=np.float64)
    qvel = np.zeros((horizon + 1, env.unwrapped.data.qvel.shape[0]), dtype=np.float64)
    goals = np.zeros((horizon + 1, achieved_dim), dtype=np.float64)

    def record(index: int, raw_obs: dict[str, np.ndarray]) -> None:
        flat_observation[index] = _flat(raw_obs)
        achieved_goal[index] = np.asarray(raw_obs["achieved_goal"], dtype=np.float64).reshape(-1)
        desired_goal[index] = np.asarray(raw_obs["desired_goal"], dtype=np.float64).reshape(-1)
        goal_distance[index] = fetch_goal_distance(raw_obs)
        state = _snapshot(env)
        qpos[index] = state.qpos
        qvel[index] = state.qvel
        goals[index] = state.goal

    record(0, raw)
    for step in range(horizon):
        raw_action = _predict_action(model, flat_observation[step])
        nominal_applied = np.clip(raw_action, action_low, action_high)
        action = np.clip(raw_action + errors[step], action_low, action_high)
        raw_actions[step] = raw_action
        actions[step] = action
        actual_deltas[step] = action - nominal_applied
        next_flat, reward, term, trunc, _info = env.step(action)
        raw = _raw_observation(env)
        rewards[step] = float(reward)
        terminated[step] = bool(term)
        truncated[step] = bool(trunc)
        record(step + 1, raw)
        if term or trunc:
            for fill in range(step + 2, horizon + 1):
                record(fill, raw)
            break
    return Rollout(
        flat_observation=flat_observation,
        achieved_goal=achieved_goal,
        desired_goal=desired_goal,
        goal_distance=goal_distance,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        raw_actions=raw_actions,
        actions=actions,
        intended_errors=intended_errors,
        actual_deltas=actual_deltas,
        qpos=qpos,
        qvel=qvel,
        goal=goals,
    )


def _rollout_terminal_after_first_action(
    *,
    env: Any,
    model: Any,
    state: FetchState,
    first_action: np.ndarray,
    remaining_steps: int,
    seed: int,
) -> np.ndarray:
    if remaining_steps <= 0:
        raise ValueError("remaining_steps must be positive")
    raw = _set_fetch_state(env, state, seed=seed)
    _next_flat, _reward, term, trunc, _info = env.step(first_action)
    raw = _raw_observation(env)
    for _step in range(remaining_steps - 1):
        if term or trunc:
            break
        action = _predict_action(model, _flat(raw))
        _next_flat, _reward, term, trunc, _info = env.step(action)
        raw = _raw_observation(env)
    return np.asarray(raw["achieved_goal"], dtype=np.float64).reshape(-1)


def terminal_achieved_goal_maps(
    *,
    env: Any,
    model: Any,
    nominal: Rollout,
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
    fd_step: float,
    seed: int,
) -> np.ndarray:
    action_dim = int(action_low.shape[0])
    achieved_dim = int(nominal.achieved_goal.shape[1])
    maps = np.zeros((horizon, achieved_dim, action_dim), dtype=np.float64)
    nominal_terminal = nominal.achieved_goal[horizon]
    for step in range(horizon):
        state = FetchState(qpos=nominal.qpos[step], qvel=nominal.qvel[step], goal=nominal.goal[step])
        base_action = np.clip(nominal.raw_actions[step], action_low, action_high)
        remaining = horizon - step
        for dim in range(action_dim):
            delta = np.zeros(action_dim, dtype=np.float64)
            delta[dim] = fd_step
            if base_action[dim] >= action_high[dim] - 0.5 * fd_step:
                minus = np.clip(base_action - delta, action_low, action_high)
                minus_terminal = _rollout_terminal_after_first_action(
                    env=env,
                    model=model,
                    state=state,
                    first_action=minus,
                    remaining_steps=remaining,
                    seed=seed,
                )
                maps[step, :, dim] = (nominal_terminal - minus_terminal) / fd_step
            elif base_action[dim] <= action_low[dim] + 0.5 * fd_step:
                plus = np.clip(base_action + delta, action_low, action_high)
                plus_terminal = _rollout_terminal_after_first_action(
                    env=env,
                    model=model,
                    state=state,
                    first_action=plus,
                    remaining_steps=remaining,
                    seed=seed,
                )
                maps[step, :, dim] = (plus_terminal - nominal_terminal) / fd_step
            else:
                plus = np.clip(base_action + delta, action_low, action_high)
                minus = np.clip(base_action - delta, action_low, action_high)
                plus_terminal = _rollout_terminal_after_first_action(
                    env=env,
                    model=model,
                    state=state,
                    first_action=plus,
                    remaining_steps=remaining,
                    seed=seed,
                )
                minus_terminal = _rollout_terminal_after_first_action(
                    env=env,
                    model=model,
                    state=state,
                    first_action=minus,
                    remaining_steps=remaining,
                    seed=seed,
                )
                maps[step, :, dim] = (plus_terminal - minus_terminal) / (2.0 * fd_step)
    return maps


def _valid_window_mask(states: dict[str, np.ndarray], horizon: int) -> np.ndarray:
    episode = np.asarray(states["episode_id"], dtype=np.int64)
    timestep = np.asarray(states["t"], dtype=np.int64)
    count = int(episode.shape[0])
    valid = np.zeros(count, dtype=bool)
    for idx in range(count):
        end = idx + horizon
        if end >= count:
            continue
        if not np.all(episode[idx : end + 1] == episode[idx]):
            continue
        if not np.array_equal(timestep[idx : end + 1], timestep[idx] + np.arange(horizon + 1)):
            continue
        valid[idx] = True
    return valid


def _active_window_mask(
    states: dict[str, np.ndarray],
    valid: np.ndarray,
    horizon: int,
    movement_threshold: float,
    *,
    task_kind: str,
    contact_threshold: float,
) -> tuple[np.ndarray, str]:
    achieved = np.asarray(states["achieved_goal"], dtype=np.float64)
    active = np.zeros_like(valid, dtype=bool)
    use_contact = task_kind == "push"
    if use_contact and "gripper_object_distance" in states:
        gripper_object_distance = np.asarray(states["gripper_object_distance"], dtype=np.float64)
    else:
        gripper_object_distance = np.full(valid.shape, np.nan, dtype=np.float64)
    for idx in np.flatnonzero(valid):
        moving = bool(np.linalg.norm(achieved[idx + horizon] - achieved[idx]) > movement_threshold)
        contact = bool(np.isfinite(gripper_object_distance[idx]) and gripper_object_distance[idx] < contact_threshold)
        active[idx] = bool((contact or moving) if use_contact else moving)
    return active, "contact_or_movement" if use_contact else "movement_only"


def _cluster_bootstrap_mean_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    cluster_arr = np.asarray(clusters).reshape(-1)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    unique = np.unique(cluster_arr)
    if reps <= 0 or unique.size <= 1:
        mean = float(np.mean(arr))
        return {"mean": mean, "ci_low": mean, "ci_high": mean}
    rng = np.random.default_rng(seed)
    by_cluster = {cluster: arr[cluster_arr == cluster] for cluster in unique}
    boot = np.zeros(reps, dtype=np.float64)
    for rep in range(reps):
        sampled = rng.choice(unique, size=unique.size, replace=True)
        concat = np.concatenate([by_cluster[item] for item in sampled], axis=0)
        boot[rep] = float(np.mean(concat))
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
    }


def _coherent_energy(maps: np.ndarray, errors: np.ndarray) -> tuple[float, float, float]:
    contributions = np.einsum("hda,ha->hd", maps, errors)
    coherent_vec = np.sum(contributions, axis=0)
    coherent = float(np.dot(coherent_vec, coherent_vec))
    incoherent = float(np.sum(np.sum(contributions * contributions, axis=1)))
    terminal_norm = float(np.linalg.norm(coherent_vec))
    return coherent, incoherent, terminal_norm


def _condition_errors(
    *,
    condition: str,
    start_idx: int,
    horizon: int,
    real_errors: np.ndarray,
    shuffled_errors: np.ndarray,
    gaussian_errors: np.ndarray,
    terminal_maps: np.ndarray,
) -> np.ndarray:
    if condition == "real":
        return real_errors[start_idx : start_idx + horizon].copy()
    if condition == "shuffled_same_norm":
        return shuffled_errors[start_idx : start_idx + horizon].copy()
    if condition == "gaussian_matched_mse":
        return gaussian_errors[start_idx : start_idx + horizon].copy()
    if condition == "alignment_rotated":
        seq = real_errors[start_idx : start_idx + horizon]
        rotated = np.zeros_like(seq)
        for step in range(horizon):
            gramian = terminal_maps[step].T @ terminal_maps[step]
            rotated[step] = alignment_rotate_with_nominal_gramian(seq[step], gramian)
        return rotated
    raise ValueError(f"unknown condition {condition!r}")


def _outcome_fields(
    *,
    nominal: Rollout,
    injected: Rollout,
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    achieved_dev = np.linalg.norm(injected.achieved_goal - nominal.achieved_goal, axis=1)
    terminal_goal_distance_delta = float(injected.goal_distance[-1] - nominal.goal_distance[-1])
    max_goal_distance_delta = float(np.max(injected.goal_distance - nominal.goal_distance))
    result: dict[str, Any] = {
        "terminal_goal_distance_nominal": float(nominal.goal_distance[-1]),
        "terminal_goal_distance_injected": float(injected.goal_distance[-1]),
        "terminal_goal_distance_delta": terminal_goal_distance_delta,
        "max_goal_distance_delta": max_goal_distance_delta,
        "terminal_achieved_goal_deviation": float(achieved_dev[-1]),
        "max_achieved_goal_deviation": float(np.max(achieved_dev)),
        "return_drop": float(np.sum(nominal.rewards) - np.sum(injected.rewards)),
        "nominal_return": float(np.sum(nominal.rewards)),
        "injected_return": float(np.sum(injected.rewards)),
        "nominal_environment_termination": bool(np.any(nominal.environment_terminated)),
        "injected_environment_termination": bool(np.any(injected.environment_terminated)),
    }
    for tau in thresholds:
        label = _threshold_label(tau)
        result[f"goal_distance_degradation_event_tau_{label}"] = bool(
            terminal_goal_distance_delta > tau
        )
        result[f"achieved_goal_deviation_event_tau_{label}"] = bool(
            np.max(achieved_dev) > tau
        )
    return result


def _applied_norm_fields(rollout_result: Rollout) -> dict[str, float]:
    intended = np.linalg.norm(rollout_result.intended_errors, axis=1)
    actual = np.linalg.norm(rollout_result.actual_deltas, axis=1)
    return {
        "intended_error_norm_mean": float(np.mean(intended)),
        "intended_error_norm_max": float(np.max(intended)),
        "actual_delta_norm_mean": float(np.mean(actual)),
        "actual_delta_norm_max": float(np.max(actual)),
        "actual_over_intended_norm_ratio": float(np.mean(actual) / np.mean(intended))
        if np.mean(intended) > 1.0e-12
        else 0.0,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_rows(
    rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...],
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "row_count": len(rows),
        "bootstrap": {
            "reps": int(bootstrap_reps),
            "seed": int(bootstrap_seed),
            "cluster": "episode_id",
            "reason": "episode-cluster bootstrap over nominal Fetch rollout episodes",
        },
        "condition_summary": {},
        "paired_real_minus_alignment_rotated": {},
        "clae_rotation": {},
        "applied_norm_ratio": {},
    }
    backend_ids = sorted({str(row["backend_id"]) for row in rows})
    for backend_id in backend_ids:
        backend_rows = [row for row in rows if str(row["backend_id"]) == backend_id]
        summary["condition_summary"][backend_id] = {}
        summary["paired_real_minus_alignment_rotated"][backend_id] = {}
        summary["clae_rotation"][backend_id] = {}
        summary["applied_norm_ratio"][backend_id] = {}
        for population in ("active_horizon_valid", "all_horizon_valid"):
            pop_rows = [row for row in backend_rows if bool(row[f"population_{population}"])]
            summary["condition_summary"][backend_id][population] = {}
            for condition in INTERVENTION_CONDITIONS:
                selected = [row for row in pop_rows if str(row["intervention_condition"]) == condition]
                condition_summary = {
                    "row_count": len(selected),
                    "terminal_goal_distance_delta": _stats(
                        np.asarray([row["terminal_goal_distance_delta"] for row in selected], dtype=float)
                    ),
                    "max_achieved_goal_deviation": _stats(
                        np.asarray([row["max_achieved_goal_deviation"] for row in selected], dtype=float)
                    ),
                    "actual_delta_norm_mean": _stats(
                        np.asarray([row["actual_delta_norm_mean"] for row in selected], dtype=float)
                    ),
                }
                for tau in thresholds:
                    label = _threshold_label(tau)
                    for event_name in (
                        "goal_distance_degradation_event",
                        "achieved_goal_deviation_event",
                    ):
                        key = f"{event_name}_tau_{label}"
                        values = np.asarray([bool(row[key]) for row in selected], dtype=bool)
                        condition_summary[f"{key}_fraction"] = (
                            float(np.mean(values)) if values.size else 0.0
                        )
                summary["condition_summary"][backend_id][population][condition] = condition_summary

            groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
            for row in pop_rows:
                group_key = (int(row["state_id"]), int(row["injection_seed"]))
                groups.setdefault(group_key, {})[str(row["intervention_condition"])] = row

            paired_rows = [
                conditions
                for conditions in groups.values()
                if "real" in conditions and "alignment_rotated" in conditions
            ]
            paired_summary: dict[str, Any] = {"complete_pair_count": len(paired_rows)}
            clusters = np.asarray(
                [conditions["real"]["episode_id"] for conditions in paired_rows],
                dtype=np.int64,
            )
            for tau in thresholds:
                label = _threshold_label(tau)
                for event_name in (
                    "goal_distance_degradation_event",
                    "achieved_goal_deviation_event",
                ):
                    key = f"{event_name}_tau_{label}"
                    values = np.asarray(
                        [
                            float(bool(conditions["real"][key]))
                            - float(bool(conditions["alignment_rotated"][key]))
                            for conditions in paired_rows
                        ],
                        dtype=np.float64,
                    )
                    paired_summary[f"real_minus_rotated_{key}"] = _cluster_bootstrap_mean_ci(
                        values,
                        clusters,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + len(paired_summary),
                    )
            for metric in (
                "terminal_goal_distance_delta",
                "max_achieved_goal_deviation",
                "return_drop",
            ):
                values = np.asarray(
                    [
                        float(conditions["real"][metric])
                        - float(conditions["alignment_rotated"][metric])
                        for conditions in paired_rows
                    ],
                    dtype=np.float64,
                )
                paired_summary[f"real_minus_rotated_{metric}"] = _cluster_bootstrap_mean_ci(
                    values,
                    clusters,
                    reps=bootstrap_reps,
                    seed=bootstrap_seed + len(paired_summary),
                )
            summary["paired_real_minus_alignment_rotated"][backend_id][population] = paired_summary

            clae_real = np.asarray(
                [conditions["real"]["coherent_clae"] for conditions in paired_rows],
                dtype=np.float64,
            )
            clae_rot = np.asarray(
                [conditions["alignment_rotated"]["coherent_clae"] for conditions in paired_rows],
                dtype=np.float64,
            )
            ratio = np.divide(
                clae_rot,
                clae_real,
                out=np.ones_like(clae_rot),
                where=clae_real > 1.0e-24,
            )
            summary["clae_rotation"][backend_id][population] = {
                "fraction_rotated_lt_real": float(np.mean(clae_rot < clae_real))
                if clae_real.size
                else 0.0,
                "rotated_over_real_coherent_clae": _stats(ratio),
                "median_log10_rotated_over_real": float(
                    np.median(np.log10(np.maximum(ratio, 1.0e-24)))
                )
                if ratio.size
                else 0.0,
            }

            for condition in ("alignment_rotated", "shuffled_same_norm", "gaussian_matched_mse"):
                real_actual = np.asarray(
                    [conditions["real"]["actual_delta_norm_mean"] for conditions in paired_rows],
                    dtype=np.float64,
                )
                cond_actual = np.asarray(
                    [conditions[condition]["actual_delta_norm_mean"] for conditions in paired_rows],
                    dtype=np.float64,
                )
                real_intended = np.asarray(
                    [conditions["real"]["intended_error_norm_mean"] for conditions in paired_rows],
                    dtype=np.float64,
                )
                cond_intended = np.asarray(
                    [conditions[condition]["intended_error_norm_mean"] for conditions in paired_rows],
                    dtype=np.float64,
                )
                summary["applied_norm_ratio"][backend_id].setdefault(population, {})[condition] = {
                    "actual_over_real": float(np.mean(cond_actual) / np.mean(real_actual))
                    if np.mean(real_actual) > 1.0e-12
                    else 0.0,
                    "intended_over_real": float(np.mean(cond_intended) / np.mean(real_intended))
                    if np.mean(real_intended) > 1.0e-12
                    else 0.0,
                }
    return summary


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    thresholds = tuple(float(item) for item in summary["thresholds_m"])
    lines = [
        "# Fetch Goal Measured-Error Injection",
        "",
        f"- created_utc: {summary['created_utc']}",
        f"- env_id: {summary['env_id']}",
        f"- task_kind: {summary['task_kind']}",
        f"- horizon: {summary['horizon']}",
        f"- selected population: {summary['selected_population']}",
        f"- selected_start_state_count: {summary['selected_start_state_count']}",
        f"- row_count: {summary['rollout_summary']['row_count']}",
        "- endpoint family: finite-horizon goal-deviation surrogate, not a health-boundary endpoint",
        "- primary contrast: paired real minus alignment_rotated",
        "",
        "## Condition Outcomes",
        "",
    ]
    for tau in thresholds:
        label = _threshold_label(tau)
        lines.extend(
            [
                f"### Threshold {tau:.3f} m",
                "",
                "| backend | population | condition | n | goal-dist event | achieved-dev event | goal delta p50 | achieved dev p90 | actual norm p50 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for backend_id, populations in summary["rollout_summary"]["condition_summary"].items():
            for population in ("active_horizon_valid", "all_horizon_valid"):
                for condition, row in populations[population].items():
                    lines.append(
                        "| "
                        f"{backend_id} | {population} | {condition} | "
                        f"{row['row_count']} | "
                        f"{row[f'goal_distance_degradation_event_tau_{label}_fraction']:.6f} | "
                        f"{row[f'achieved_goal_deviation_event_tau_{label}_fraction']:.6f} | "
                        f"{row['terminal_goal_distance_delta']['p50']:.6f} | "
                        f"{row['max_achieved_goal_deviation']['p90']:.6f} | "
                        f"{row['actual_delta_norm_mean']['p50']:.6f} |"
                    )
                lines.append("")
    lines.extend(
        [
            "## Paired Real Minus Alignment-Rotated",
            "",
            "| backend | population | threshold | endpoint | pairs | delta mean | 95% CI |",
            "|---|---|---:|---|---:|---:|---|",
        ]
    )
    for backend_id, populations in summary["rollout_summary"]["paired_real_minus_alignment_rotated"].items():
        for population, row in populations.items():
            for tau in thresholds:
                label = _threshold_label(tau)
                for endpoint, key in (
                    (
                        "terminal goal-distance degradation",
                        f"real_minus_rotated_goal_distance_degradation_event_tau_{label}",
                    ),
                    (
                        "max achieved-goal deviation",
                        f"real_minus_rotated_achieved_goal_deviation_event_tau_{label}",
                    ),
                ):
                    delta = row[key]
                    lines.append(
                        "| "
                        f"{backend_id} | {population} | {tau:.3f} | {endpoint} | "
                        f"{row['complete_pair_count']} | "
                        f"{delta['mean']:.6f} | "
                        f"[{delta['ci_low']:.6f}, {delta['ci_high']:.6f}] |"
                    )
    lines.extend(
        [
            "",
            "## CLAE Rotation",
            "",
            "| backend | population | frac rotated < real | rotated/real p50 | rotated/real p90 | log10 ratio p50 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for backend_id, populations in summary["rollout_summary"]["clae_rotation"].items():
        for population, row in populations.items():
            ratio = row["rotated_over_real_coherent_clae"]
            lines.append(
                "| "
                f"{backend_id} | {population} | "
                f"{row['fraction_rotated_lt_real']:.6f} | "
                f"{ratio['p50']:.6e} | "
                f"{ratio['p90']:.6e} | "
                f"{row['median_log10_rotated_over_real']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Applied Delta Norm Ratios",
            "",
            "| backend | population | condition | actual/real | intended/real |",
            "|---|---|---|---:|---:|",
        ]
    )
    for backend_id, populations in summary["rollout_summary"]["applied_norm_ratio"].items():
        for population, conditions in populations.items():
            for condition, row in conditions.items():
                lines.append(
                    "| "
                    f"{backend_id} | {population} | {condition} | "
                    f"{row['actual_over_real']:.6f} | {row['intended_over_real']:.6f} |"
                )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- rollout table: {summary['outputs']['rollout_table_path']}",
            f"- summary json: {summary['outputs']['summary_path']}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_fetch_goal_injection(
    *,
    states_path: Path,
    model_path: Path,
    model_kind: str,
    action_scale_path: Path,
    output_dir: Path,
    env_id: str,
    task_kind: str,
    backends: tuple[BackendSpec, ...],
    horizon: int,
    selected_population: str,
    thresholds: tuple[float, ...],
    movement_threshold: float,
    contact_threshold: float,
    fd_step: float,
    injection_seed: int,
    control_seed: int,
    max_start_states: int | None,
    bootstrap_reps: int,
    bootstrap_seed: int,
    progress_interval: int,
) -> dict[str, Any]:
    if selected_population not in {"active_horizon_valid", "all_horizon_valid"}:
        raise ValueError("--selected-population must be active_horizon_valid or all_horizon_valid")
    states = _load_states(states_path)
    model = _load_policy_model(model_path, model_kind)
    action_low, action_high = _read_action_bounds(action_scale_path)
    state_ids = np.asarray(states["state_id"], dtype=np.int64)
    pi_fp32 = np.asarray(states["pi_fp32"], dtype=np.float64)
    if pi_fp32.shape[1] != action_low.shape[0]:
        raise ValueError("pi_fp32 action dimension does not match action bounds")

    valid = _valid_window_mask(states, horizon)
    active, active_window_rule = _active_window_mask(
        states,
        valid,
        horizon,
        movement_threshold,
        task_kind=task_kind,
        contact_threshold=contact_threshold,
    )
    selected_mask = active if selected_population == "active_horizon_valid" else valid
    selected = np.flatnonzero(selected_mask)
    if max_start_states is not None:
        selected = selected[:max_start_states]
    if selected.size == 0:
        raise ValueError(f"no windows selected for population {selected_population}")

    backend_error_fields: dict[str, np.ndarray] = {}
    shuffled_fields: dict[str, np.ndarray] = {}
    gaussian_fields: dict[str, np.ndarray] = {}
    backend_action_hashes: dict[str, str] = {}
    for backend in backends:
        raw_ids, backend_actions = _load_backend_actions(backend)
        if not np.array_equal(raw_ids, state_ids):
            raise ValueError(f"{backend.backend_id} raw dump state IDs do not align with state panel")
        raw_error = backend_actions - pi_fp32
        effective = np.clip(pi_fp32 + raw_error, action_low, action_high) - np.clip(
            pi_fp32,
            action_low,
            action_high,
        )
        backend_error_fields[backend.backend_id] = effective
        shuffle_key = condition_rng_key(
            experiment_seed=control_seed,
            backend_id=backend.backend_id,
            state_id="fetch_goal_global_derangement",
            injection_seed=injection_seed,
            intervention_condition="shuffled_same_norm",
        )
        gaussian_key = condition_rng_key(
            experiment_seed=control_seed,
            backend_id=backend.backend_id,
            state_id="fetch_goal_global_gaussian",
            injection_seed=injection_seed,
            intervention_condition="gaussian_matched_mse",
        )
        shuffled, _sources = shuffled_same_norm_errors(
            effective,
            state_ids=state_ids,
            key=shuffle_key,
        )
        shuffled_fields[backend.backend_id] = shuffled
        gaussian_fields[backend.backend_id] = gaussian_matched_mse_errors(
            effective,
            key=gaussian_key,
        )
        backend_action_hashes[backend.backend_id] = _sha256_file(backend.raw_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_fetch_goal_env(env_id)
    rows: list[dict[str, Any]] = []
    try:
        total = int(selected.size * len(backends))
        done = 0
        for start_idx in selected:
            start_idx = int(start_idx)
            initial_state = FetchState(
                qpos=np.asarray(states["qpos"][start_idx], dtype=np.float64),
                qvel=np.asarray(states["qvel"][start_idx], dtype=np.float64),
                goal=np.asarray(states["goal"][start_idx], dtype=np.float64),
            )
            nominal = rollout(
                env=env,
                model=model,
                initial_state=initial_state,
                action_low=action_low,
                action_high=action_high,
                horizon=horizon,
                seed=injection_seed,
                error_sequence=None,
            )
            maps = terminal_achieved_goal_maps(
                env=env,
                model=model,
                nominal=nominal,
                action_low=action_low,
                action_high=action_high,
                horizon=horizon,
                fd_step=fd_step,
                seed=injection_seed,
            )
            for backend in backends:
                backend_id = backend.backend_id
                real_seq = backend_error_fields[backend_id][start_idx : start_idx + horizon]
                rotated_seq = _condition_errors(
                    condition="alignment_rotated",
                    start_idx=start_idx,
                    horizon=horizon,
                    real_errors=backend_error_fields[backend_id],
                    shuffled_errors=shuffled_fields[backend_id],
                    gaussian_errors=gaussian_fields[backend_id],
                    terminal_maps=maps,
                )
                real_coh, real_inc, real_terminal_norm = _coherent_energy(maps, real_seq)
                rot_coh, rot_inc, rot_terminal_norm = _coherent_energy(maps, rotated_seq)
                clae_covariates = {
                    "real_coherent_clae": real_coh,
                    "rotated_coherent_clae": rot_coh,
                    "real_incoherent_clae": real_inc,
                    "rotated_incoherent_clae": rot_inc,
                    "real_terminal_contribution_norm": real_terminal_norm,
                    "rotated_terminal_contribution_norm": rot_terminal_norm,
                    "rotated_over_real_coherent_clae": float(rot_coh / real_coh)
                    if real_coh > 1.0e-24
                    else 1.0,
                    "log10_real_over_rotated_coherent_clae": float(
                        np.log10(max(real_coh, 1.0e-24) / max(rot_coh, 1.0e-24))
                    ),
                }
                for condition in INTERVENTION_CONDITIONS:
                    errors = _condition_errors(
                        condition=condition,
                        start_idx=start_idx,
                        horizon=horizon,
                        real_errors=backend_error_fields[backend_id],
                        shuffled_errors=shuffled_fields[backend_id],
                        gaussian_errors=gaussian_fields[backend_id],
                        terminal_maps=maps,
                    )
                    injected = rollout(
                        env=env,
                        model=model,
                        initial_state=initial_state,
                        action_low=action_low,
                        action_high=action_high,
                        horizon=horizon,
                        seed=injection_seed,
                        error_sequence=errors,
                    )
                    coh, inc, terminal_norm = _coherent_energy(maps, errors)
                    outcome = _outcome_fields(
                        nominal=nominal,
                        injected=injected,
                        thresholds=thresholds,
                    )
                    norms = _applied_norm_fields(injected)
                    row = {
                        "backend_id": backend_id,
                        "state_id": int(state_ids[start_idx]),
                        "episode_id": int(np.asarray(states["episode_id"], dtype=np.int64)[start_idx]),
                        "t": int(np.asarray(states["t"], dtype=np.int64)[start_idx]),
                        "injection_seed": int(injection_seed),
                        "intervention_condition": condition,
                        "population_active_horizon_valid": bool(active[start_idx]),
                        "population_all_horizon_valid": bool(valid[start_idx]),
                        "nominal_initial_goal_distance": float(nominal.goal_distance[0]),
                        "nominal_terminal_goal_distance": float(nominal.goal_distance[-1]),
                        "nominal_achieved_goal_motion": float(
                            np.linalg.norm(nominal.achieved_goal[-1] - nominal.achieved_goal[0])
                        ),
                        "coherent_clae": coh,
                        "incoherent_clae": inc,
                        "terminal_contribution_norm": terminal_norm,
                        **clae_covariates,
                        **outcome,
                        **norms,
                    }
                    rows.append(row)
                done += 1
                if progress_interval > 0 and done % progress_interval == 0:
                    print(
                        f"[fetch-goal-injection] backend-window {done}/{total}",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        env.close()

    rollout_table_path = output_dir / "fetch_goal_measured_error_injection_table.csv"
    summary_path = output_dir / "fetch_goal_measured_error_injection_summary.json"
    markdown_path = output_dir / "fetch_goal_measured_error_injection_summary.md"
    _write_csv(rollout_table_path, rows)
    rollout_summary = _summarize_rows(
        rows,
        thresholds=thresholds,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "env_id": env_id,
        "task_kind": task_kind,
        "horizon": int(horizon),
        "selected_population": selected_population,
        "selected_start_state_count": int(selected.size),
        "valid_window_count": int(np.sum(valid)),
        "active_window_count": int(np.sum(active)),
        "active_window_rule": active_window_rule,
        "movement_threshold": float(movement_threshold),
        "contact_threshold": float(contact_threshold),
        "thresholds_m": [float(item) for item in thresholds],
        "fd_step": float(fd_step),
        "injection_seed": int(injection_seed),
        "control_seed": int(control_seed),
        "inputs": {
            "states_path": str(states_path),
            "states_hash": _sha256_file(states_path),
            "model_path": str(model_path),
            "model_hash": _sha256_file(model_path),
            "model_kind": model_kind,
            "action_scale_path": str(action_scale_path),
            "action_scale_hash": _sha256_file(action_scale_path),
            "backend_action_hashes": backend_action_hashes,
        },
        "outputs": {
            "rollout_table_path": str(rollout_table_path),
            "summary_path": str(summary_path),
            "markdown_path": str(markdown_path),
        },
        "rollout_summary": rollout_summary,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _write_markdown(markdown_path, summary)
    print(json.dumps(summary["rollout_summary"]["paired_real_minus_alignment_rotated"], indent=2, sort_keys=True))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-kind", choices=("sac", "fetch_bc_checkpoint"), default="sac")
    parser.add_argument("--action-scale-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-id", default="FetchReachDense-v4")
    parser.add_argument("--task-kind", default="reach")
    parser.add_argument("--backend", action="append", required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument(
        "--selected-population",
        choices=("active_horizon_valid", "all_horizon_valid"),
        default="active_horizon_valid",
    )
    parser.add_argument("--thresholds-m", default="0.01,0.02,0.05")
    parser.add_argument("--movement-threshold", type=float, default=1.0e-4)
    parser.add_argument("--contact-threshold", type=float, default=0.12)
    parser.add_argument("--fd-step", type=float, default=1.0e-3)
    parser.add_argument("--injection-seed", type=int, default=0)
    parser.add_argument("--control-seed", type=int, default=9503)
    parser.add_argument("--max-start-states", type=int, default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=9504)
    parser.add_argument("--progress-interval", type=int, default=25)
    args = parser.parse_args()

    run_fetch_goal_injection(
        states_path=args.states_path,
        model_path=args.model_path,
        model_kind=args.model_kind,
        action_scale_path=args.action_scale_path,
        output_dir=args.output_dir,
        env_id=args.env_id,
        task_kind=args.task_kind,
        backends=tuple(_parse_backend(value) for value in args.backend),
        horizon=args.horizon,
        selected_population=args.selected_population,
        thresholds=_parse_thresholds(args.thresholds_m),
        movement_threshold=args.movement_threshold,
        contact_threshold=args.contact_threshold,
        fd_step=args.fd_step,
        injection_seed=args.injection_seed,
        control_seed=args.control_seed,
        max_start_states=args.max_start_states,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        progress_interval=args.progress_interval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
