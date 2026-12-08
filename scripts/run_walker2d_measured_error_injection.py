#!/usr/bin/env python3
"""Run nominal-index measured-error injections in MuJoCo locomotion tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aep.gate0.mujoco_margin import (  # noqa: E402
    health_boundary_distances,
    load_actor_parameters,
    mujoco_task_from_env_id,
    observation_to_qpos_qvel,
    relu_mlp_forward_and_jacobian,
)
from scripts.build_walker2d_intervention_controls import (  # noqa: E402
    CLIP_HIGH_ANGLE_TOP_COSINE_MAX,
    INTERVENTION_CONDITIONS,
    MIN_DIRECTIONAL_ACTION_DIM,
    _clip_angle_stratum,
    classify_rollout_censoring,
)


DEFAULT_STATES_PATH = (
    REPO_ROOT / "runs/mujoco_walker2d_ppo_actor_onnx/states_with_episode_metadata.npz"
)
DEFAULT_ACTOR_WEIGHTS_PATH = (
    REPO_ROOT / "runs/mujoco_walker2d_ppo_actor_onnx/main_actor_weights.npz"
)
DEFAULT_ACTION_SCALE_PATH = REPO_ROOT / "runs/mujoco_walker2d_ppo_actor_onnx/action_scale.json"
DEFAULT_CONTROLS_PATH = (
    REPO_ROOT / "runs/walker2d_intervention_controls_2026-06-16/intervention_controls_arrays.npz"
)
DEFAULT_PREDICTOR_TABLE_PATH = (
    REPO_ROOT
    / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16"
    / "clip_aep_projection_predictor_table.csv"
)

POPULATIONS = (
    "hopper_task_generality_primary",
    "near_marginal_horizon_valid",
    "mildly_unstable_horizon_valid",
    "extreme_unstable_horizon_valid",
    "unstable_horizon_valid",
    "all_horizon_valid",
)


@dataclass(frozen=True)
class RolloutResult:
    observations: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    nonfinite: np.ndarray
    actions: np.ndarray
    raw_actions: np.ndarray

    @property
    def environment_terminated(self) -> np.ndarray:
        return self.terminated | self.truncated | self.nonfinite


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


def _state_hash(observation: np.ndarray) -> str:
    data = np.asarray(observation, dtype=np.float32).reshape(-1)
    return "sha256:" + hashlib.sha256(data.tobytes()).hexdigest()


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


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def _simulator_versions() -> dict[str, str]:
    """Record simulator library versions; absolute rollout quantities depend on them."""
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for name in ("numpy", "mujoco", "gymnasium"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:  # pragma: no cover - a missing optional import is recorded, not fatal
            versions[name] = "unavailable"
    return versions


def _load_states(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        states = {key: loaded[key] for key in loaded.files}
    required = {"state_id", "episode_id", "t", "observation"}
    missing = sorted(required.difference(states))
    if missing:
        raise ValueError(f"{path} missing arrays: {missing}")
    return states


def _load_controls(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    required = {"state_id", "episode_id", "t", "valid_window_mask", "margin_bin", "margin_subbin"}
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"{path} missing arrays: {missing}")
    return arrays


def _backend_ids_from_controls(arrays: dict[str, np.ndarray]) -> tuple[str, ...]:
    suffix = "_real_error"
    backend_ids = sorted(key[: -len(suffix)] for key in arrays if key.endswith(suffix))
    if not backend_ids:
        raise ValueError("control arrays contain no *_real_error keys")
    return tuple(backend_ids)


def _load_predictor_table(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    required = {
        "backend_id",
        "state_id",
        "valid_window",
        "local_spectral_radius",
        "effective_sequence_coherent_energy",
        "effective_sequence_coherent_deviation_norm",
        "g_aep_reduction_fraction",
        "clip_killed_top_principal_angle_deg",
    }
    parsed: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        for row in reader:
            backend_id = str(row["backend_id"])
            state_id = int(row["state_id"])
            parsed[(backend_id, state_id)] = {
                "valid_window": _parse_bool(row["valid_window"]),
                "local_spectral_radius": float(row["local_spectral_radius"]),
                "effective_sequence_coherent_energy": float(
                    row["effective_sequence_coherent_energy"]
                ),
                "effective_sequence_coherent_deviation_norm": float(
                    row["effective_sequence_coherent_deviation_norm"]
                ),
                "clip_killed_energy_fraction": float(row["g_aep_reduction_fraction"]),
                "clip_killed_top_g_principal_angle_deg": float(
                    row["clip_killed_top_principal_angle_deg"]
                ),
            }
    if not parsed:
        raise ValueError(f"{path} has no rows")
    return parsed


def _action_bounds(action_scale_path: Path) -> tuple[np.ndarray, np.ndarray]:
    action_scale = _read_json(action_scale_path)
    bounds = np.asarray(action_scale["bounds"], dtype=np.float64)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("action_scale bounds must have shape [action_dim, 2]")
    return bounds[:, 0], bounds[:, 1]


def _load_actor_predictor(
    actor_kind: str,
    actor_path: Path,
) -> Callable[[np.ndarray], np.ndarray]:
    if actor_kind == "relu_npz":
        actor_parameters = load_actor_parameters(str(actor_path))

        def predict_relu(observation: np.ndarray) -> np.ndarray:
            raw_action, _jac = relu_mlp_forward_and_jacobian(observation, actor_parameters)
            return np.asarray(raw_action, dtype=np.float64).reshape(-1)

        return predict_relu
    if actor_kind == "sb3_sac":
        from stable_baselines3 import SAC

        model = SAC.load(actor_path, env=None)

        def predict_sac(observation: np.ndarray) -> np.ndarray:
            action, _state = model.predict(
                np.asarray(observation, dtype=np.float32),
                deterministic=True,
            )
            return np.asarray(action, dtype=np.float64).reshape(-1)

        return predict_sac
    raise ValueError(f"unknown actor_kind: {actor_kind}")


def _population_mask(
    arrays: dict[str, np.ndarray],
    population: str,
    *,
    backend_ids: tuple[str, ...] = (),
) -> np.ndarray:
    valid = np.asarray(arrays["valid_window_mask"], dtype=bool)
    margin = np.asarray(arrays["margin_bin"]).astype(str)
    submargin = np.asarray(arrays["margin_subbin"]).astype(str)
    if population == "hopper_task_generality_primary":
        candidate_keys = [
            f"{backend_id}_hopper_task_generality_primary_candidate"
            for backend_id in backend_ids
            if f"{backend_id}_hopper_task_generality_primary_candidate" in arrays
        ]
        if not candidate_keys:
            candidate_keys = sorted(
                key for key in arrays if key.endswith("_hopper_task_generality_primary_candidate")
            )
        if not candidate_keys:
            return np.zeros_like(valid, dtype=bool)
        mask = np.zeros_like(valid, dtype=bool)
        for key in candidate_keys:
            mask |= np.asarray(arrays[key], dtype=bool)
        return mask
    if population == "near_marginal_horizon_valid":
        return valid & (margin == "near_marginal")
    if population == "mildly_unstable_horizon_valid":
        return valid & (submargin == "mildly_unstable")
    if population == "extreme_unstable_horizon_valid":
        return valid & (submargin == "extreme_unstable")
    if population == "unstable_horizon_valid":
        return valid & (margin == "unstable")
    if population == "all_horizon_valid":
        return valid
    raise ValueError(f"unknown population: {population}")


def _parse_population_list(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("at least one population is required")
    unknown = sorted(set(parsed).difference(POPULATIONS))
    if unknown:
        raise ValueError(f"unknown populations: {unknown}")
    return parsed


def _parse_seed_list(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise ValueError("at least one injection seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("injection seeds must not contain duplicates")
    if any(seed < 0 for seed in seeds):
        raise ValueError("injection seeds must be non-negative")
    return seeds


def _parse_condition_list(value: str) -> tuple[str, ...]:
    conditions = tuple(item.strip() for item in value.split(",") if item.strip())
    if not conditions:
        raise ValueError("at least one intervention condition is required")
    unknown = sorted(set(conditions).difference(INTERVENTION_CONDITIONS))
    if unknown:
        raise ValueError(f"unknown intervention conditions: {unknown}")
    if len(set(conditions)) != len(conditions):
        raise ValueError("intervention conditions must not contain duplicates")
    return conditions


def _parse_episode_id_list(value: str) -> tuple[int, ...] | None:
    episode_ids = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not episode_ids:
        return None
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("episode IDs must not contain duplicates")
    if any(episode_id < 0 for episode_id in episode_ids):
        raise ValueError("episode IDs must be non-negative")
    return episode_ids


def _selected_indices(
    controls: dict[str, np.ndarray],
    *,
    populations: tuple[str, ...],
    backend_ids: tuple[str, ...] = (),
    selected_episode_ids: tuple[int, ...] | None = None,
    max_start_states: int | None,
) -> np.ndarray:
    mask = np.zeros(np.asarray(controls["state_id"]).shape[0], dtype=bool)
    for population in populations:
        mask |= _population_mask(controls, population, backend_ids=backend_ids)
    if selected_episode_ids is not None:
        mask &= np.isin(
            np.asarray(controls["episode_id"], dtype=np.int64),
            np.asarray(selected_episode_ids, dtype=np.int64),
        )
    indices = np.flatnonzero(mask)
    if max_start_states is not None:
        if max_start_states <= 0:
            raise ValueError("max_start_states must be positive")
        indices = indices[:max_start_states]
    return indices.astype(np.int64)


def _validate_aligned_state_panels(
    *,
    states: dict[str, np.ndarray],
    controls: dict[str, np.ndarray],
) -> None:
    for key in ("state_id", "episode_id", "t"):
        if states[key].shape != controls[key].shape or not np.array_equal(states[key], controls[key]):
            raise ValueError(f"state panel and control arrays are not aligned on {key}")


def _align_state_panel_to_controls(
    *,
    states: dict[str, np.ndarray],
    controls: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Subset/reorder a larger state panel to the nominal-index control panel."""

    state_ids = np.asarray(states["state_id"], dtype=np.int64)
    control_ids = np.asarray(controls["state_id"], dtype=np.int64)
    if state_ids.shape == control_ids.shape and np.array_equal(state_ids, control_ids):
        return states

    unique_state_ids = np.unique(state_ids)
    if unique_state_ids.shape[0] != state_ids.shape[0]:
        raise ValueError("state panel contains duplicate state_id values")

    index_by_state_id = {int(state_id): idx for idx, state_id in enumerate(state_ids)}
    missing = [
        int(state_id)
        for state_id in control_ids
        if int(state_id) not in index_by_state_id
    ]
    if missing:
        preview = missing[:5]
        raise ValueError(f"state panel is missing control state_id values: {preview}")

    rows = np.asarray(
        [index_by_state_id[int(state_id)] for state_id in control_ids],
        dtype=np.int64,
    )
    state_count = state_ids.shape[0]
    aligned: dict[str, np.ndarray] = {}
    for key, value in states.items():
        arr = np.asarray(value)
        if arr.shape[:1] == (state_count,):
            aligned[key] = arr[rows]
        else:
            aligned[key] = arr
    return aligned


def _validate_horizon_window(
    *,
    episode_ids: np.ndarray,
    timesteps: np.ndarray,
    start_idx: int,
    horizon: int,
) -> bool:
    end = start_idx + horizon
    if end >= episode_ids.shape[0]:
        return False
    return bool(
        np.all(episode_ids[start_idx : end + 1] == episode_ids[start_idx])
        and np.array_equal(timesteps[start_idx : end + 1], timesteps[start_idx] + np.arange(horizon + 1))
    )


def _reset_mujoco_to_observation(
    env: Any,
    observation: np.ndarray,
    *,
    env_id: str,
    seed: int,
) -> np.ndarray:
    env.reset(seed=int(seed))
    qpos, qvel = observation_to_qpos_qvel(observation, env_id=env_id, root_x=0.0)
    env.unwrapped.set_state(qpos, qvel)
    return np.asarray(env.unwrapped._get_obs(), dtype=np.float64)


def rollout_from_observation(
    *,
    env: Any,
    env_id: str,
    initial_observation: np.ndarray,
    actor_predictor: Callable[[np.ndarray], np.ndarray],
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
    seed: int,
    error_sequence: np.ndarray | None = None,
) -> RolloutResult:
    """Roll out from a reconstructed MuJoCo observation for H steps."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    initial = np.asarray(initial_observation, dtype=np.float64).reshape(-1)
    action_low = np.asarray(action_low, dtype=np.float64).reshape(-1)
    action_high = np.asarray(action_high, dtype=np.float64).reshape(-1)
    if error_sequence is not None:
        errors = np.asarray(error_sequence, dtype=np.float64)
        if errors.shape != (horizon, action_low.shape[0]):
            raise ValueError(
                f"error_sequence must have shape {(horizon, action_low.shape[0])}, "
                f"got {errors.shape}"
            )
    else:
        errors = np.zeros((horizon, action_low.shape[0]), dtype=np.float64)

    observations = np.full((horizon + 1, initial.shape[0]), np.nan, dtype=np.float64)
    rewards = np.zeros(horizon, dtype=np.float64)
    terminated = np.zeros(horizon, dtype=bool)
    truncated = np.zeros(horizon, dtype=bool)
    nonfinite = np.zeros(horizon, dtype=bool)
    actions = np.full((horizon, action_low.shape[0]), np.nan, dtype=np.float64)
    raw_actions = np.full((horizon, action_low.shape[0]), np.nan, dtype=np.float64)

    obs = _reset_mujoco_to_observation(env, initial, env_id=env_id, seed=seed)
    observations[0] = obs
    for step in range(horizon):
        raw_action = np.asarray(actor_predictor(obs), dtype=np.float64).reshape(-1)
        if raw_action.shape != action_low.shape:
            raise ValueError(f"actor action shape {raw_action.shape} does not match bounds")
        action = np.clip(raw_action + errors[step], action_low, action_high)
        raw_actions[step] = raw_action
        actions[step] = action
        try:
            next_obs, reward, term, trunc, _info = env.step(action)
        except Exception:
            nonfinite[step] = True
            observations[step + 1 :] = obs
            break

        next_obs = np.asarray(next_obs, dtype=np.float64)
        reward = float(reward)
        if next_obs.shape != initial.shape or not np.all(np.isfinite(next_obs)) or not np.isfinite(reward):
            nonfinite[step] = True
            observations[step + 1 :] = obs
            break

        observations[step + 1] = next_obs
        rewards[step] = reward
        terminated[step] = bool(term)
        truncated[step] = bool(trunc)
        obs = next_obs
        if term or trunc:
            observations[step + 2 :] = obs
            break

    return RolloutResult(
        observations=observations,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        nonfinite=nonfinite,
        actions=actions,
        raw_actions=raw_actions,
    )


def summarize_injection_outcome(
    *,
    nominal: RolloutResult,
    injected: RolloutResult,
    env_id: str = "Walker2d-v5",
    horizon: int,
    scalar_tau: float,
) -> dict[str, Any]:
    """Compute boundary, censoring, and paired-return outcome fields."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    nominal_obs = np.asarray(nominal.observations[1 : horizon + 1], dtype=np.float64)
    injected_obs = np.asarray(injected.observations[1 : horizon + 1], dtype=np.float64)
    if nominal_obs.shape != injected_obs.shape or nominal_obs.shape[0] != horizon:
        raise ValueError("nominal and injected observations must have matching H-step shape")

    finite_obs = np.all(np.isfinite(nominal_obs), axis=1) & np.all(np.isfinite(injected_obs), axis=1)
    deviations = np.linalg.norm(injected_obs - nominal_obs, axis=1)
    nominal_boundary_margin = health_boundary_distances(nominal_obs, env_id=env_id)
    injected_boundary_margin = health_boundary_distances(injected_obs, env_id=env_id)
    physics_boundary_crossed = finite_obs & (
        (deviations > nominal_boundary_margin) | (injected_boundary_margin <= 0.0)
    )

    nominal_environment_terminated = nominal.environment_terminated
    environment_terminated = injected.environment_terminated | nominal_environment_terminated
    classified = classify_rollout_censoring(
        physics_boundary_crossed=physics_boundary_crossed,
        environment_terminated=environment_terminated,
        horizon=horizon,
    )
    if np.any(nominal_environment_terminated):
        first_nominal = int(np.flatnonzero(nominal_environment_terminated)[0] + 1)
        if (
            not classified["physics_boundary_event"]
            or first_nominal < int(classified["time_to_boundary"])
        ):
            classified = {
                "physics_boundary_event": False,
                "time_to_boundary": first_nominal,
                "censored_at_horizon": False,
                "termination_reason": "nominal_environment_termination",
                "environment_termination": True,
                "paired_censoring_valid": False,
            }

    terminal_idx = max(0, min(int(classified["time_to_boundary"]), horizon) - 1)
    # This endpoint measures the signed health margin reached by the injected
    # trajectory. The nominal margin is used above only to define the paired
    # deviation boundary.
    finite_margins = injected_boundary_margin[np.isfinite(injected_boundary_margin)]
    min_margin = float(np.min(finite_margins)) if finite_margins.size else float("nan")
    return_drop = float(np.sum(nominal.rewards) - np.sum(injected.rewards))
    # Additive metric-aware endpoint support: the terminal deviation vector whose
    # Euclidean norm is the existing `terminal_deviation_norm`. Storing the vector
    # lets a metric-aware endpoint delta^T W delta be evaluated without re-running
    # rollouts; W = I reproduces the existing scalar exactly.
    terminal_deviation_vector = injected_obs[terminal_idx] - nominal_obs[terminal_idx]
    terminal_deviation_components = {
        f"terminal_deviation_vec_{index:02d}": float(value)
        for index, value in enumerate(terminal_deviation_vector)
    }
    return {
        **classified,
        "observation_deviation_event": bool(classified["physics_boundary_event"]),
        "time_to_observation_deviation": int(classified["time_to_boundary"]),
        "nominal_motion_tau": float("nan"),
        "min_health_boundary_margin": min_margin,
        "fixed_scalar_event_tau_0p10": bool(np.any(finite_obs & (deviations > scalar_tau))),
        "terminal_deviation_norm": float(deviations[terminal_idx]),
        "max_deviation_norm": float(np.max(deviations[finite_obs])) if np.any(finite_obs) else float("nan"),
        "terminal_observation_deviation_norm": float(deviations[terminal_idx]),
        "max_observation_deviation_norm": float(np.max(deviations[finite_obs])) if np.any(finite_obs) else float("nan"),
        "return_drop": return_drop,
        "nominal_return": float(np.sum(nominal.rewards)),
        "injected_return": float(np.sum(injected.rewards)),
        "nominal_environment_termination": bool(np.any(nominal_environment_terminated)),
        "injected_environment_termination": bool(np.any(injected.environment_terminated)),
        **terminal_deviation_components,
    }


def summarize_observation_deviation_outcome(
    *,
    nominal: RolloutResult,
    injected: RolloutResult,
    horizon: int,
    nominal_motion_tau: float,
    scalar_tau: float,
) -> dict[str, Any]:
    """Compute HalfCheetah finite-horizon observation-deviation outcomes."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if nominal_motion_tau <= 0.0:
        raise ValueError("nominal_motion_tau must be positive")
    nominal_obs = np.asarray(nominal.observations[1 : horizon + 1], dtype=np.float64)
    injected_obs = np.asarray(injected.observations[1 : horizon + 1], dtype=np.float64)
    if nominal_obs.shape != injected_obs.shape or nominal_obs.shape[0] != horizon:
        raise ValueError("nominal and injected observations must have matching H-step shape")

    finite_obs = np.all(np.isfinite(nominal_obs), axis=1) & np.all(np.isfinite(injected_obs), axis=1)
    deviations = np.linalg.norm(injected_obs - nominal_obs, axis=1)
    deviation_crossed = finite_obs & (deviations > nominal_motion_tau)

    nominal_environment_terminated = nominal.environment_terminated
    environment_terminated = injected.environment_terminated | nominal_environment_terminated
    classified = classify_rollout_censoring(
        physics_boundary_crossed=deviation_crossed,
        environment_terminated=environment_terminated,
        horizon=horizon,
    )
    if classified["termination_reason"] == "physics_boundary":
        classified["termination_reason"] = "observation_deviation"
    if np.any(nominal_environment_terminated):
        first_nominal = int(np.flatnonzero(nominal_environment_terminated)[0] + 1)
        if (
            not classified["physics_boundary_event"]
            or first_nominal < int(classified["time_to_boundary"])
        ):
            classified = {
                "physics_boundary_event": False,
                "time_to_boundary": first_nominal,
                "censored_at_horizon": False,
                "termination_reason": "nominal_environment_termination",
                "environment_termination": True,
                "paired_censoring_valid": False,
            }

    terminal_idx = max(0, min(int(classified["time_to_boundary"]), horizon) - 1)
    return_drop = float(np.sum(nominal.rewards) - np.sum(injected.rewards))
    terminal_deviation = float(deviations[terminal_idx])
    max_deviation = float(np.max(deviations[finite_obs])) if np.any(finite_obs) else float("nan")
    return {
        **classified,
        # Backward-compatible aliases let the existing paired-analysis script
        # handle HalfCheetah without conflating the stored task-specific fields.
        "observation_deviation_event": bool(classified["physics_boundary_event"]),
        "time_to_observation_deviation": int(classified["time_to_boundary"]),
        "nominal_motion_tau": float(nominal_motion_tau),
        "min_health_boundary_margin": float("nan"),
        "fixed_scalar_event_tau_0p10": bool(np.any(finite_obs & (deviations > scalar_tau))),
        "terminal_deviation_norm": terminal_deviation,
        "max_deviation_norm": max_deviation,
        "terminal_observation_deviation_norm": terminal_deviation,
        "max_observation_deviation_norm": max_deviation,
        "return_drop": return_drop,
        "nominal_return": float(np.sum(nominal.rewards)),
        "injected_return": float(np.sum(injected.rewards)),
        "nominal_environment_termination": bool(np.any(nominal_environment_terminated)),
        "injected_environment_termination": bool(np.any(injected.environment_terminated)),
    }


def add_pair_completion_flags(
    rows: list[dict[str, Any]],
    *,
    expected_conditions: tuple[str, ...] = INTERVENTION_CONDITIONS,
) -> None:
    expected = set(expected_conditions)
    groups: dict[tuple[str, int, int], list[int]] = {}
    for idx, row in enumerate(rows):
        key = (str(row["backend_id"]), int(row["state_id"]), int(row["injection_seed"]))
        groups.setdefault(key, []).append(idx)
    for indices in groups.values():
        outcomes = [rows[idx] for idx in indices]
        condition_set = {str(row["intervention_condition"]) for row in outcomes}
        complete_set = condition_set == expected and len(indices) == len(expected_conditions)
        complete_valid = complete_set and all(
            bool(outcome.get("paired_censoring_valid", False)) for outcome in outcomes
        )
        for idx in indices:
            rows[idx]["complete_condition_set"] = complete_set
            rows[idx]["complete_pair_censoring_valid"] = complete_valid
            # Keep the additive metric-aware columns strictly after every
            # pre-existing column so the CSV header stays a prefix-preserving
            # extension of the committed schema.
            for key in [k for k in rows[idx] if k.startswith("terminal_deviation_vec_")]:
                rows[idx][key] = rows[idx].pop(key)


def _population_memberships(row: dict[str, Any]) -> dict[str, bool]:
    valid = bool(row["valid_window"])
    margin = str(row["margin_bin"])
    submargin = str(row["margin_subbin"])
    return {
        "hopper_task_generality_primary": bool(
            row.get("hopper_task_generality_primary_candidate", False)
        ),
        "near_marginal_horizon_valid": valid and margin == "near_marginal",
        "mildly_unstable_horizon_valid": valid and submargin == "mildly_unstable",
        "extreme_unstable_horizon_valid": valid and submargin == "extreme_unstable",
        "unstable_horizon_valid": valid and margin == "unstable",
        "all_horizon_valid": valid,
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "row_count": len(rows),
        "condition_summary": {},
        "paired_real_minus_alignment_rotated": {},
    }
    backend_ids = sorted({str(row["backend_id"]) for row in rows})
    for backend_id in backend_ids:
        backend_rows = [row for row in rows if row["backend_id"] == backend_id]
        summary["condition_summary"][backend_id] = {}
        for population in POPULATIONS:
            pop_rows = [row for row in backend_rows if row.get(f"population_{population}", False)]
            summary["condition_summary"][backend_id][population] = {}
            for condition in INTERVENTION_CONDITIONS:
                selected = [row for row in pop_rows if row["intervention_condition"] == condition]
                event_values = np.asarray([bool(row["physics_boundary_event"]) for row in selected], dtype=bool)
                valid_values = np.asarray(
                    [bool(row["complete_pair_censoring_valid"]) for row in selected],
                    dtype=bool,
                )
                summary["condition_summary"][backend_id][population][condition] = {
                    "row_count": len(selected),
                    "complete_pair_censoring_valid_count": int(np.sum(valid_values)),
                    "physics_boundary_event_fraction": float(np.mean(event_values))
                    if event_values.size
                    else 0.0,
                    "environment_termination_count": int(
                        np.sum([bool(row["environment_termination"]) for row in selected])
                    ),
                    "time_to_boundary": _stats(
                        np.asarray([float(row["time_to_boundary"]) for row in selected], dtype=float)
                    ),
                    "terminal_deviation_norm": _stats(
                        np.asarray([float(row["terminal_deviation_norm"]) for row in selected], dtype=float)
                    ),
                    "return_drop": _stats(
                        np.asarray([float(row["return_drop"]) for row in selected], dtype=float)
                    ),
                }

        groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        for row in backend_rows:
            key = (int(row["state_id"]), int(row["injection_seed"]))
            groups.setdefault(key, {})[str(row["intervention_condition"])] = row
        summary["paired_real_minus_alignment_rotated"][backend_id] = {}
        for population in POPULATIONS:
            event_delta: list[float] = []
            time_delta: list[float] = []
            return_drop_delta: list[float] = []
            log10_energy_gap: list[float] = []
            complete_count = 0
            for conditions in groups.values():
                if "real" not in conditions or "alignment_rotated" not in conditions:
                    continue
                real = conditions["real"]
                rotated = conditions["alignment_rotated"]
                if not real.get(f"population_{population}", False):
                    continue
                if not bool(real.get("complete_pair_censoring_valid", False)):
                    continue
                complete_count += 1
                event_delta.append(
                    float(bool(real["physics_boundary_event"]))
                    - float(bool(rotated["physics_boundary_event"]))
                )
                time_delta.append(float(rotated["time_to_boundary"]) - float(real["time_to_boundary"]))
                return_drop_delta.append(float(real["return_drop"]) - float(rotated["return_drop"]))
                log10_energy_gap.append(float(real["alignment_rotation_log10_real_over_rotated_g_energy"]))
            summary["paired_real_minus_alignment_rotated"][backend_id][population] = {
                "complete_pair_count": complete_count,
                "event_delta_mean": float(np.mean(event_delta)) if event_delta else 0.0,
                "time_delta_alignment_minus_real": _stats(np.asarray(time_delta, dtype=float)),
                "return_drop_delta_real_minus_alignment": _stats(
                    np.asarray(return_drop_delta, dtype=float)
                ),
                "alignment_rotation_log10_real_over_rotated_g_energy": _stats(
                    np.asarray(log10_energy_gap, dtype=float)
                ),
            }
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty rollout table")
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


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    task_family = str(summary.get("task_family", "walker2d"))
    env_id = str(summary.get("env_id", "Walker2d-v5"))
    boundary_threshold = str(
        summary.get("runner_contract", {}).get(
            "boundary_threshold",
            f"state-specific {task_family} healthy-boundary observation-L2 margin",
        )
    )
    lines = [
        f"# {task_family.title()} Measured-Error Injection",
        "",
        f"- created_utc: {summary['created_utc']}",
        f"- env_id: {env_id}",
        f"- horizon: {summary['horizon']}",
        f"- populations: {', '.join(summary['populations'])}",
        f"- selected_start_state_count: {summary['selected_start_state_count']}",
        f"- row_count: {summary['rollout_summary']['row_count']}",
        "- injection contract: nominal-index error sequence, external action clip, shared FP32 nominal rollout",
        f"- boundary outcome: {boundary_threshold}",
        "- primary contrast: paired real minus alignment_rotated",
        "",
        "## Condition Outcomes",
        "",
        "| backend | population | condition | n | complete valid | event frac | env term | time p50 | terminal dev p90 | return drop p50 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display_populations = summary.get("populations", ["near_marginal_horizon_valid"])
    for backend_id, populations in summary["rollout_summary"]["condition_summary"].items():
        for population in display_populations:
            if population not in populations:
                continue
            for condition, row in populations[population].items():
                lines.append(
                    "| "
                    f"{backend_id} | {population} | {condition} | "
                    f"{row['row_count']} | "
                    f"{row['complete_pair_censoring_valid_count']} | "
                    f"{row['physics_boundary_event_fraction']:.6f} | "
                    f"{row['environment_termination_count']} | "
                    f"{row['time_to_boundary']['p50']:.3f} | "
                    f"{row['terminal_deviation_norm']['p90']:.6f} | "
                    f"{row['return_drop']['p50']:.6f} |"
                )
    lines.extend(
        [
            "",
            "## Paired Primary Contrast",
            "",
            "| backend | population | complete pairs | event delta | time delta p50 | time delta p90 | G gap p50 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for backend_id, populations in summary["rollout_summary"][
        "paired_real_minus_alignment_rotated"
    ].items():
        for population in display_populations:
            if population not in populations:
                continue
            row = populations[population]
            lines.append(
                "| "
                f"{backend_id} | {population} | "
                f"{row['complete_pair_count']} | "
                f"{row['event_delta_mean']:.6f} | "
                f"{row['time_delta_alignment_minus_real']['p50']:.3f} | "
                f"{row['time_delta_alignment_minus_real']['p90']:.3f} | "
                f"{row['alignment_rotation_log10_real_over_rotated_g_energy']['p50']:.6f} |"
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


def run_measured_error_injection(
    *,
    states_path: Path,
    env_id: str,
    env_kwargs: dict[str, object],
    controls_path: Path,
    predictor_table_path: Path,
    actor_weights_path: Path,
    actor_kind: str,
    action_scale_path: Path,
    output_dir: Path,
    horizon: int,
    populations: tuple[str, ...],
    injection_seeds: tuple[int, ...],
    backend_ids: tuple[str, ...],
    intervention_conditions: tuple[str, ...],
    selected_episode_ids: tuple[int, ...] | None,
    scalar_tau: float,
    outcome_mode: str,
    nominal_motion_tau: float | None,
    max_start_states: int | None,
    progress_interval: int,
) -> dict[str, Any]:
    try:
        import gymnasium as gym
    except ImportError as exc:  # pragma: no cover - exercised in environment preflight.
        raise RuntimeError("gymnasium[mujoco] is required for MuJoCo injection rollouts") from exc

    if outcome_mode not in {"healthy_boundary", "observation_deviation"}:
        raise ValueError(f"unknown outcome_mode: {outcome_mode}")
    if outcome_mode == "observation_deviation":
        if nominal_motion_tau is None or nominal_motion_tau <= 0.0:
            raise ValueError("nominal_motion_tau must be positive for observation_deviation mode")

    task_spec = mujoco_task_from_env_id(env_id)
    states = _load_states(states_path)
    controls = _load_controls(controls_path)
    states = _align_state_panel_to_controls(states=states, controls=controls)
    _validate_aligned_state_panels(states=states, controls=controls)
    predictor = _load_predictor_table(predictor_table_path)
    if not backend_ids:
        backend_ids = _backend_ids_from_controls(controls)

    action_low, action_high = _action_bounds(action_scale_path)
    actor_predictor = _load_actor_predictor(actor_kind, actor_weights_path)
    state_ids = np.asarray(states["state_id"], dtype=np.int64)
    episode_ids = np.asarray(states["episode_id"], dtype=np.int64)
    timesteps = np.asarray(states["t"], dtype=np.int64)
    observations = np.asarray(states["observation"], dtype=np.float64)
    valid_window = np.asarray(controls["valid_window_mask"], dtype=bool)
    margin_bin = np.asarray(controls["margin_bin"]).astype(str)
    margin_subbin = np.asarray(controls["margin_subbin"]).astype(str)
    selected = _selected_indices(
        controls,
        populations=populations,
        backend_ids=backend_ids,
        selected_episode_ids=selected_episode_ids,
        max_start_states=max_start_states,
    )
    if selected.size == 0:
        raise ValueError(f"no states selected for populations {populations}")

    for start_idx in selected:
        if not _validate_horizon_window(
            episode_ids=episode_ids,
            timesteps=timesteps,
            start_idx=int(start_idx),
            horizon=horizon,
        ):
            raise ValueError(f"selected state_id={int(state_ids[start_idx])} is not H-valid")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    env = gym.make(env_id, **env_kwargs)
    try:
        total_state_jobs = selected.size * len(injection_seeds)
        completed_state_jobs = 0
        for injection_seed in injection_seeds:
            for start_idx in selected:
                start_idx = int(start_idx)
                state_id = int(state_ids[start_idx])
                initial_observation = observations[start_idx]
                nominal = rollout_from_observation(
                    env=env,
                    env_id=env_id,
                    initial_observation=initial_observation,
                    actor_predictor=actor_predictor,
                    action_low=action_low,
                    action_high=action_high,
                    horizon=horizon,
                    seed=int(injection_seed),
                    error_sequence=None,
                )
                nominal_rollout_id = f"{task_spec.family}_fp32:{state_id}:{int(injection_seed)}:{horizon}"
                for backend_id in backend_ids:
                    predictor_row = predictor.get((backend_id, state_id))
                    if predictor_row is None:
                        raise ValueError(
                            f"predictor table missing backend_id={backend_id} state_id={state_id}"
                        )
                    alignment_prefix = f"{backend_id}_alignment_rotation_"
                    rotation_covariates = {
                        "alignment_rotation_rotated_over_real_g_energy": float(
                            controls[
                                f"{alignment_prefix}rotated_over_real_g_energy"
                            ][start_idx]
                        ),
                        "alignment_rotation_g_energy_reduction_fraction": float(
                            controls[
                                f"{alignment_prefix}g_energy_reduction_fraction"
                            ][start_idx]
                        ),
                        "alignment_rotation_log10_real_over_rotated_g_energy": float(
                            controls[
                                f"{alignment_prefix}log10_real_over_rotated_g_energy"
                            ][start_idx]
                        ),
                    }
                    for condition in intervention_conditions:
                        error_key = f"{backend_id}_{condition}_error"
                        rng_key = f"{backend_id}_{condition}_condition_rng_key"
                        source_key = f"{backend_id}_{condition}_control_source_state_id"
                        error_sequence = np.asarray(
                            controls[error_key][start_idx : start_idx + horizon],
                            dtype=np.float64,
                        )
                        injected = rollout_from_observation(
                            env=env,
                            env_id=env_id,
                            initial_observation=initial_observation,
                            actor_predictor=actor_predictor,
                            action_low=action_low,
                            action_high=action_high,
                            horizon=horizon,
                            seed=int(injection_seed),
                            error_sequence=error_sequence,
                        )
                        if outcome_mode == "observation_deviation":
                            outcome = summarize_observation_deviation_outcome(
                                nominal=nominal,
                                injected=injected,
                                horizon=horizon,
                                nominal_motion_tau=float(nominal_motion_tau),
                                scalar_tau=scalar_tau,
                            )
                        else:
                            outcome = summarize_injection_outcome(
                                nominal=nominal,
                                injected=injected,
                                env_id=env_id,
                                horizon=horizon,
                                scalar_tau=scalar_tau,
                            )
                        error_start = np.asarray(controls[error_key][start_idx], dtype=np.float64)
                        saturation_dim_count = int(
                            np.asarray(
                                controls.get(
                                    "saturation_dim_count",
                                    np.zeros_like(state_ids),
                                ),
                                dtype=np.int64,
                            )[start_idx]
                        )
                        effective_action_dim = int(
                            np.asarray(
                                controls.get(
                                    "effective_action_dim",
                                    np.full_like(state_ids, -1),
                                ),
                                dtype=np.int64,
                            )[start_idx]
                        )
                        if effective_action_dim < 0 and "nominal_saturated_dim" in controls:
                            effective_action_dim = int(
                                np.asarray(controls["nominal_saturated_dim"]).shape[1]
                                - saturation_dim_count
                            )
                        directional_identified = effective_action_dim >= MIN_DIRECTIONAL_ACTION_DIM
                        clip_killed_top_cosine = float(
                            np.asarray(
                                controls.get(
                                    f"{backend_id}_clip_killed_top_cosine",
                                    np.zeros_like(state_ids, dtype=np.float64),
                                ),
                                dtype=np.float64,
                            )[start_idx]
                        )
                        hopper_primary_candidate = bool(
                            np.asarray(
                                controls.get(
                                    f"{backend_id}_hopper_task_generality_primary_candidate",
                                    np.zeros_like(state_ids, dtype=bool),
                                ),
                                dtype=bool,
                            )[start_idx]
                        )
                        if not hopper_primary_candidate:
                            hopper_primary_candidate = bool(
                                bool(valid_window[start_idx])
                                and str(margin_bin[start_idx]) == "near_marginal"
                                and saturation_dim_count > 0
                                and clip_killed_top_cosine <= CLIP_HIGH_ANGLE_TOP_COSINE_MAX
                                and directional_identified
                            )
                        row: dict[str, Any] = {
                            "backend_id": backend_id,
                            "state_id": state_id,
                            "episode_id": int(episode_ids[start_idx]),
                            "t": int(timesteps[start_idx]),
                            "injection_seed": int(injection_seed),
                            "pair_id": f"{backend_id}:{state_id}:{int(injection_seed)}",
                            "intervention_condition": condition,
                            "condition_rng_key": str(controls[rng_key][start_idx]),
                            "nominal_rollout_id": nominal_rollout_id,
                            "initial_state_hash": _state_hash(initial_observation),
                            "valid_window": bool(valid_window[start_idx]),
                            "margin_bin": str(margin_bin[start_idx]),
                            "margin_subbin": str(margin_subbin[start_idx]),
                            "saturation_dim_count": saturation_dim_count,
                            "saturation_light": bool(saturation_dim_count == 0),
                            "saturation_heavy": bool(saturation_dim_count > 0),
                            "effective_action_dim": effective_action_dim,
                            "effective_action_dim_le1": bool(effective_action_dim <= 1),
                            "directional_identified": bool(directional_identified),
                            "clip_killed_top_cosine": clip_killed_top_cosine,
                            "clip_angle_stratum": _clip_angle_stratum(
                                clip_killed_top_cosine,
                                saturation_heavy=bool(saturation_dim_count > 0),
                            ),
                            "hopper_task_generality_primary_candidate": hopper_primary_candidate,
                            "local_spectral_radius": float(predictor_row["local_spectral_radius"]),
                            "physics_boundary_event": bool(outcome["physics_boundary_event"]),
                            "time_to_boundary": int(outcome["time_to_boundary"]),
                            "observation_deviation_event": bool(
                                outcome["observation_deviation_event"]
                            ),
                            "time_to_observation_deviation": int(
                                outcome["time_to_observation_deviation"]
                            ),
                            "censored_at_horizon": bool(outcome["censored_at_horizon"]),
                            "termination_reason": str(outcome["termination_reason"]),
                            "environment_termination": bool(outcome["environment_termination"]),
                            "paired_censoring_valid": bool(outcome["paired_censoring_valid"]),
                            "nominal_motion_tau": float(outcome["nominal_motion_tau"]),
                            "min_health_boundary_margin": float(
                                outcome["min_health_boundary_margin"]
                            ),
                            "fixed_scalar_event_tau_0p10": bool(
                                outcome["fixed_scalar_event_tau_0p10"]
                            ),
                            "terminal_deviation_norm": float(
                                outcome["terminal_deviation_norm"]
                            ),
                            "max_deviation_norm": float(outcome["max_deviation_norm"]),
                            "terminal_observation_deviation_norm": float(
                                outcome["terminal_observation_deviation_norm"]
                            ),
                            "max_observation_deviation_norm": float(
                                outcome["max_observation_deviation_norm"]
                            ),
                            "return_drop": float(outcome["return_drop"]),
                            "nominal_return": float(outcome["nominal_return"]),
                            "injected_return": float(outcome["injected_return"]),
                            "effective_sequence_coherent_energy": float(
                                predictor_row["effective_sequence_coherent_energy"]
                            ),
                            "effective_sequence_coherent_deviation_norm": float(
                                predictor_row["effective_sequence_coherent_deviation_norm"]
                            ),
                            "open_loop_action_mse": float(np.mean(error_start**2)),
                            "horizon_open_loop_action_mse_mean": float(np.mean(error_sequence**2)),
                            "clip_killed_energy_fraction": float(
                                predictor_row["clip_killed_energy_fraction"]
                            ),
                            "clip_killed_top_g_principal_angle_deg": float(
                                predictor_row["clip_killed_top_g_principal_angle_deg"]
                            ),
                            "nominal_gramian_state_id": state_id,
                            "control_source_state_id": int(controls[source_key][start_idx]),
                            "nominal_environment_termination": bool(
                                outcome["nominal_environment_termination"]
                            ),
                            "injected_environment_termination": bool(
                                outcome["injected_environment_termination"]
                            ),
                            **rotation_covariates,
                        }
                        for population, is_member in _population_memberships(row).items():
                            row[f"population_{population}"] = is_member
                        # Additive metric-aware endpoint support; absent in the
                        # observation-deviation outcome mode.
                        for key, value in outcome.items():
                            if key.startswith("terminal_deviation_vec_"):
                                row[key] = float(value)
                        rows.append(row)
                completed_state_jobs += 1
                if progress_interval > 0 and completed_state_jobs % progress_interval == 0:
                    print(
                        f"[{task_spec.family}-injection] completed {completed_state_jobs}/"
                        f"{total_state_jobs} state-seed jobs",
                        flush=True,
                    )
    finally:
        env.close()

    add_pair_completion_flags(rows, expected_conditions=intervention_conditions)
    output_stem = f"{task_spec.family}_measured_error_injection"
    rollout_table = output_dir / f"{output_stem}_table.csv"
    _write_csv(rollout_table, rows)
    rollout_summary = _summarize_rows(rows)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision": f"{task_spec.family}_measured_error_injection_run_complete",
        "simulator_versions": _simulator_versions(),
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "task_family": task_spec.family,
        "horizon": int(horizon),
        "scalar_tau": float(scalar_tau),
        "outcome_mode": outcome_mode,
        "nominal_motion_tau": (
            float(nominal_motion_tau) if nominal_motion_tau is not None else None
        ),
        "populations": list(populations),
        "injection_seeds": [int(seed) for seed in injection_seeds],
        "backend_ids": list(backend_ids),
        "intervention_conditions": list(intervention_conditions),
        "selected_episode_ids": (
            [int(value) for value in selected_episode_ids]
            if selected_episode_ids is not None
            else None
        ),
        "selected_start_state_count": int(selected.size),
        "runner_contract": {
            "alignment_rotated_reference": "nominal-index action_gramian from intervention_controls_arrays",
            "online_gramian_recomputed": False,
            "action_injection": "clip(pi_fp32(current_perturbed_obs) + e_condition[nominal_index], bounds)",
            "boundary_threshold": (
                f"finite-horizon observation-deviation tau={float(nominal_motion_tau):.6g}"
                if outcome_mode == "observation_deviation"
                else f"state-specific {task_spec.family} healthy-boundary observation-L2 margin"
            ),
            "outcome_mode": outcome_mode,
            "censoring": (
                "physics_boundary and H censoring are valid; non-boundary environment "
                "termination or nominal early termination invalidates primary paired deltas"
            ),
            "primary_pairing_unit": "backend_id x state_id x injection_seed",
        },
        "inputs": {
            "states_path": states_path,
            "states_hash": _sha256_file(states_path),
            "controls_path": controls_path,
            "controls_hash": _sha256_file(controls_path),
            "predictor_table_path": predictor_table_path,
            "predictor_table_hash": _sha256_file(predictor_table_path),
            "actor_weights_path": actor_weights_path,
            "actor_weights_hash": _sha256_file(actor_weights_path),
            "actor_kind": actor_kind,
            "action_scale_path": action_scale_path,
            "action_scale_hash": _sha256_file(action_scale_path),
        },
        "outputs": {
            "rollout_table_path": rollout_table,
            "rollout_table_hash": _sha256_file(rollout_table),
            "summary_path": output_dir / f"{output_stem}_summary.json",
            "summary_markdown_path": output_dir / f"{output_stem}_summary.md",
        },
        "rollout_summary": rollout_summary,
    }
    summary_path = output_dir / f"{output_stem}_summary.json"
    markdown_path = output_dir / f"{output_stem}_summary.md"
    summary["outputs"]["summary_path"] = summary_path
    summary["outputs"]["summary_markdown_path"] = markdown_path
    _write_markdown(markdown_path, summary)
    summary["outputs"]["summary_markdown_hash"] = _sha256_file(markdown_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    # Do not embed summary_hash in the JSON file itself; that would make the
    # reported hash stale after the final write. Return it for callers instead.
    summary["outputs"]["summary_hash"] = _sha256_file(summary_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="Walker2d-v5")
    parser.add_argument("--env-kwarg", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--states-path", type=Path, default=DEFAULT_STATES_PATH)
    parser.add_argument("--controls-path", type=Path, default=DEFAULT_CONTROLS_PATH)
    parser.add_argument("--predictor-table-path", type=Path, default=DEFAULT_PREDICTOR_TABLE_PATH)
    parser.add_argument(
        "--actor-kind",
        choices=("relu_npz", "sb3_sac"),
        default="relu_npz",
        help="Actor execution contract for the rollout policy.",
    )
    parser.add_argument(
        "--actor-weights-path",
        "--actor-path",
        dest="actor_weights_path",
        type=Path,
        default=DEFAULT_ACTOR_WEIGHTS_PATH,
    )
    parser.add_argument("--action-scale-path", type=Path, default=DEFAULT_ACTION_SCALE_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs/walker2d_measured_error_injection_2026-06-16",
    )
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument(
        "--populations",
        default="near_marginal_horizon_valid,mildly_unstable_horizon_valid",
        help=f"Comma-separated subset of: {', '.join(POPULATIONS)}",
    )
    parser.add_argument("--injection-seeds", default="0")
    parser.add_argument("--backend-id", action="append", default=[])
    parser.add_argument(
        "--conditions",
        default=",".join(INTERVENTION_CONDITIONS),
        help=f"Comma-separated subset of: {', '.join(INTERVENTION_CONDITIONS)}",
    )
    parser.add_argument(
        "--episode-ids",
        default="",
        help="Optional comma-separated nominal episode IDs; empty selects all.",
    )
    parser.add_argument("--scalar-tau", type=float, default=0.10)
    parser.add_argument(
        "--outcome-mode",
        choices=("healthy_boundary", "observation_deviation"),
        default="healthy_boundary",
        help=(
            "healthy_boundary uses task health margins; observation_deviation "
            "uses --nominal-motion-tau as a fixed finite-horizon observation-L2 threshold."
        ),
    )
    parser.add_argument(
        "--nominal-motion-tau",
        type=float,
        default=None,
        help="Required positive observation-L2 threshold for observation_deviation mode.",
    )
    parser.add_argument("--max-start-states", type=int, default=None)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional convenience cap; converted to a start-state cap across backends and seeds.",
    )
    parser.add_argument("--progress-interval", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    populations = _parse_population_list(args.populations)
    injection_seeds = _parse_seed_list(args.injection_seeds)
    intervention_conditions = _parse_condition_list(args.conditions)
    selected_episode_ids = _parse_episode_id_list(args.episode_ids)
    backend_ids = tuple(args.backend_id)
    max_start_states = args.max_start_states
    if args.max_pairs is not None:
        if args.max_pairs <= 0:
            parser.error("--max-pairs must be positive")
        backend_count = max(1, len(backend_ids))
        if not backend_ids:
            controls = _load_controls(args.controls_path)
            backend_count = len(_backend_ids_from_controls(controls))
        max_start_states_from_pairs = max(1, args.max_pairs // (backend_count * len(injection_seeds)))
        max_start_states = (
            max_start_states_from_pairs
            if max_start_states is None
            else min(max_start_states, max_start_states_from_pairs)
        )
    summary = run_measured_error_injection(
        states_path=args.states_path,
        env_id=args.env_id,
        env_kwargs=_parse_env_kwargs(args.env_kwarg),
        controls_path=args.controls_path,
        predictor_table_path=args.predictor_table_path,
        actor_weights_path=args.actor_weights_path,
        actor_kind=args.actor_kind,
        action_scale_path=args.action_scale_path,
        output_dir=args.output_dir,
        horizon=args.horizon,
        populations=populations,
        injection_seeds=injection_seeds,
        backend_ids=backend_ids,
        intervention_conditions=intervention_conditions,
        selected_episode_ids=selected_episode_ids,
        scalar_tau=args.scalar_tau,
        outcome_mode=args.outcome_mode,
        nominal_motion_tau=args.nominal_motion_tau,
        max_start_states=max_start_states,
        progress_interval=args.progress_interval,
    )
    print(json.dumps(summary["rollout_summary"]["paired_real_minus_alignment_rotated"], indent=2))
    print(f"wrote {summary['outputs']['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
