#!/usr/bin/env python3
"""Run Fetch goal-task online backend-runtime rollout audits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.run_fetch_goal_measured_error_injection import (  # noqa: E402
    BackendSpec,
    FetchState,
    Rollout,
    _active_window_mask,
    _coherent_energy,
    _condition_errors,
    _load_backend_actions,
    _load_policy_model,
    _load_states,
    _outcome_fields,
    _predict_action,
    _read_action_bounds,
    _set_fetch_state,
    _snapshot,
    _threshold_label,
    _valid_window_mask,
    rollout,
    terminal_achieved_goal_maps,
)
from scripts.run_online_backend_rollout_sanity import (  # noqa: E402
    RemoteBackendConfig,
    RemoteBatchPredictor,
    _sha256_file,
    _wilson_ci,
)


DEFAULT_ROOT = (
    REPO_ROOT
    / "runs"
    / "fetchpush_robotics_a5000"
    / "seed9400"
    / "bc_student_std_512_standardized_io"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "fetchpush_online_backend_rollout_2026-06-30"
DEFAULT_DOC_DIR = REPO_ROOT / "docs" / "fetchpush_online_backend_rollout" / "2026-06-30_attempt-201"
CONDITIONS = (
    "fp32_policy",
    "alignment_rotated_injection",
    "nominal_index_real_injection",
    "online_backend_policy",
)


FETCHPUSH_BACKENDS: dict[str, RemoteBackendConfig] = {
    "edgetpu_int8": RemoteBackendConfig(
        backend_id="edgetpu_int8",
        runtime="edgetpu_tflite",
        host="chans@192.168.50.8",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="/home/chans/research-worker-kit/.venv_coral39/bin/python",
        remote_model_path=(
            "runs/fetchpush_robotics_a5000/seed9400/"
            "bc_student_std_512_standardized_io/tflite_int8/"
            "fetchpush_bc_student_std512_standardized_io_full_int8_edgetpu.tflite"
        ),
        remote_work_dir="/tmp/aep_fetchpush_online_backend",
        input_key="observation",
        delegate_library="/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
        delegate_device="usb",
    ),
    "hailo_int8": RemoteBackendConfig(
        backend_id="hailo_int8",
        runtime="hailo_hef",
        host="chans@192.168.50.151",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="python3",
        remote_model_path=(
            "runs/fetchpush_robotics_a5000/seed9400/"
            "bc_student_std_512_standardized_io/hailo_compile/"
            "aep_fetchpush_bc_student_std512_standardized_io_seed9400.hef"
        ),
        remote_work_dir="/tmp/aep_fetchpush_online_backend",
        input_key="observation",
        batch_size=64,
        interface="pcie",
    ),
}


class StandardizedRemotePredictor:
    def __init__(
        self,
        predictor: RemoteBatchPredictor,
        *,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.predictor = predictor
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, -1)

    def __call__(self, raw_flat_observations: np.ndarray, state_ids: np.ndarray, step: int) -> np.ndarray:
        raw = np.asarray(raw_flat_observations, dtype=np.float32)
        standardized = (raw - self.mean) / self.std
        return self.predictor(standardized, state_ids, step)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _parse_backend_list(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(parsed).difference(FETCHPUSH_BACKENDS))
    if unknown:
        raise ValueError(f"unknown FetchPush backend ids: {unknown}")
    if not parsed:
        raise ValueError("at least one backend is required")
    return parsed


def _parse_thresholds(value: str) -> tuple[float, ...]:
    parsed = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("at least one threshold is required")
    if any(item <= 0.0 for item in parsed):
        raise ValueError("thresholds must be positive")
    return parsed


def _load_standardization(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    mean = np.asarray(loaded["mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(loaded["std"], dtype=np.float32).reshape(-1)
    if mean.shape != std.shape:
        raise ValueError(f"{path}: mean/std shapes differ")
    if np.any(std <= 0.0):
        raise ValueError(f"{path}: std must be positive")
    return mean, std, loaded


def _raw_observation(env: Any) -> dict[str, np.ndarray]:
    return env.unwrapped._get_obs()


def _flat(raw: dict[str, np.ndarray]) -> np.ndarray:
    from aep.robotics import flatten_fetch_observation

    return np.asarray(flatten_fetch_observation(raw), dtype=np.float64).reshape(-1)


def _goal_distance(raw: dict[str, np.ndarray]) -> float:
    achieved = np.asarray(raw["achieved_goal"], dtype=np.float64).reshape(-1)
    desired = np.asarray(raw["desired_goal"], dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(achieved - desired))


def _make_empty_rollout(
    *,
    count: int,
    horizon: int,
    obs_dim: int,
    achieved_dim: int,
    action_dim: int,
    qpos_dim: int,
    qvel_dim: int,
) -> Rollout:
    return Rollout(
        flat_observation=np.full((count, horizon + 1, obs_dim), np.nan, dtype=np.float64),
        achieved_goal=np.full((count, horizon + 1, achieved_dim), np.nan, dtype=np.float64),
        desired_goal=np.full((count, horizon + 1, achieved_dim), np.nan, dtype=np.float64),
        goal_distance=np.full((count, horizon + 1), np.nan, dtype=np.float64),
        rewards=np.zeros((count, horizon), dtype=np.float64),
        terminated=np.zeros((count, horizon), dtype=bool),
        truncated=np.zeros((count, horizon), dtype=bool),
        raw_actions=np.full((count, horizon, action_dim), np.nan, dtype=np.float64),
        actions=np.full((count, horizon, action_dim), np.nan, dtype=np.float64),
        intended_errors=np.zeros((count, horizon, action_dim), dtype=np.float64),
        actual_deltas=np.zeros((count, horizon, action_dim), dtype=np.float64),
        qpos=np.full((count, horizon + 1, qpos_dim), np.nan, dtype=np.float64),
        qvel=np.full((count, horizon + 1, qvel_dim), np.nan, dtype=np.float64),
        goal=np.full((count, horizon + 1, achieved_dim), np.nan, dtype=np.float64),
    )


def _record_batch_state(result: Rollout, row: int, step: int, env: Any, raw: dict[str, np.ndarray]) -> None:
    result.flat_observation[row, step] = _flat(raw)
    result.achieved_goal[row, step] = np.asarray(raw["achieved_goal"], dtype=np.float64).reshape(-1)
    result.desired_goal[row, step] = np.asarray(raw["desired_goal"], dtype=np.float64).reshape(-1)
    result.goal_distance[row, step] = _goal_distance(raw)
    state = _snapshot(env)
    result.qpos[row, step] = state.qpos
    result.qvel[row, step] = state.qvel
    result.goal[row, step] = state.goal


def _batch_rollout(
    *,
    env: Any,
    model: Any,
    initial_states: list[FetchState],
    state_ids: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
    seed: int,
    condition: str,
    error_sequences: np.ndarray | None = None,
    backend_predictor: StandardizedRemotePredictor | None = None,
) -> Rollout:
    count = len(initial_states)
    if count == 0:
        raise ValueError("empty initial state list")
    raw0 = _set_fetch_state(env, initial_states[0], seed=seed)
    obs_dim = int(_flat(raw0).shape[0])
    achieved_dim = int(np.asarray(raw0["achieved_goal"]).reshape(-1).shape[0])
    action_dim = int(action_low.shape[0])
    result = _make_empty_rollout(
        count=count,
        horizon=horizon,
        obs_dim=obs_dim,
        achieved_dim=achieved_dim,
        action_dim=action_dim,
        qpos_dim=int(env.unwrapped.data.qpos.shape[0]),
        qvel_dim=int(env.unwrapped.data.qvel.shape[0]),
    )
    if error_sequences is None:
        errors = np.zeros((count, horizon, action_dim), dtype=np.float64)
    else:
        errors = np.asarray(error_sequences, dtype=np.float64)
        if errors.shape != (count, horizon, action_dim):
            raise ValueError(
                f"error_sequences must have shape {(count, horizon, action_dim)}, got {errors.shape}"
            )

    active = np.ones(count, dtype=bool)
    for row, state in enumerate(initial_states):
        raw = _set_fetch_state(env, state, seed=seed)
        _record_batch_state(result, row, 0, env, raw)
    for step in range(horizon):
        active_indices = np.flatnonzero(active)
        if active_indices.size == 0:
            for row in range(count):
                for fill in range(step + 1, horizon + 1):
                    result.flat_observation[row, fill] = result.flat_observation[row, step]
                    result.achieved_goal[row, fill] = result.achieved_goal[row, step]
                    result.desired_goal[row, fill] = result.desired_goal[row, step]
                    result.goal_distance[row, fill] = result.goal_distance[row, step]
                    result.qpos[row, fill] = result.qpos[row, step]
                    result.qvel[row, fill] = result.qvel[row, step]
                    result.goal[row, fill] = result.goal[row, step]
            break
        if condition == "online_backend_policy":
            if backend_predictor is None:
                raise ValueError("backend_predictor is required for online backend rollout")
            raw_backend = backend_predictor(
                result.flat_observation[active_indices, step],
                np.asarray(state_ids[active_indices], dtype=np.int64),
                step,
            )
            backend_by_row = {int(row): raw_backend[pos] for pos, row in enumerate(active_indices)}
        else:
            backend_by_row = {}
        for row in range(count):
            if not active[row]:
                result.flat_observation[row, step + 1] = result.flat_observation[row, step]
                result.achieved_goal[row, step + 1] = result.achieved_goal[row, step]
                result.desired_goal[row, step + 1] = result.desired_goal[row, step]
                result.goal_distance[row, step + 1] = result.goal_distance[row, step]
                result.qpos[row, step + 1] = result.qpos[row, step]
                result.qvel[row, step + 1] = result.qvel[row, step]
                result.goal[row, step + 1] = result.goal[row, step]
                continue
            env.unwrapped.goal = result.goal[row, step].copy()
            env.unwrapped.data.qpos[:] = result.qpos[row, step]
            env.unwrapped.data.qvel[:] = result.qvel[row, step]
            env.unwrapped._mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)

            fp32_raw = _predict_action(model, result.flat_observation[row, step])
            fp32_applied = np.clip(fp32_raw, action_low, action_high)
            if condition == "online_backend_policy":
                raw_action = np.asarray(backend_by_row[row], dtype=np.float64).reshape(-1)
                action = np.clip(raw_action, action_low, action_high)
                intended_error = raw_action - fp32_raw
            elif condition == "fp32_policy":
                raw_action = fp32_raw
                action = fp32_applied
                intended_error = np.zeros_like(fp32_raw)
            else:
                raw_action = fp32_raw
                intended_error = errors[row, step]
                action = np.clip(fp32_raw + intended_error, action_low, action_high)
            result.raw_actions[row, step] = raw_action
            result.actions[row, step] = action
            result.intended_errors[row, step] = intended_error
            result.actual_deltas[row, step] = action - fp32_applied

            raw_next, reward, term, trunc, _info = env.unwrapped.step(action)
            result.rewards[row, step] = float(reward)
            result.terminated[row, step] = bool(term)
            result.truncated[row, step] = bool(trunc)
            _record_batch_state(result, row, step + 1, env, raw_next)
            if term or trunc:
                active[row] = False
                for fill in range(step + 2, horizon + 1):
                    result.flat_observation[row, fill] = result.flat_observation[row, step + 1]
                    result.achieved_goal[row, fill] = result.achieved_goal[row, step + 1]
                    result.desired_goal[row, fill] = result.desired_goal[row, step + 1]
                    result.goal_distance[row, fill] = result.goal_distance[row, step + 1]
                    result.qpos[row, fill] = result.qpos[row, step + 1]
                    result.qvel[row, fill] = result.qvel[row, step + 1]
                    result.goal[row, fill] = result.goal[row, step + 1]
    return result


def _slice_rollout(result: Rollout, row: int) -> Rollout:
    return Rollout(
        flat_observation=result.flat_observation[row],
        achieved_goal=result.achieved_goal[row],
        desired_goal=result.desired_goal[row],
        goal_distance=result.goal_distance[row],
        rewards=result.rewards[row],
        terminated=result.terminated[row],
        truncated=result.truncated[row],
        raw_actions=result.raw_actions[row],
        actions=result.actions[row],
        intended_errors=result.intended_errors[row],
        actual_deltas=result.actual_deltas[row],
        qpos=result.qpos[row],
        qvel=result.qvel[row],
        goal=result.goal[row],
    )


def _episode_cluster_mean_ci(
    values: np.ndarray,
    episodes: np.ndarray,
    *,
    seed: int,
    reps: int,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    cluster = np.asarray(episodes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    estimate = float(np.mean(arr))
    unique = np.unique(cluster)
    if reps <= 0 or unique.size <= 1:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    by_episode = {episode: np.flatnonzero(cluster == episode) for episode in unique}
    boot = np.empty(reps, dtype=np.float64)
    for idx in range(reps):
        sampled = rng.choice(unique, size=unique.size, replace=True)
        sampled_indices = np.concatenate([by_episode[episode] for episode in sampled])
        boot[idx] = float(np.mean(arr[sampled_indices]))
    return estimate, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _online_nominal_cosine(
    *,
    online: Rollout,
    row: int,
    nominal_error_sequence: np.ndarray,
    model: Any,
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
) -> dict[str, float | int]:
    cosines: list[float] = []
    for step in range(horizon):
        obs = online.flat_observation[row, step]
        backend_action = online.actions[row, step]
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(backend_action)):
            continue
        fp32_raw = _predict_action(model, obs)
        fp32_action = np.clip(fp32_raw, action_low, action_high)
        online_effective = backend_action - fp32_action
        nominal_effective = np.asarray(nominal_error_sequence[step], dtype=np.float64)
        denom = float(np.linalg.norm(online_effective) * np.linalg.norm(nominal_effective))
        if denom <= 1.0e-12:
            continue
        cos = float(np.dot(online_effective, nominal_effective) / denom)
        if np.isfinite(cos):
            cosines.append(max(-1.0, min(1.0, cos)))
    if not cosines:
        return {
            "online_nominal_error_cosine_step_count": 0,
            "online_nominal_error_cosine_mean": float("nan"),
            "online_nominal_error_cosine_p50": float("nan"),
            "online_nominal_error_cosine_min": float("nan"),
        }
    values = np.asarray(cosines, dtype=np.float64)
    return {
        "online_nominal_error_cosine_step_count": int(values.size),
        "online_nominal_error_cosine_mean": float(np.mean(values)),
        "online_nominal_error_cosine_p50": float(np.quantile(values, 0.50)),
        "online_nominal_error_cosine_min": float(np.min(values)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _summarize_conditions(rows: list[dict[str, Any]], thresholds: tuple[float, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["backend_id"]), str(row["condition"])), []).append(row)
    out: list[dict[str, Any]] = []
    for (backend_id, condition), group in sorted(groups.items()):
        row: dict[str, Any] = {
            "backend_id": backend_id,
            "condition": condition,
            "row_count": len(group),
            "episode_count": int(len({int(item["episode_id"]) for item in group})),
            "terminal_goal_distance_delta_p50": float(
                np.quantile([float(item["terminal_goal_distance_delta"]) for item in group], 0.50)
            ),
            "terminal_goal_distance_delta_mean": float(
                np.mean([float(item["terminal_goal_distance_delta"]) for item in group])
            ),
            "max_achieved_goal_deviation_p50": float(
                np.quantile([float(item["max_achieved_goal_deviation"]) for item in group], 0.50)
            ),
            "max_achieved_goal_deviation_mean": float(
                np.mean([float(item["max_achieved_goal_deviation"]) for item in group])
            ),
            "max_achieved_goal_deviation_p90": float(
                np.quantile([float(item["max_achieved_goal_deviation"]) for item in group], 0.90)
            ),
            "return_drop_mean": float(np.mean([float(item["return_drop"]) for item in group])),
        }
        online_cos = np.asarray(
            [
                float(item["online_nominal_error_cosine_mean"])
                for item in group
                if np.isfinite(float(item["online_nominal_error_cosine_mean"]))
            ],
            dtype=np.float64,
        )
        row["online_nominal_error_cosine_mean"] = float(np.mean(online_cos)) if online_cos.size else float("nan")
        for tau in thresholds:
            label = _threshold_label(tau)
            for endpoint in ("achieved_goal_deviation_event", "goal_distance_degradation_event"):
                key = f"{endpoint}_tau_{label}"
                events = np.asarray([bool(item[key]) for item in group], dtype=bool)
                count = int(np.sum(events))
                ci_low, ci_high = _wilson_ci(count, len(group))
                row[f"{key}_fraction"] = float(np.mean(events)) if events.size else float("nan")
                row[f"{key}_ci_low"] = ci_low
                row[f"{key}_ci_high"] = ci_high
                row[f"{key}_count"] = count
        out.append(row)
    return out


def _paired_contrasts(
    rows: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...],
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["backend_id"]), int(row["state_id"]))
        by_key.setdefault(key, {})[str(row["condition"])] = row
    contrasts = (
        ("nominal_index_real_injection", "alignment_rotated_injection", "injection_real_minus_rotated"),
        ("online_backend_policy", "fp32_policy", "online_minus_fp32"),
        ("online_backend_policy", "nominal_index_real_injection", "online_minus_real_injection"),
        ("online_backend_policy", "alignment_rotated_injection", "online_minus_rotated"),
    )
    out: list[dict[str, Any]] = []
    seed_offset = 0
    for backend_id in sorted({key[0] for key in by_key}):
        state_groups = [conditions for (backend, _sid), conditions in by_key.items() if backend == backend_id]
        for left_condition, right_condition, contrast_name in contrasts:
            pairs = [
                conditions
                for conditions in state_groups
                if left_condition in conditions and right_condition in conditions
            ]
            if not pairs:
                continue
            episodes = np.asarray([int(pair[left_condition]["episode_id"]) for pair in pairs], dtype=np.int64)
            for tau in thresholds:
                label = _threshold_label(tau)
                for endpoint in ("achieved_goal_deviation_event", "goal_distance_degradation_event"):
                    key = f"{endpoint}_tau_{label}"
                    left = np.asarray([bool(pair[left_condition][key]) for pair in pairs], dtype=np.float64)
                    right = np.asarray([bool(pair[right_condition][key]) for pair in pairs], dtype=np.float64)
                    estimate, ci_low, ci_high = _episode_cluster_mean_ci(
                        left - right,
                        episodes,
                        seed=bootstrap_seed + seed_offset,
                        reps=bootstrap_reps,
                    )
                    seed_offset += 1
                    out.append(
                        {
                            "backend_id": backend_id,
                            "contrast": contrast_name,
                            "left_condition": left_condition,
                            "right_condition": right_condition,
                            "endpoint": endpoint,
                            "threshold_m": float(tau),
                            "pair_count": len(pairs),
                            "episode_count": int(np.unique(episodes).size),
                            "left_event_fraction": float(np.mean(left)),
                            "right_event_fraction": float(np.mean(right)),
                            "paired_event_delta": estimate,
                            "paired_event_delta_ci_low": ci_low,
                            "paired_event_delta_ci_high": ci_high,
                            "bootstrap_unit": "episode_id",
                            "bootstrap_reps": int(bootstrap_reps),
                        }
                    )
            for metric in ("max_achieved_goal_deviation", "terminal_goal_distance_delta"):
                left_values = np.asarray([float(pair[left_condition][metric]) for pair in pairs], dtype=np.float64)
                right_values = np.asarray([float(pair[right_condition][metric]) for pair in pairs], dtype=np.float64)
                estimate, ci_low, ci_high = _episode_cluster_mean_ci(
                    left_values - right_values,
                    episodes,
                    seed=bootstrap_seed + seed_offset,
                    reps=bootstrap_reps,
                )
                seed_offset += 1
                out.append(
                    {
                        "backend_id": backend_id,
                        "contrast": contrast_name,
                        "left_condition": left_condition,
                        "right_condition": right_condition,
                        "endpoint": metric,
                        "threshold_m": float("nan"),
                        "pair_count": len(pairs),
                        "episode_count": int(np.unique(episodes).size),
                        "left_event_fraction": float("nan"),
                        "right_event_fraction": float("nan"),
                        "paired_event_delta": estimate,
                        "paired_event_delta_ci_low": ci_low,
                        "paired_event_delta_ci_high": ci_high,
                        "bootstrap_unit": "episode_id",
                        "bootstrap_reps": int(bootstrap_reps),
                    }
                )
    return out


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "NA"
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}"


def _write_markdown(
    path: Path,
    *,
    condition_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    primary_tau: float,
) -> None:
    label = _threshold_label(primary_tau)
    lines = [
        "# FetchPush Online Backend-Runtime Rollout",
        "",
        "Endpoint family: finite-horizon goal-deviation surrogate, not a health-boundary endpoint.",
        "Backend contract: host-standardized raw flat Fetch observation before compiled actor inference.",
        "",
        "## Condition Summary",
        "",
        "| backend | condition | n | episodes | achieved-dev event | goal-distance event | max achieved dev mean | terminal goal delta mean | online cosine |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in condition_rows:
        achieved_key = f"achieved_goal_deviation_event_tau_{label}_fraction"
        goal_key = f"goal_distance_degradation_event_tau_{label}_fraction"
        lines.append(
            "| "
            f"{row['backend_id']} | {row['condition']} | {row['row_count']} | {row['episode_count']} | "
            f"{_fmt(row[achieved_key])} | {_fmt(row[goal_key])} | "
            f"{_fmt(row['max_achieved_goal_deviation_mean'], 4)} | "
            f"{_fmt(row['terminal_goal_distance_delta_mean'], 4)} | "
            f"{_fmt(row['online_nominal_error_cosine_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Paired Contrasts",
            "",
            "| backend | contrast | endpoint | threshold | n | episodes | left frac | right frac | delta [95% episode CI] |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    primary_rows = [
        row
        for row in contrast_rows
        if (
            str(row["endpoint"]) in {"achieved_goal_deviation_event", "goal_distance_degradation_event"}
            and abs(float(row["threshold_m"]) - primary_tau) < 1.0e-12
        )
        or str(row["endpoint"]) in {"max_achieved_goal_deviation", "terminal_goal_distance_delta"}
    ]
    for row in primary_rows:
        threshold = "" if not np.isfinite(float(row["threshold_m"])) else _fmt(row["threshold_m"], 2)
        lines.append(
            "| "
            f"{row['backend_id']} | {row['contrast']} | {row['endpoint']} | {threshold} | "
            f"{row['pair_count']} | {row['episode_count']} | "
            f"{_fmt(row['left_event_fraction'])} | {_fmt(row['right_event_fraction'])} | "
            f"{_fmt(row['paired_event_delta'], 4)} "
            f"[{_fmt(row['paired_event_delta_ci_low'], 4)}, {_fmt(row['paired_event_delta_ci_high'], 4)}] |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Contract",
            "",
            "- This is a capped MuJoCo audit with backend-runtime policy inference, not product-level hardware-in-loop validation.",
            "- The primary endpoint is max achieved-goal deviation over the horizon.",
            "- The secondary endpoint is terminal goal-distance degradation.",
            "- Qualitative agreement means online backend-runtime rollout moves the goal-deviation endpoint in the same direction as nominal-index real injection.",
            "",
            "## Manifest",
            "",
            "```json",
            json.dumps(manifest, indent=2, sort_keys=True, default=_json_default),
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_fetchpush_online_rollout(
    *,
    states_path: Path,
    model_path: Path,
    model_kind: str,
    action_scale_path: Path,
    normalization_path: Path,
    output_dir: Path,
    doc_dir: Path,
    backend_ids: tuple[str, ...],
    horizon: int,
    thresholds: tuple[float, ...],
    selected_population: str,
    movement_threshold: float,
    contact_threshold: float,
    fd_step: float,
    seed: int,
    control_seed: int,
    max_start_states: int | None,
    bootstrap_reps: int,
    bootstrap_seed: int,
    progress_interval: int,
) -> dict[str, Any]:
    from aep.robotics import make_fetch_goal_env
    from scripts.build_walker2d_intervention_controls import (
        condition_rng_key,
        gaussian_matched_mse_errors,
        shuffled_same_norm_errors,
    )

    states = _load_states(states_path)
    state_ids = np.asarray(states["state_id"], dtype=np.int64)
    episode_ids = np.asarray(states["episode_id"], dtype=np.int64)
    timesteps = np.asarray(states["t"], dtype=np.int64)
    pi_fp32 = np.asarray(states["pi_fp32"], dtype=np.float64)
    model = _load_policy_model(model_path, model_kind)
    action_low, action_high = _read_action_bounds(action_scale_path)
    mean, std, normalization = _load_standardization(normalization_path)

    valid = _valid_window_mask(states, horizon)
    active, active_rule = _active_window_mask(
        states,
        valid,
        horizon,
        movement_threshold,
        task_kind="push",
        contact_threshold=contact_threshold,
    )
    if selected_population == "active_horizon_valid":
        selected = np.flatnonzero(active)
    elif selected_population == "all_horizon_valid":
        selected = np.flatnonzero(valid)
    else:
        raise ValueError("--selected-population must be active_horizon_valid or all_horizon_valid")
    if max_start_states is not None:
        selected = selected[: int(max_start_states)]
    if selected.size == 0:
        raise ValueError(f"no selected FetchPush windows for {selected_population}")

    backend_specs = {
        "edgetpu_int8": BackendSpec(
            backend_id="edgetpu_int8",
            raw_path=DEFAULT_ROOT / "raw_backend_outputs" / "edgetpu_int8_repeat0.jsonl",
            repeat_id=0,
        ),
        "hailo_int8": BackendSpec(
            backend_id="hailo_int8",
            raw_path=DEFAULT_ROOT / "raw_backend_outputs" / "hailo_int8_repeat0.jsonl",
            repeat_id=0,
        ),
    }
    backend_errors: dict[str, np.ndarray] = {}
    shuffled_fields: dict[str, np.ndarray] = {}
    gaussian_fields: dict[str, np.ndarray] = {}
    raw_hashes: dict[str, str] = {}
    for backend_id in backend_ids:
        spec = backend_specs[backend_id]
        raw_ids, backend_actions = _load_backend_actions(spec)
        if not np.array_equal(raw_ids, state_ids):
            raise ValueError(f"{backend_id} raw dump state IDs do not align with state panel")
        raw_error = backend_actions - pi_fp32
        effective = np.clip(pi_fp32 + raw_error, action_low, action_high) - np.clip(
            pi_fp32,
            action_low,
            action_high,
        )
        backend_errors[backend_id] = effective
        shuffle_key = condition_rng_key(
            experiment_seed=control_seed,
            backend_id=backend_id,
            state_id="fetchpush_online_global_derangement",
            injection_seed=seed,
            intervention_condition="shuffled_same_norm",
        )
        gaussian_key = condition_rng_key(
            experiment_seed=control_seed,
            backend_id=backend_id,
            state_id="fetchpush_online_global_gaussian",
            injection_seed=seed,
            intervention_condition="gaussian_matched_mse",
        )
        shuffled_fields[backend_id], _sources = shuffled_same_norm_errors(
            effective,
            state_ids=state_ids,
            key=shuffle_key,
        )
        gaussian_fields[backend_id] = gaussian_matched_mse_errors(effective, key=gaussian_key)
        raw_hashes[backend_id] = _sha256_file(spec.raw_path)

    env = make_fetch_goal_env("FetchPushDense-v4")
    initial_states = [
        FetchState(
            qpos=np.asarray(states["qpos"][idx], dtype=np.float64),
            qvel=np.asarray(states["qvel"][idx], dtype=np.float64),
            goal=np.asarray(states["goal"][idx], dtype=np.float64),
        )
        for idx in selected
    ]

    real_sequences: dict[str, np.ndarray] = {}
    rotated_sequences: dict[str, np.ndarray] = {}
    clae_rows: dict[tuple[str, int], dict[str, float]] = {}
    try:
        for local_pos, start_idx in enumerate(selected):
            start_idx = int(start_idx)
            nominal = rollout(
                env=env,
                model=model,
                initial_state=initial_states[local_pos],
                action_low=action_low,
                action_high=action_high,
                horizon=horizon,
                seed=seed,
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
                seed=seed,
            )
            for backend_id in backend_ids:
                real_seq = backend_errors[backend_id][start_idx : start_idx + horizon].copy()
                rotated_seq = _condition_errors(
                    condition="alignment_rotated",
                    start_idx=start_idx,
                    horizon=horizon,
                    real_errors=backend_errors[backend_id],
                    shuffled_errors=shuffled_fields[backend_id],
                    gaussian_errors=gaussian_fields[backend_id],
                    terminal_maps=maps,
                )
                real_sequences.setdefault(
                    backend_id,
                    np.zeros((selected.size, horizon, action_low.shape[0]), dtype=np.float64),
                )[local_pos] = real_seq
                rotated_sequences.setdefault(
                    backend_id,
                    np.zeros((selected.size, horizon, action_low.shape[0]), dtype=np.float64),
                )[local_pos] = rotated_seq
                real_coh, real_inc, _real_norm = _coherent_energy(maps, real_seq)
                rot_coh, rot_inc, _rot_norm = _coherent_energy(maps, rotated_seq)
                clae_rows[(backend_id, local_pos)] = {
                    "real_coherent_clae": real_coh,
                    "rotated_coherent_clae": rot_coh,
                    "real_incoherent_clae": real_inc,
                    "rotated_incoherent_clae": rot_inc,
                    "rotated_over_real_coherent_clae": float(rot_coh / real_coh)
                    if real_coh > 1.0e-24
                    else 1.0,
                }
            if progress_interval > 0 and (local_pos + 1) % progress_interval == 0:
                print(
                    f"[fetchpush-online] built CLAE controls {local_pos + 1}/{selected.size}",
                    file=sys.stderr,
                    flush=True,
                )

        rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="aep_fetchpush_online_") as tmpdir:
            local_tmp = Path(tmpdir)
            for backend_id in backend_ids:
                remote = StandardizedRemotePredictor(
                    RemoteBatchPredictor(
                        FETCHPUSH_BACKENDS[backend_id],
                        local_tmp,
                        f"fetchpush_online_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{backend_id}",
                    ),
                    mean=mean,
                    std=std,
                )
                fp32 = _batch_rollout(
                    env=env,
                    model=model,
                    initial_states=initial_states,
                    state_ids=state_ids[selected],
                    action_low=action_low,
                    action_high=action_high,
                    horizon=horizon,
                    seed=seed,
                    condition="fp32_policy",
                )
                rotated = _batch_rollout(
                    env=env,
                    model=model,
                    initial_states=initial_states,
                    state_ids=state_ids[selected],
                    action_low=action_low,
                    action_high=action_high,
                    horizon=horizon,
                    seed=seed,
                    condition="alignment_rotated_injection",
                    error_sequences=rotated_sequences[backend_id],
                )
                real = _batch_rollout(
                    env=env,
                    model=model,
                    initial_states=initial_states,
                    state_ids=state_ids[selected],
                    action_low=action_low,
                    action_high=action_high,
                    horizon=horizon,
                    seed=seed,
                    condition="nominal_index_real_injection",
                    error_sequences=real_sequences[backend_id],
                )
                online = _batch_rollout(
                    env=env,
                    model=model,
                    initial_states=initial_states,
                    state_ids=state_ids[selected],
                    action_low=action_low,
                    action_high=action_high,
                    horizon=horizon,
                    seed=seed,
                    condition="online_backend_policy",
                    backend_predictor=remote,
                )
                condition_rollouts = {
                    "fp32_policy": fp32,
                    "alignment_rotated_injection": rotated,
                    "nominal_index_real_injection": real,
                    "online_backend_policy": online,
                }
                for local_pos, start_idx in enumerate(selected):
                    nominal_slice = _slice_rollout(fp32, local_pos)
                    online_cos = _online_nominal_cosine(
                        online=online,
                        row=local_pos,
                        nominal_error_sequence=real_sequences[backend_id][local_pos],
                        model=model,
                        action_low=action_low,
                        action_high=action_high,
                        horizon=horizon,
                    )
                    for condition, rollout_result in condition_rollouts.items():
                        injected_slice = _slice_rollout(rollout_result, local_pos)
                        outcome = _outcome_fields(
                            nominal=nominal_slice,
                            injected=injected_slice,
                            thresholds=thresholds,
                        )
                        row = {
                            "backend_id": backend_id,
                            "condition": condition,
                            "state_id": int(state_ids[start_idx]),
                            "episode_id": int(episode_ids[start_idx]),
                            "t": int(timesteps[start_idx]),
                            "horizon": int(horizon),
                            "population": selected_population,
                            "active_window_rule": active_rule,
                            "nominal_initial_goal_distance": float(fp32.goal_distance[local_pos, 0]),
                            "nominal_terminal_goal_distance": float(fp32.goal_distance[local_pos, -1]),
                            "nominal_achieved_goal_motion": float(
                                np.linalg.norm(
                                    fp32.achieved_goal[local_pos, -1]
                                    - fp32.achieved_goal[local_pos, 0]
                                )
                            ),
                            **clae_rows[(backend_id, local_pos)],
                            **outcome,
                            **(
                                online_cos
                                if condition == "online_backend_policy"
                                else {
                                    "online_nominal_error_cosine_step_count": 0,
                                    "online_nominal_error_cosine_mean": float("nan"),
                                    "online_nominal_error_cosine_p50": float("nan"),
                                    "online_nominal_error_cosine_min": float("nan"),
                                }
                            ),
                        }
                        rows.append(row)
                if progress_interval > 0:
                    print(
                        f"[fetchpush-online] completed backend {backend_id} for {selected.size} starts",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        env.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    raw_table = output_dir / "fetch_goal_online_backend_rollout_table.csv"
    condition_summary = output_dir / "fetch_goal_online_backend_rollout_condition_summary.csv"
    paired_contrasts = output_dir / "fetch_goal_online_backend_rollout_paired_contrasts.csv"
    manifest_path = output_dir / "fetch_goal_online_backend_rollout_manifest.json"
    _write_csv(raw_table, rows)
    condition_rows = _summarize_conditions(rows, thresholds)
    contrast_rows = _paired_contrasts(
        rows,
        thresholds=thresholds,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
    )
    _write_csv(condition_summary, condition_rows)
    _write_csv(paired_contrasts, contrast_rows)
    _write_csv(doc_dir / "fetch_goal_online_backend_rollout_condition_summary.csv", condition_rows)
    _write_csv(doc_dir / "fetch_goal_online_backend_rollout_paired_contrasts.csv", contrast_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "env_id": "FetchPushDense-v4",
        "task_kind": "push",
        "horizon": int(horizon),
        "thresholds_m": [float(item) for item in thresholds],
        "primary_endpoint": "max achieved-goal deviation",
        "secondary_endpoint": "terminal goal-distance degradation",
        "selected_population": selected_population,
        "selected_start_state_count": int(selected.size),
        "valid_window_count": int(np.sum(valid)),
        "active_window_count": int(np.sum(active)),
        "episode_count": int(np.unique(episode_ids[selected]).size),
        "backend_ids": list(backend_ids),
        "conditions": list(CONDITIONS),
        "backend_contract": normalization.get("host_preprocessing", "standardized input"),
        "inputs": {
            "states_path": str(states_path),
            "states_sha256": _sha256_file(states_path),
            "model_path": str(model_path),
            "model_sha256": _sha256_file(model_path),
            "model_kind": model_kind,
            "action_scale_path": str(action_scale_path),
            "action_scale_sha256": _sha256_file(action_scale_path),
            "normalization_path": str(normalization_path),
            "normalization_sha256": _sha256_file(normalization_path),
            "raw_backend_output_sha256": raw_hashes,
        },
        "outputs": {
            "raw_table": str(raw_table),
            "condition_summary": str(condition_summary),
            "paired_contrasts": str(paired_contrasts),
            "doc_dir": str(doc_dir),
        },
        "remote_backend_configs": {backend_id: FETCHPUSH_BACKENDS[backend_id] for backend_id in backend_ids},
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _write_markdown(
        doc_dir / "fetch_goal_online_backend_rollout_summary.md",
        condition_rows=condition_rows,
        contrast_rows=contrast_rows,
        manifest=manifest,
        primary_tau=0.02 if 0.02 in thresholds else thresholds[0],
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, default=_json_default))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states-path", type=Path, default=DEFAULT_ROOT / "injection_state_panel_raw_action" / "states.npz")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_ROOT.parent / "bc_student_std_512" / "bc_student_model.pt")
    parser.add_argument("--model-kind", choices=("fetch_bc_checkpoint",), default="fetch_bc_checkpoint")
    parser.add_argument("--action-scale-path", type=Path, default=DEFAULT_ROOT / "actor_bundle" / "action_scale.json")
    parser.add_argument("--normalization-path", type=Path, default=DEFAULT_ROOT / "actor_bundle" / "normalization.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doc-dir", type=Path, default=DEFAULT_DOC_DIR)
    parser.add_argument("--backends", default="edgetpu_int8,hailo_int8")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--thresholds-m", default="0.01,0.02,0.05")
    parser.add_argument(
        "--selected-population",
        choices=("active_horizon_valid", "all_horizon_valid"),
        default="active_horizon_valid",
    )
    parser.add_argument("--movement-threshold", type=float, default=1.0e-4)
    parser.add_argument("--contact-threshold", type=float, default=0.12)
    parser.add_argument("--fd-step", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--control-seed", type=int, default=9503)
    parser.add_argument("--max-start-states", type=int, default=256)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=9511)
    parser.add_argument("--progress-interval", type=int, default=25)
    args = parser.parse_args()

    run_fetchpush_online_rollout(
        states_path=args.states_path,
        model_path=args.model_path,
        model_kind=args.model_kind,
        action_scale_path=args.action_scale_path,
        normalization_path=args.normalization_path,
        output_dir=args.output_dir,
        doc_dir=args.doc_dir,
        backend_ids=_parse_backend_list(args.backends),
        horizon=int(args.horizon),
        thresholds=_parse_thresholds(args.thresholds_m),
        selected_population=args.selected_population,
        movement_threshold=float(args.movement_threshold),
        contact_threshold=float(args.contact_threshold),
        fd_step=float(args.fd_step),
        seed=int(args.seed),
        control_seed=int(args.control_seed),
        max_start_states=args.max_start_states,
        bootstrap_reps=int(args.bootstrap_reps),
        bootstrap_seed=int(args.bootstrap_seed),
        progress_interval=int(args.progress_interval),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
