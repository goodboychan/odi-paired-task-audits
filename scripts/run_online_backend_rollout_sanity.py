#!/usr/bin/env python3
"""Run online quantized-policy rollout sanity checks with step-batched backend calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.gate0.mujoco_margin import observation_to_qpos_qvel  # noqa: E402
from scripts.run_walker2d_measured_error_injection import (  # noqa: E402
    RolloutResult,
    _action_bounds,
    _align_state_panel_to_controls,
    _backend_ids_from_controls,
    _load_actor_predictor,
    _load_controls,
    _load_predictor_table,
    _load_states,
    _parse_env_kwargs,
    _population_mask,
    _validate_horizon_window,
    summarize_injection_outcome,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs/online_backend_rollout_sanity_2026-06-17"
DEFAULT_DOC_DIR = REPO_ROOT / "docs/online_backend_rollout/2026-06-17_attempt-107"


@dataclass(frozen=True)
class TaskConfig:
    task_key: str
    task_seed: str
    env_id: str
    states_path: Path
    controls_path: Path
    predictor_table_path: Path
    actor_kind: str
    actor_path: Path
    action_scale_path: Path
    populations: tuple[str, ...]
    env_kwargs: tuple[str, ...] = ()


@dataclass(frozen=True)
class RemoteBackendConfig:
    backend_id: str
    runtime: str
    host: str
    remote_repo: str
    remote_python: str
    remote_model_path: str
    remote_work_dir: str
    input_key: str = "observation"
    batch_size: int = 64
    delegate_library: str | None = None
    delegate_device: str | None = None
    interface: str | None = None


TASKS: dict[str, TaskConfig] = {
    "walker2d_5100": TaskConfig(
        task_key="walker2d_5100",
        task_seed="Walker2d-5100",
        env_id="Walker2d-v5",
        states_path=REPO_ROOT
        / "runs/mujoco_walker2d_ppo_actor_onnx/states_with_episode_metadata.npz",
        controls_path=REPO_ROOT
        / "runs/walker2d_intervention_controls_2026-06-16/intervention_controls_arrays.npz",
        predictor_table_path=REPO_ROOT
        / "runs/walker2d_clip_aep_projection_diagnostic_2026-06-16"
        / "clip_aep_projection_predictor_table.csv",
        actor_kind="relu_npz",
        actor_path=REPO_ROOT / "runs/mujoco_walker2d_ppo_actor_onnx/main_actor_weights.npz",
        action_scale_path=REPO_ROOT / "runs/mujoco_walker2d_ppo_actor_onnx/action_scale.json",
        populations=("near_marginal_horizon_valid",),
    ),
    "hopper_6100": TaskConfig(
        task_key="hopper_6100",
        task_seed="Hopper-6100",
        env_id="Hopper-v5",
        states_path=REPO_ROOT / "runs/replication/hopper_seed_6100/actor/states.npz",
        controls_path=REPO_ROOT
        / "runs/replication/hopper_seed_6100/intervention_controls/intervention_controls_arrays.npz",
        predictor_table_path=REPO_ROOT
        / "runs/replication/hopper_seed_6100/clip_aep_projection"
        / "clip_aep_projection_predictor_table.csv",
        actor_kind="relu_npz",
        actor_path=REPO_ROOT / "runs/replication/hopper_seed_6100/actor/main_actor_weights.npz",
        action_scale_path=REPO_ROOT / "runs/replication/hopper_seed_6100/actor/action_scale.json",
        populations=("hopper_task_generality_primary",),
    ),
    "walker2d_5700": TaskConfig(
        task_key="walker2d_5700",
        task_seed="Walker2d-5700",
        env_id="Walker2d-v5",
        states_path=REPO_ROOT / "runs/replication/walker2d_seed_5700/actor/states.npz",
        controls_path=REPO_ROOT
        / "runs/replication/walker2d_seed_5700/intervention_controls/intervention_controls_arrays.npz",
        predictor_table_path=REPO_ROOT
        / "runs/replication/walker2d_seed_5700/clip_aep_projection"
        / "clip_aep_projection_predictor_table.csv",
        actor_kind="relu_npz",
        actor_path=REPO_ROOT / "runs/replication/walker2d_seed_5700/actor/main_actor_weights.npz",
        action_scale_path=REPO_ROOT / "runs/replication/walker2d_seed_5700/actor/action_scale.json",
        populations=("near_marginal_horizon_valid",),
    ),
    "walker2d_5800": TaskConfig(
        task_key="walker2d_5800",
        task_seed="Walker2d-5800",
        env_id="Walker2d-v5",
        states_path=REPO_ROOT / "runs/replication/walker2d_seed_5800/actor/states.npz",
        controls_path=REPO_ROOT
        / "runs/replication/walker2d_seed_5800/intervention_controls/intervention_controls_arrays.npz",
        predictor_table_path=REPO_ROOT
        / "runs/replication/walker2d_seed_5800/clip_aep_projection"
        / "clip_aep_projection_predictor_table.csv",
        actor_kind="relu_npz",
        actor_path=REPO_ROOT / "runs/replication/walker2d_seed_5800/actor/main_actor_weights.npz",
        action_scale_path=REPO_ROOT / "runs/replication/walker2d_seed_5800/actor/action_scale.json",
        populations=("near_marginal_horizon_valid",),
    ),
}


BACKENDS: dict[tuple[str, str], RemoteBackendConfig] = {
    ("walker2d_5100", "edgetpu_int8"): RemoteBackendConfig(
        backend_id="edgetpu_int8",
        runtime="edgetpu_tflite",
        host="chans@192.168.50.8",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="/home/chans/research-worker-kit/.venv_coral39/bin/python",
        remote_model_path=(
            "runs/mujoco_walker2d_ppo_actor_tflite_int8/"
            "mujoco_walker2d_actor_full_int8_edgetpu.tflite"
        ),
        remote_work_dir="/tmp/aep_online_backend_rollout",
        delegate_library="/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
        delegate_device="usb",
    ),
    ("hopper_6100", "edgetpu_int8"): RemoteBackendConfig(
        backend_id="edgetpu_int8",
        runtime="edgetpu_tflite",
        host="chans@192.168.50.8",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="/home/chans/research-worker-kit/.venv_coral39/bin/python",
        remote_model_path=(
            "runs/replication/hopper_seed_6100/tflite_int8/"
            "mujoco_hopper_seed6100_full_int8_edgetpu.tflite"
        ),
        remote_work_dir="/tmp/aep_online_backend_rollout",
        delegate_library="/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
        delegate_device="usb",
    ),
    ("walker2d_5100", "hailo_int8"): RemoteBackendConfig(
        backend_id="hailo_int8",
        runtime="hailo_hef",
        host="chans@192.168.50.151",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="python3",
        remote_model_path="runs/mujoco_walker2d_ppo_actor_hailo_compile/aep_mujoco_walker2d_actor.hef",
        remote_work_dir="/tmp/aep_online_backend_rollout",
        interface="pcie",
    ),
    ("hopper_6100", "hailo_int8"): RemoteBackendConfig(
        backend_id="hailo_int8",
        runtime="hailo_hef",
        host="chans@192.168.50.151",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="python3",
        remote_model_path="runs/replication/hopper_seed_6100/hailo_compile/aep_mujoco_hopper_seed6100.hef",
        remote_work_dir="/tmp/aep_online_backend_rollout",
        interface="pcie",
    ),
    ("walker2d_5700", "edgetpu_int8"): RemoteBackendConfig(
        backend_id="edgetpu_int8",
        runtime="edgetpu_tflite",
        host="chans@192.168.50.8",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="/home/chans/research-worker-kit/.venv_coral39/bin/python",
        remote_model_path=(
            "runs/replication/walker2d_seed_5700/tflite_int8/"
            "mujoco_walker2d_seed5700_full_int8_edgetpu.tflite"
        ),
        remote_work_dir="/tmp/aep_online_backend_rollout",
        delegate_library="/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
        delegate_device="usb",
    ),
    ("walker2d_5700", "hailo_int8"): RemoteBackendConfig(
        backend_id="hailo_int8",
        runtime="hailo_hef",
        host="chans@192.168.50.151",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="python3",
        remote_model_path="runs/replication/walker2d_seed_5700/hailo_compile/aep_mujoco_walker2d_seed5700.hef",
        remote_work_dir="/tmp/aep_online_backend_rollout",
        interface="pcie",
    ),
    ("walker2d_5800", "edgetpu_int8"): RemoteBackendConfig(
        backend_id="edgetpu_int8",
        runtime="edgetpu_tflite",
        host="chans@192.168.50.8",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="/home/chans/research-worker-kit/.venv_coral39/bin/python",
        remote_model_path=(
            "runs/replication/walker2d_seed_5800/tflite_int8/"
            "mujoco_walker2d_seed5800_full_int8_edgetpu.tflite"
        ),
        remote_work_dir="/tmp/aep_online_backend_rollout",
        delegate_library="/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
        delegate_device="usb",
    ),
    ("walker2d_5800", "hailo_int8"): RemoteBackendConfig(
        backend_id="hailo_int8",
        runtime="hailo_hef",
        host="chans@192.168.50.151",
        remote_repo="/home/chans/workspace/AEP",
        remote_python="python3",
        remote_model_path="runs/replication/walker2d_seed_5800/hailo_compile/aep_mujoco_walker2d_seed5800.hef",
        remote_work_dir="/tmp/aep_online_backend_rollout",
        interface="pcie",
    ),
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def _as_float(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _is_finite_number(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _wilson_ci(event_count: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    phat = event_count / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def _run(cmd: list[str], *, cwd: Path | None = None, capture: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "command failed with exit code "
            f"{completed.returncode}: {' '.join(cmd)}\n"
            f"stdout:\n{completed.stdout or ''}\n"
            f"stderr:\n{completed.stderr or ''}"
        )
    return completed


def _remote_quote(value: str | Path) -> str:
    return shlex.quote(str(value))


def _parse_task_list(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(parsed).difference(TASKS))
    if unknown:
        raise ValueError(f"unknown task keys: {unknown}")
    return parsed


def _parse_backend_list(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("at least one backend is required")
    return parsed


def _parse_population_list(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    if not parsed:
        raise ValueError("at least one population is required")
    return parsed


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class RemoteBatchPredictor:
    def __init__(self, config: RemoteBackendConfig, local_tmp_dir: Path, run_id: str) -> None:
        self.config = config
        self.local_tmp_dir = local_tmp_dir
        self.run_id = run_id
        self.call_index = 0
        _run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                config.host,
                f"mkdir -p {_remote_quote(config.remote_work_dir)}/{_remote_quote(run_id)}",
            ]
        )

    def __call__(self, observations: np.ndarray, state_ids: np.ndarray, step: int) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        state_ids = np.asarray(state_ids, dtype=np.int64)
        if observations.ndim != 2:
            raise ValueError("observations must have shape [batch, obs_dim]")
        local_input = self.local_tmp_dir / (
            f"{self.config.backend_id}_step{step:03d}_call{self.call_index:05d}.npz"
        )
        local_output_name = local_input.with_suffix(".jsonl").name
        remote_dir = f"{self.config.remote_work_dir}/{self.run_id}"
        remote_input = f"{remote_dir}/{local_input.name}"
        remote_output = f"{remote_dir}/{local_output_name}"
        np.savez(local_input, state_id=state_ids, observation=observations)
        _run(["rsync", "-az", str(local_input), f"{self.config.host}:{remote_input}"])

        if self.config.runtime == "edgetpu_tflite":
            delegate_arg = (
                f" --delegate-library {_remote_quote(self.config.delegate_library)}"
                if self.config.delegate_library
                else ""
            )
            delegate_device_arg = (
                f" --delegate-device {_remote_quote(self.config.delegate_device)}"
                if self.config.delegate_device
                else ""
            )
            command = (
                f"cd {_remote_quote(self.config.remote_repo)} && "
                f"{_remote_quote(self.config.remote_python)} "
                "scripts/run_tflite_backend_action_dump_standalone.py "
                f"--states-path {_remote_quote(remote_input)} "
                f"--model-path {_remote_quote(self.config.remote_model_path)} "
                f"--output-path {_remote_quote(remote_output)} "
                f"--input-key {_remote_quote(self.config.input_key)} "
                f"--use-edgetpu{delegate_arg}{delegate_device_arg}"
            )
        elif self.config.runtime == "hailo_hef":
            interface_arg = (
                f" --interface {_remote_quote(self.config.interface)}"
                if self.config.interface
                else ""
            )
            command = (
                f"cd {_remote_quote(self.config.remote_repo)} && "
                f"PYTHONPATH=src {_remote_quote(self.config.remote_python)} "
                "scripts/run_hailo_backend_action_dump.py "
                f"--states-path {_remote_quote(remote_input)} "
                f"--hef-path {_remote_quote(self.config.remote_model_path)} "
                f"--output-path {_remote_quote(remote_output)} "
                f"--input-key {_remote_quote(self.config.input_key)} "
                "--format jsonl "
                f"--batch-size {int(self.config.batch_size)}"
                f"{interface_arg}"
            )
        else:
            raise ValueError(f"unknown runtime: {self.config.runtime}")

        _run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                self.config.host,
                command,
            ]
        )
        fetched = _run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                self.config.host,
                f"cat {_remote_quote(remote_output)}",
            ]
        ).stdout
        by_id: dict[int, np.ndarray] = {}
        for line in fetched.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not bool(row.get("valid", True)):
                raise RuntimeError(f"remote backend returned invalid row: {row}")
            by_id[int(row["state_id"])] = np.asarray(row["pi_backend"], dtype=np.float64)
        missing = [int(state_id) for state_id in state_ids if int(state_id) not in by_id]
        if missing:
            raise RuntimeError(f"remote backend output missing state ids: {missing[:5]}")
        self.call_index += 1
        return np.vstack([by_id[int(state_id)] for state_id in state_ids])


def _selected_indices(
    *,
    controls: dict[str, np.ndarray],
    backend_id: str,
    populations: tuple[str, ...],
    max_start_states: int | None,
) -> np.ndarray:
    mask = np.zeros(np.asarray(controls["state_id"]).shape[0], dtype=bool)
    for population in populations:
        mask |= _population_mask(controls, population, backend_ids=(backend_id,))
    indices = np.flatnonzero(mask).astype(np.int64)
    if max_start_states is not None:
        indices = indices[: int(max_start_states)]
    return indices


def _batched_rollout(
    *,
    env: Any,
    env_id: str,
    initial_observations: np.ndarray,
    rollout_state_ids: np.ndarray,
    actor_predictor: Callable[[np.ndarray], np.ndarray],
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
    seed: int,
    condition: str,
    backend_predictor: Callable[[np.ndarray, np.ndarray, int], np.ndarray] | None = None,
    error_sequences: np.ndarray | None = None,
) -> RolloutResult:
    count, obs_dim = initial_observations.shape
    action_dim = action_low.shape[0]
    observations = np.full((count, horizon + 1, obs_dim), np.nan, dtype=np.float64)
    rewards = np.zeros((count, horizon), dtype=np.float64)
    terminated = np.zeros((count, horizon), dtype=bool)
    truncated = np.zeros((count, horizon), dtype=bool)
    nonfinite = np.zeros((count, horizon), dtype=bool)
    actions = np.full((count, horizon, action_dim), np.nan, dtype=np.float64)
    raw_actions = np.full((count, horizon, action_dim), np.nan, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    for idx, obs in enumerate(initial_observations):
        qpos, qvel = observation_to_qpos_qvel(obs, env_id=env_id, root_x=0.0)
        qpos_list.append(np.asarray(qpos, dtype=np.float64).copy())
        qvel_list.append(np.asarray(qvel, dtype=np.float64).copy())
        observations[idx, 0] = obs

    env.reset(seed=int(seed))
    for step in range(horizon):
        if not np.any(active):
            for idx in range(count):
                observations[idx, step + 1 :] = observations[idx, step]
            break
        current_obs = observations[:, step].copy()
        if condition == "online_backend_policy":
            if backend_predictor is None:
                raise ValueError("backend_predictor is required for online backend rollout")
            raw_batch = backend_predictor(current_obs[active], rollout_state_ids[active], step)
            action_batch = np.zeros((count, action_dim), dtype=np.float64)
            action_batch[active] = np.clip(raw_batch, action_low, action_high)
            raw_actions[active, step] = raw_batch
        else:
            raw_batch_full = np.asarray(
                [actor_predictor(obs) for obs in current_obs],
                dtype=np.float64,
            )
            action_batch = np.clip(raw_batch_full, action_low, action_high)
            if condition in {"nominal_index_real_injection", "alignment_rotated_injection"}:
                if error_sequences is None:
                    raise ValueError(f"error_sequences is required for {condition}")
                action_batch = np.clip(
                    raw_batch_full + np.asarray(error_sequences[:, step, :], dtype=np.float64),
                    action_low,
                    action_high,
                )
            raw_actions[:, step] = raw_batch_full

        for idx in range(count):
            if not active[idx]:
                observations[idx, step + 1] = observations[idx, step]
                continue
            actions[idx, step] = action_batch[idx]
            try:
                env.unwrapped.set_state(qpos_list[idx], qvel_list[idx])
                next_obs, reward, term, trunc, _info = env.unwrapped.step(action_batch[idx])
            except Exception:
                nonfinite[idx, step] = True
                observations[idx, step + 1 :] = observations[idx, step]
                active[idx] = False
                continue
            next_obs = np.asarray(next_obs, dtype=np.float64)
            reward = float(reward)
            if next_obs.shape != (obs_dim,) or not np.all(np.isfinite(next_obs)) or not np.isfinite(reward):
                nonfinite[idx, step] = True
                observations[idx, step + 1 :] = observations[idx, step]
                active[idx] = False
                continue
            observations[idx, step + 1] = next_obs
            rewards[idx, step] = reward
            terminated[idx, step] = bool(term)
            truncated[idx, step] = bool(trunc)
            qpos_list[idx] = np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy()
            qvel_list[idx] = np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy()
            if term or trunc:
                observations[idx, step + 2 :] = next_obs
                active[idx] = False

    # The imported RolloutResult is single-rollout shaped. We return the same
    # dataclass with batched leading dimensions and slice rows before summarizing.
    return RolloutResult(
        observations=observations,
        rewards=rewards,
        terminated=terminated,
        truncated=truncated,
        nonfinite=nonfinite,
        actions=actions,
        raw_actions=raw_actions,
    )


def _online_nominal_error_cosine_stats(
    *,
    online: RolloutResult,
    local_pos: int,
    nominal_error_sequence: np.ndarray,
    actor_predictor: Callable[[np.ndarray], np.ndarray],
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizon: int,
) -> dict[str, float | int]:
    cosines: list[float] = []
    nominal_error_sequence = np.asarray(nominal_error_sequence, dtype=np.float64)
    for step in range(horizon):
        obs = np.asarray(online.observations[local_pos, step], dtype=np.float64)
        backend_raw = np.asarray(online.raw_actions[local_pos, step], dtype=np.float64)
        backend_action = np.asarray(online.actions[local_pos, step], dtype=np.float64)
        nominal_error = np.asarray(nominal_error_sequence[step], dtype=np.float64)
        if (
            obs.ndim != 1
            or backend_raw.ndim != 1
            or backend_action.ndim != 1
            or not np.all(np.isfinite(obs))
            or not np.all(np.isfinite(backend_raw))
            or not np.all(np.isfinite(backend_action))
            or not np.all(np.isfinite(nominal_error))
        ):
            continue
        fp32_raw = np.asarray(actor_predictor(obs), dtype=np.float64)
        fp32_action = np.clip(fp32_raw, action_low, action_high)
        online_effective_error = backend_action - fp32_action
        online_norm = float(np.linalg.norm(online_effective_error))
        nominal_norm = float(np.linalg.norm(nominal_error))
        if online_norm <= 1.0e-12 or nominal_norm <= 1.0e-12:
            continue
        cosine = float(np.dot(online_effective_error, nominal_error) / (online_norm * nominal_norm))
        if np.isfinite(cosine):
            cosines.append(max(-1.0, min(1.0, cosine)))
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


def _slice_rollout(result: RolloutResult, idx: int) -> RolloutResult:
    return RolloutResult(
        observations=result.observations[idx],
        rewards=result.rewards[idx],
        terminated=result.terminated[idx],
        truncated=result.truncated[idx],
        nonfinite=result.nonfinite[idx],
        actions=result.actions[idx],
        raw_actions=result.raw_actions[idx],
    )


def _summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["task_seed"]),
            str(row["backend_id"]),
            str(row["population"]),
            str(row["condition"]),
            str(row["aep_bin"]),
        )
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    for (task_seed, backend_id, population, condition, aep_bin), group in sorted(groups.items()):
        events = np.asarray([_as_bool(row["physics_boundary_event"]) for row in group], dtype=bool)
        times = np.asarray([_as_float(row["time_to_boundary"]) for row in group], dtype=float)
        returns = np.asarray([_as_float(row["return_drop"]) for row in group], dtype=float)
        cosine_means = np.asarray(
            [
                _as_float(row.get("online_nominal_error_cosine_mean"))
                for row in group
                if _is_finite_number(row.get("online_nominal_error_cosine_mean"))
            ],
            dtype=float,
        )
        cosine_p50s = np.asarray(
            [
                _as_float(row.get("online_nominal_error_cosine_p50"))
                for row in group
                if _is_finite_number(row.get("online_nominal_error_cosine_p50"))
            ],
            dtype=float,
        )
        event_count = int(np.sum(events))
        ci_low, ci_high = _wilson_ci(event_count, len(group))
        summary.append(
            {
                "task_seed": task_seed,
                "backend_id": backend_id,
                "population": population,
                "condition": condition,
                "aep_bin": aep_bin,
                "row_count": len(group),
                "event_count": event_count,
                "event_fraction": float(np.mean(events)) if events.size else float("nan"),
                "event_fraction_ci_low": ci_low,
                "event_fraction_ci_high": ci_high,
                "time_to_boundary_p50": float(np.quantile(times, 0.50)) if times.size else float("nan"),
                "time_to_boundary_p90": float(np.quantile(times, 0.90)) if times.size else float("nan"),
                "return_drop_p50": float(np.quantile(returns, 0.50)) if returns.size else float("nan"),
                "return_drop_mean": float(np.mean(returns)) if returns.size else float("nan"),
                "online_nominal_error_cosine_mean": float(np.mean(cosine_means))
                if cosine_means.size
                else float("nan"),
                "online_nominal_error_cosine_p50": float(np.median(cosine_p50s))
                if cosine_p50s.size
                else float("nan"),
            }
        )
    return summary


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    seed: int,
    reps: int = 5000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    estimate = float(np.mean(values))
    if values.size == 1:
        return estimate, estimate, estimate
    rng = np.random.default_rng(seed)
    boot = np.empty(reps, dtype=np.float64)
    for idx in range(reps):
        sample_idx = rng.integers(0, values.size, size=values.size)
        boot[idx] = float(np.mean(values[sample_idx]))
    return (
        estimate,
        float(np.quantile(boot, alpha / 2.0)),
        float(np.quantile(boot, 1.0 - alpha / 2.0)),
    )


def _paired_contrast_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_state: dict[tuple[str, str, str, str, str], dict[str, bool]] = {}
    for row in rows:
        key = (
            str(row["task_seed"]),
            str(row["backend_id"]),
            str(row["population"]),
            str(row["aep_bin"]),
            str(row["state_id"]),
        )
        by_state.setdefault(key, {})[str(row["condition"])] = _as_bool(
            row["physics_boundary_event"]
        )

    grouped: dict[tuple[str, str, str, str], list[dict[str, bool]]] = {}
    for (task_seed, backend_id, population, aep_bin, _state_id), events in by_state.items():
        grouped.setdefault((task_seed, backend_id, population, aep_bin), []).append(events)

    contrasts = (
        (
            "nominal_index_real_injection",
            "alignment_rotated_injection",
            "injection_real_minus_rotated",
        ),
        (
            "nominal_index_real_injection",
            "fp32_policy",
            "injection_minus_fp32",
        ),
        (
            "online_backend_policy",
            "fp32_policy",
            "online_minus_fp32",
        ),
        (
            "online_backend_policy",
            "nominal_index_real_injection",
            "online_minus_injection",
        ),
        (
            "online_backend_policy",
            "alignment_rotated_injection",
            "online_minus_rotated",
        ),
    )
    paired_rows: list[dict[str, Any]] = []
    for group_idx, ((task_seed, backend_id, population, aep_bin), state_events) in enumerate(
        sorted(grouped.items())
    ):
        for contrast_idx, (left_condition, right_condition, contrast) in enumerate(contrasts):
            pairs = [
                events
                for events in state_events
                if left_condition in events and right_condition in events
            ]
            if not pairs:
                continue
            left = np.asarray([pair[left_condition] for pair in pairs], dtype=np.float64)
            right = np.asarray([pair[right_condition] for pair in pairs], dtype=np.float64)
            values = left - right
            estimate, ci_low, ci_high = _bootstrap_mean_ci(
                values,
                seed=141000 + 101 * group_idx + 17 * contrast_idx,
            )
            paired_rows.append(
                {
                    "task_seed": task_seed,
                    "backend_id": backend_id,
                    "population": population,
                    "aep_bin": aep_bin,
                    "contrast": contrast,
                    "left_condition": left_condition,
                    "right_condition": right_condition,
                    "pair_count": len(pairs),
                    "left_event_fraction": float(np.mean(left)),
                    "right_event_fraction": float(np.mean(right)),
                    "paired_event_delta": estimate,
                    "paired_event_delta_ci_low": ci_low,
                    "paired_event_delta_ci_high": ci_high,
                }
            )
    return paired_rows


def _format_ci(row: dict[str, Any], value: str, low: str, high: str) -> str:
    return f"{float(row[value]):.3f} [{float(row[low]):.3f}, {float(row[high]):.3f}]"


def _write_markdown(
    path: Path,
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    condition_notes = {
        "fp32_policy": "online FP32 actor rollout.",
        "alignment_rotated_injection": "FP32 actor with the nominal-index alignment-rotated backend-error sequence.",
        "nominal_index_real_injection": "FP32 actor with the measured nominal-index real backend-error sequence.",
        "online_backend_policy": "backend runtime policy evaluated online at the perturbed state.",
    }
    present_conditions = [str(condition) for condition in manifest.get("conditions", [])]
    lines = [
        "# Online Backend Rollout Sanity Check",
        "",
        "This deployment-facing audit compares paired rollout conditions:",
        "",
    ]
    for condition in present_conditions:
        lines.append(f"- `{condition}`: {condition_notes.get(condition, 'condition included in the raw table.')}")
    lines.extend(
        [
            "",
            "The goal is qualitative agreement, not exact equality between injection and online deployment.",
        ]
    )
    if any(str(row["condition"]) == "online_backend_policy" for row in summary_rows):
        lines.extend(
            [
                "",
                "The online rows also report cosine drift between the backend effective-error direction measured at the perturbed online state and the nominal-index real effective-error direction at the same time index.",
            ]
        )
    lines.extend(
        [
        "",
        "## Summary",
        "",
        "| task | backend | population | condition | CLAE bin | n | event frac [95% CI] | time p50 | time p90 | return drop p50 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| "
            f"{row['task_seed']} | {row['backend_id']} | {row['population']} | "
            f"{row['condition']} | {row['aep_bin']} | {row['row_count']} | "
            f"{_format_ci(row, 'event_fraction', 'event_fraction_ci_low', 'event_fraction_ci_high')} | "
            f"{row['time_to_boundary_p50']:.3f} | "
            f"{row['time_to_boundary_p90']:.3f} | {row['return_drop_p50']:.6f} |"
        )
    online_rows = [row for row in summary_rows if str(row["condition"]) == "online_backend_policy"]
    if online_rows:
        lines.extend(
            [
                "",
                "## Online Error-Direction Drift",
                "",
                "| task | backend | CLAE bin | n | event frac | mean cosine | median cosine |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in online_rows:
            mean_cos = float(row["online_nominal_error_cosine_mean"])
            p50_cos = float(row["online_nominal_error_cosine_p50"])
            lines.append(
                "| "
                f"{row['task_seed']} | {row['backend_id']} | {row['aep_bin']} | "
                f"{row['row_count']} | {row['event_fraction']:.3f} | "
                f"{mean_cos:.3f} | {p50_cos:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Paired Event Contrasts",
            "",
            "| task | backend | population | CLAE bin | contrast | n | left event frac | right event frac | paired delta [95% CI] |",
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in paired_rows:
        lines.append(
            "| "
            f"{row['task_seed']} | {row['backend_id']} | {row['population']} | "
            f"{row['aep_bin']} | {row['contrast']} | {row['pair_count']} | "
            f"{row['left_event_fraction']:.3f} | {row['right_event_fraction']:.3f} | "
            f"{_format_ci(row, 'paired_event_delta', 'paired_event_delta_ci_low', 'paired_event_delta_ci_high')} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Contract",
            "",
            "- Positive qualitative agreement means online backend rollout moves boundary risk in the same direction as nominal-index real injection.",
            "- This is not a hardware-in-the-loop proof of the full product stack.",
            "- The backend runtime is evaluated online, but MuJoCo still runs on the local experiment host.",
            "",
            "## Manifest",
            "",
            "```json",
            json.dumps(manifest, indent=2, sort_keys=True, default=_json_default),
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_online_sanity(
    *,
    task_keys: tuple[str, ...],
    backend_ids: tuple[str, ...],
    output_dir: Path,
    doc_dir: Path,
    horizon: int,
    populations_override: tuple[str, ...] | None,
    max_start_states_per_population: int | None,
    seed: int,
    scalar_tau: float,
    progress_interval: int,
) -> dict[str, Any]:
    import gymnasium as gym

    output_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"online_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="aep_online_backend_") as tmp:
        local_tmp_dir = Path(tmp)
        for task_key in task_keys:
            task = TASKS[task_key]
            states = _load_states(task.states_path)
            controls = _load_controls(task.controls_path)
            states = _align_state_panel_to_controls(states=states, controls=controls)
            predictor_rows = _load_predictor_table(task.predictor_table_path)
            action_low, action_high = _action_bounds(task.action_scale_path)
            actor = _load_actor_predictor(task.actor_kind, task.actor_path)
            observations = np.asarray(states["observation"], dtype=np.float64)
            state_ids = np.asarray(controls["state_id"], dtype=np.int64)
            episode_ids = np.asarray(controls["episode_id"], dtype=np.int64)
            timesteps = np.asarray(controls["t"], dtype=np.int64)
            populations = populations_override or task.populations
            env = gym.make(task.env_id, **_parse_env_kwargs(list(task.env_kwargs)))
            try:
                for backend_id in backend_ids:
                    if backend_id not in _backend_ids_from_controls(controls):
                        raise ValueError(f"{task_key}: controls do not contain backend {backend_id}")
                    backend_cfg = BACKENDS[(task_key, backend_id)]
                    backend_predictor = RemoteBatchPredictor(backend_cfg, local_tmp_dir, run_id)
                    for population in populations:
                        indices = _selected_indices(
                            controls=controls,
                            backend_id=backend_id,
                            populations=(population,),
                            max_start_states=max_start_states_per_population,
                        )
                        indices = np.asarray(
                            [
                                idx
                                for idx in indices
                                if _validate_horizon_window(
                                    episode_ids=episode_ids,
                                    timesteps=timesteps,
                                    start_idx=int(idx),
                                    horizon=horizon,
                                )
                            ],
                            dtype=np.int64,
                        )
                        if indices.size == 0:
                            continue
                        aep_scores = np.asarray(
                            [
                                predictor_rows[(backend_id, int(state_ids[idx]))][
                                    "effective_sequence_coherent_energy"
                                ]
                                for idx in indices
                            ],
                            dtype=np.float64,
                        )
                        top_threshold = float(np.quantile(aep_scores, 0.90))
                        real_error_sequences = np.asarray(
                            [
                                controls[f"{backend_id}_real_error"][idx : idx + horizon]
                                for idx in indices
                            ],
                            dtype=np.float64,
                        )
                        rotated_error_sequences = np.asarray(
                            [
                                controls[f"{backend_id}_alignment_rotated_error"][
                                    idx : idx + horizon
                                ]
                                for idx in indices
                            ],
                            dtype=np.float64,
                        )
                        initial_observations = observations[indices]
                        rollout_state_ids = state_ids[indices]
                        nominal = _batched_rollout(
                            env=env,
                            env_id=task.env_id,
                            initial_observations=initial_observations,
                            rollout_state_ids=rollout_state_ids,
                            actor_predictor=actor,
                            action_low=action_low,
                            action_high=action_high,
                            horizon=horizon,
                            seed=seed,
                            condition="fp32_policy",
                        )
                        real_injection = _batched_rollout(
                            env=env,
                            env_id=task.env_id,
                            initial_observations=initial_observations,
                            rollout_state_ids=rollout_state_ids,
                            actor_predictor=actor,
                            action_low=action_low,
                            action_high=action_high,
                            horizon=horizon,
                            seed=seed,
                            condition="nominal_index_real_injection",
                            error_sequences=real_error_sequences,
                        )
                        rotated_injection = _batched_rollout(
                            env=env,
                            env_id=task.env_id,
                            initial_observations=initial_observations,
                            rollout_state_ids=rollout_state_ids,
                            actor_predictor=actor,
                            action_low=action_low,
                            action_high=action_high,
                            horizon=horizon,
                            seed=seed,
                            condition="alignment_rotated_injection",
                            error_sequences=rotated_error_sequences,
                        )
                        online = _batched_rollout(
                            env=env,
                            env_id=task.env_id,
                            initial_observations=initial_observations,
                            rollout_state_ids=rollout_state_ids,
                            actor_predictor=actor,
                            action_low=action_low,
                            action_high=action_high,
                            horizon=horizon,
                            seed=seed,
                            condition="online_backend_policy",
                            backend_predictor=backend_predictor,
                        )
                        condition_results = {
                            "fp32_policy": nominal,
                            "nominal_index_real_injection": real_injection,
                            "alignment_rotated_injection": rotated_injection,
                            "online_backend_policy": online,
                        }
                        for local_pos, idx in enumerate(indices):
                            nominal_slice = _slice_rollout(nominal, local_pos)
                            aep_bin = "top_decile" if aep_scores[local_pos] >= top_threshold else "non_top_decile"
                            cosine_stats = _online_nominal_error_cosine_stats(
                                online=online,
                                local_pos=local_pos,
                                nominal_error_sequence=real_error_sequences[local_pos],
                                actor_predictor=actor,
                                action_low=action_low,
                                action_high=action_high,
                                horizon=horizon,
                            )
                            for condition, result in condition_results.items():
                                result_slice = _slice_rollout(result, local_pos)
                                outcome = summarize_injection_outcome(
                                    nominal=nominal_slice,
                                    injected=result_slice,
                                    env_id=task.env_id,
                                    horizon=horizon,
                                    scalar_tau=scalar_tau,
                                )
                                rows.append(
                                    {
                                        "task_key": task_key,
                                        "task_seed": task.task_seed,
                                        "env_id": task.env_id,
                                        "backend_id": backend_id,
                                        "population": population,
                                        "condition": condition,
                                        "state_id": int(state_ids[idx]),
                                        "episode_id": int(episode_ids[idx]),
                                        "t": int(timesteps[idx]),
                                        "horizon": int(horizon),
                                        "aep_score": float(aep_scores[local_pos]),
                                        "aep_bin": aep_bin,
                                        "physics_boundary_event": bool(outcome["physics_boundary_event"]),
                                        "time_to_boundary": int(outcome["time_to_boundary"]),
                                        "censored_at_horizon": bool(outcome["censored_at_horizon"]),
                                        "termination_reason": str(outcome["termination_reason"]),
                                        "environment_termination": bool(outcome["environment_termination"]),
                                        "terminal_deviation_norm": float(outcome["terminal_deviation_norm"]),
                                        "max_deviation_norm": float(outcome["max_deviation_norm"]),
                                        "return_drop": float(outcome["return_drop"]),
                                        "nominal_return": float(outcome["nominal_return"]),
                                        "injected_return": float(outcome["injected_return"]),
                                        **(
                                            cosine_stats
                                            if condition == "online_backend_policy"
                                            else {
                                                "online_nominal_error_cosine_step_count": 0,
                                                "online_nominal_error_cosine_mean": float("nan"),
                                                "online_nominal_error_cosine_p50": float("nan"),
                                                "online_nominal_error_cosine_min": float("nan"),
                                            }
                                        ),
                                    }
                                )
                        if progress_interval > 0:
                            print(
                                f"[online-sanity] {task.task_seed} {backend_id} "
                                f"{population}: {indices.size} states complete",
                                file=sys.stderr,
                                flush=True,
                            )
            finally:
                env.close()

    summary_rows = _summarize_rows(rows)
    paired_rows = _paired_contrast_rows(rows)
    raw_path = output_dir / "online_backend_rollout_sanity_table.csv"
    summary_path = output_dir / "online_backend_rollout_sanity_summary.csv"
    paired_path = output_dir / "online_backend_rollout_sanity_paired_contrasts.csv"
    _write_csv(raw_path, rows)
    _write_csv(summary_path, summary_rows)
    _write_csv(paired_path, paired_rows)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "task_keys": list(task_keys),
        "backend_ids": list(backend_ids),
        "horizon": int(horizon),
        "seed": int(seed),
        "scalar_tau": float(scalar_tau),
        "max_start_states_per_population": max_start_states_per_population,
        "raw_table": str(raw_path),
        "raw_table_sha256": _sha256_file(raw_path),
        "summary_table": str(summary_path),
        "summary_table_sha256": _sha256_file(summary_path),
        "paired_contrast_table": str(paired_path),
        "paired_contrast_table_sha256": _sha256_file(paired_path),
        "conditions": sorted({str(row["condition"]) for row in rows}),
        "backend_configs": {
            f"{task_key}:{backend_id}": BACKENDS[(task_key, backend_id)]
            for task_key in task_keys
            for backend_id in backend_ids
        },
    }
    manifest_path = output_dir / "online_backend_rollout_sanity_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    _write_csv(doc_dir / "online_backend_rollout_sanity_summary.csv", summary_rows)
    _write_csv(doc_dir / "online_backend_rollout_sanity_paired_contrasts.csv", paired_rows)
    _write_markdown(
        doc_dir / "online_backend_rollout_sanity_summary.md",
        summary_rows,
        paired_rows,
        manifest,
    )
    return manifest


def summarize_existing_online_table(
    *,
    raw_table: Path,
    output_dir: Path,
    doc_dir: Path,
) -> dict[str, Any]:
    rows = _read_csv(raw_table)
    if not rows:
        raise ValueError(f"empty raw table: {raw_table}")
    output_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = _summarize_rows(rows)
    paired_rows = _paired_contrast_rows(rows)
    summary_path = output_dir / "online_backend_rollout_sanity_summary.csv"
    paired_path = output_dir / "online_backend_rollout_sanity_paired_contrasts.csv"
    _write_csv(summary_path, summary_rows)
    _write_csv(paired_path, paired_rows)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "summarize_existing_table",
        "raw_table": str(raw_table),
        "raw_table_sha256": _sha256_file(raw_table),
        "summary_table": str(summary_path),
        "summary_table_sha256": _sha256_file(summary_path),
        "paired_contrast_table": str(paired_path),
        "paired_contrast_table_sha256": _sha256_file(paired_path),
        "conditions": sorted({str(row["condition"]) for row in rows}),
    }
    manifest_path = output_dir / "online_backend_rollout_sanity_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    _write_csv(doc_dir / "online_backend_rollout_sanity_summary.csv", summary_rows)
    _write_csv(doc_dir / "online_backend_rollout_sanity_paired_contrasts.csv", paired_rows)
    _write_markdown(
        doc_dir / "online_backend_rollout_sanity_summary.md",
        summary_rows,
        paired_rows,
        manifest,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="walker2d_5100,hopper_6100")
    parser.add_argument("--backends", default="edgetpu_int8,hailo_int8")
    parser.add_argument("--populations", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doc-dir", type=Path, default=DEFAULT_DOC_DIR)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scalar-tau", type=float, default=0.10)
    parser.add_argument("--max-start-states-per-population", type=int, default=8)
    parser.add_argument("--progress-interval", type=int, default=1)
    parser.add_argument(
        "--summarize-existing-table",
        type=Path,
        default=None,
        help="Regenerate summary, paired contrasts, and markdown from an existing raw table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.summarize_existing_table is not None:
        manifest = summarize_existing_online_table(
            raw_table=args.summarize_existing_table,
            output_dir=args.output_dir,
            doc_dir=args.doc_dir,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True, default=_json_default))
        return

    task_keys = _parse_task_list(args.tasks)
    backend_ids = _parse_backend_list(args.backends)
    populations_override = (
        _parse_population_list(args.populations, ())
        if args.populations is not None
        else None
    )
    manifest = run_online_sanity(
        task_keys=task_keys,
        backend_ids=backend_ids,
        output_dir=args.output_dir,
        doc_dir=args.doc_dir,
        horizon=int(args.horizon),
        populations_override=populations_override,
        max_start_states_per_population=args.max_start_states_per_population,
        seed=int(args.seed),
        scalar_tau=float(args.scalar_tau),
        progress_interval=int(args.progress_interval),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, default=_json_default))


if __name__ == "__main__":
    main()
