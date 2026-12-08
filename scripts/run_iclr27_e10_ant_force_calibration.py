#!/usr/bin/env python3
"""Run E10 candidate A0 qualification or FP32-only A1 force calibration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e10 import (  # noqa: E402
    assign_balanced_directions,
    capture_mujoco_state,
    direction_balance_summary,
    phase_descriptor,
    restore_mujoco_state,
    seed_values,
    select_force,
    validate_lock,
    verify_locked_runtime_files,
)

DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e10_ant_plan_a_v1.json"


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _package_versions() -> dict[str, str]:
    packages = ("gymnasium", "mujoco", "stable-baselines3", "torch")
    return {package: metadata.version(package) for package in packages}


def _tracked_status() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _expected_versions(config: Mapping[str, Any]) -> dict[str, str]:
    return {
        "gymnasium": config["environment"]["gymnasium_version"],
        "mujoco": config["environment"]["mujoco_version_from_lock"],
        "stable-baselines3": config["policy"]["stable_baselines3_version"],
        "torch": config["policy"]["torch_version"],
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _load_context(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_lock(config)
    config_hash = _sha256_file(config_path)
    git_commit = _git_commit()
    _require(not _tracked_status(), "tracked worktree must be clean")
    verified_runtime_files = verify_locked_runtime_files(config, repo_root=REPO_ROOT)
    versions = _package_versions()
    _require(
        versions == _expected_versions(config),
        f"locked package versions do not match: {versions}",
    )
    capability_path = _resolve(config["paths"]["capability_summary"])
    _require(capability_path.is_file(), f"missing capability summary: {capability_path}")
    capability = json.loads(capability_path.read_text(encoding="utf-8"))
    _require(
        capability.get("status") == "capability_pass_candidate_selected",
        "Plan A capability did not pass; force work is prohibited",
    )
    _require(
        capability.get("config_sha256") == config_hash,
        "capability config hash differs from the current lock",
    )
    _require(
        capability.get("git_commit") == git_commit,
        "capability execution commit differs from the current commit",
    )
    selection = capability["selection"]
    _require(bool(selection["plan_a_capability_pass"]), "capability selection did not pass")
    selected_seed = int(selection["selected_policy_seed"])
    _require(
        selected_seed == min(int(value) for value in selection["passing_policy_seeds"]),
        "selected policy is not the lowest passing seed",
    )
    selected = capability["selected_policy"]
    _require(
        int(selected["policy_seed"]) == selected_seed,
        "selected policy record and selection disagree",
    )
    model_path = _resolve(selected["model_path"]).resolve()
    _require(model_path.is_file(), f"selected model is missing: {model_path}")
    model_hash = _sha256_file(model_path)
    _require(
        model_hash == selected["model_sha256"],
        "selected model hash differs from capability evaluation",
    )
    return {
        "config": config,
        "config_path": config_path,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "package_versions": versions,
        "verified_runtime_files": verified_runtime_files,
        "capability_path": capability_path,
        "capability_hash": _sha256_file(capability_path),
        "selected_seed": selected_seed,
        "model_path": model_path,
        "model_hash": model_hash,
    }


def _validate_runtime_env(env: Any, config: Mapping[str, Any]) -> None:
    environment = config["environment"]
    _require(
        tuple(env.observation_space.shape) == (int(environment["observation_dim"]),),
        "runtime observation shape differs from the lock",
    )
    _require(
        tuple(env.action_space.shape) == (int(environment["action_dim"]),),
        "runtime action shape differs from the lock",
    )
    _require(
        math.isclose(
            float(env.unwrapped.dt),
            float(environment["control_interval_seconds"]),
            rel_tol=0.0,
            abs_tol=1e-15,
        ),
        "runtime control interval differs from the lock",
    )
    spec_limit = getattr(env.spec, "max_episode_steps", None)
    _require(
        int(spec_limit) == int(environment["episode_limit_steps"]),
        "runtime episode limit differs from the lock",
    )
    runtime_range = getattr(env.unwrapped, "_healthy_z_range", None)
    _require(runtime_range is not None, "runtime does not expose the healthy-z range")
    _require(
        np.array_equal(
            np.asarray(runtime_range, dtype=np.float64),
            np.asarray(environment["healthy_z_range"], dtype=np.float64),
        ),
        "runtime healthy-z range differs from the lock",
    )
    _require(
        bool(getattr(env.unwrapped, "_terminate_when_unhealthy", False)),
        "runtime must terminate when Ant leaves the healthy range",
    )


def _observation(env: Any) -> np.ndarray:
    getter = getattr(env.unwrapped, "_get_obs", None)
    if getter is None:
        raise RuntimeError("Ant runtime does not expose the locked _get_obs state adapter")
    observation = np.asarray(getter(), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(observation)):
        raise RuntimeError("non-finite Ant observation")
    return observation


def _predict_action(model: Any, observation: np.ndarray, action_dim: int) -> np.ndarray:
    action, _ = model.predict(observation, deterministic=True)
    action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
    if action_arr.shape != (action_dim,) or not np.all(np.isfinite(action_arr)):
        raise RuntimeError("selected policy produced a non-finite or wrong-shape action")
    return action_arr


def _health(env: Any, healthy_z_range: tuple[float, float]) -> tuple[bool, float]:
    qpos = np.asarray(env.unwrapped.data.qpos, dtype=np.float64)
    qvel = np.asarray(env.unwrapped.data.qvel, dtype=np.float64)
    z = float(qpos[2])
    finite = bool(np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel)))
    low, high = healthy_z_range
    return bool(finite and low <= z <= high), z


def _roll_to_onset(
    env: Any,
    model: Any,
    *,
    episode_seed: int,
    onset_steps: int,
    action_dim: int,
) -> dict[str, Any]:
    observation, _ = env.reset(seed=episode_seed)
    observation = np.asarray(observation, dtype=np.float64).reshape(-1)
    for step in range(onset_steps):
        action = _predict_action(model, observation, action_dim)
        observation, _, terminated, truncated, _ = env.step(action)
        observation = np.asarray(observation, dtype=np.float64).reshape(-1)
        if bool(terminated) or bool(truncated):
            healthy, z = _health(env, (-math.inf, math.inf))
            return {
                "reached_onset": False,
                "failure_step": int(step + 1),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "finite_state": bool(healthy),
                "z_m": z,
                "snapshot": None,
            }
    return {
        "reached_onset": True,
        "failure_step": None,
        "terminated": False,
        "truncated": False,
        "finite_state": True,
        "z_m": float(env.unwrapped.data.qpos[2]),
        "snapshot": capture_mujoco_state(env),
    }


def _transition_from_snapshot(
    env: Any,
    model: Any,
    snapshot: Mapping[str, Any],
    *,
    mujoco_module: Any,
    body_id: int,
    force_xy: np.ndarray | None,
    action_dim: int,
    healthy_z_range: tuple[float, float],
) -> dict[str, Any]:
    restore_mujoco_state(env, snapshot, mujoco_module)
    data = env.unwrapped.data
    data.xfrc_applied[:] = 0.0
    observation_before = _observation(env)
    action = _predict_action(model, observation_before, action_dim)
    expected_force = np.zeros(2, dtype=np.float64)
    if force_xy is not None:
        expected_force[:] = np.asarray(force_xy, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(expected_force)):
            raise ValueError("force vector must be finite")
        data.xfrc_applied[body_id, :2] = expected_force
    applied_force = np.asarray(data.xfrc_applied[body_id, :2], dtype=np.float64).copy()
    try:
        observation_after, reward, terminated, truncated, info = env.step(action)
    finally:
        data.xfrc_applied[:] = 0.0
    reward_value = float(reward)
    if not np.isfinite(reward_value):
        raise RuntimeError("non-finite reward during force transition")
    healthy, z = _health(env, healthy_z_range)
    return {
        "observation_before": observation_before,
        "action": action,
        "applied_force_xy": applied_force,
        "expected_force_xy": expected_force,
        "observation_after": np.asarray(observation_after, dtype=np.float64).reshape(-1),
        "qpos_after": np.asarray(data.qpos, dtype=np.float64).copy(),
        "qvel_after": np.asarray(data.qvel, dtype=np.float64).copy(),
        "reward": reward_value,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "healthy": bool(healthy),
        "z_m": z,
        "force_cleared": bool(np.count_nonzero(data.xfrc_applied) == 0),
        "reward_components": {
            key: float(info[key])
            for key in ("reward_forward", "reward_survive", "reward_ctrl", "reward_contact")
            if key in info
        },
    }


def _max_abs_delta(left: np.ndarray, right: np.ndarray) -> float:
    left_arr = np.asarray(left, dtype=np.float64)
    right_arr = np.asarray(right, dtype=np.float64)
    if left_arr.shape != right_arr.shape:
        return math.inf
    if left_arr.size == 0:
        return 0.0
    return float(np.max(np.abs(left_arr - right_arr)))


def _transition_delta(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    array_fields = (
        "observation_before",
        "action",
        "applied_force_xy",
        "observation_after",
        "qpos_after",
        "qvel_after",
    )
    deltas = {
        f"{field}_max_abs": _max_abs_delta(left[field], right[field]) for field in array_fields
    }
    deltas["reward_abs"] = abs(float(left["reward"]) - float(right["reward"]))
    deltas["flags_equal"] = all(
        bool(left[field]) == bool(right[field])
        for field in ("terminated", "truncated", "healthy", "force_cleared")
    )
    return deltas


def _snapshot_restore_delta(
    env: Any,
    snapshot: Mapping[str, Any],
    *,
    mujoco_module: Any,
) -> dict[str, float]:
    restore_mujoco_state(env, snapshot, mujoco_module)
    restored = capture_mujoco_state(env)
    deltas = {
        f"{name}_max_abs": _max_abs_delta(snapshot["arrays"][name], value)
        for name, value in restored["arrays"].items()
        if name in snapshot["arrays"]
    }
    deltas["time_abs"] = abs(float(snapshot["time"]) - float(restored["time"]))
    elapsed_keys = set(snapshot["elapsed_steps"]) | set(restored["elapsed_steps"])
    deltas["elapsed_steps_max_abs"] = float(
        max(
            (
                abs(
                    int(snapshot["elapsed_steps"].get(key, -1))
                    - int(restored["elapsed_steps"].get(key, -1))
                )
                for key in elapsed_keys
            ),
            default=0,
        )
    )
    return deltas


def _all_numeric_at_most(values: Mapping[str, Any], threshold: float) -> bool:
    return all(float(value) <= threshold for key, value in values.items() if key != "flags_equal")


def _json_transition(transition: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "action": np.asarray(transition["action"]).astype(float).tolist(),
        "applied_force_xy": np.asarray(transition["applied_force_xy"]).astype(float).tolist(),
        "reward": float(transition["reward"]),
        "terminated": bool(transition["terminated"]),
        "truncated": bool(transition["truncated"]),
        "healthy": bool(transition["healthy"]),
        "z_m": float(transition["z_m"]),
        "force_cleared": bool(transition["force_cleared"]),
        "reward_components": transition["reward_components"],
    }


def _run_a0(
    context: Mapping[str, Any],
    *,
    env: Any,
    model: Any,
    mujoco_module: Any,
    body_id: int,
) -> dict[str, Any]:
    config = context["config"]
    force = config["force_calibration"]
    environment = config["environment"]
    output_path = _resolve(config["paths"]["a0_report"])
    if output_path.parent.exists():
        raise FileExistsError(f"refusing to overwrite A0 stage: {output_path.parent}")

    seeds = seed_values(config["seed_blocks"]["candidate_engineering"])
    directions = np.asarray(force["directions_xy"], dtype=np.float64)
    direction_names = tuple(str(value) for value in force["direction_names"])
    a0_force = float(force["a0_force_newtons"])
    tolerance = float(force["a0_snapshot_atol"])
    minimum_response = float(force["a0_minimum_force_response_qvel_norm"])
    action_dim = int(environment["action_dim"])
    healthy_range = tuple(float(value) for value in environment["healthy_z_range"])
    seed_rows: list[dict[str, Any]] = []
    phase_by_seed: dict[int, str] = {}

    for seed in seeds:
        onset = _roll_to_onset(
            env,
            model,
            episode_seed=seed,
            onset_steps=int(force["force_onset_step"]),
            action_dim=action_dim,
        )
        if not onset["reached_onset"]:
            phase_by_seed[seed] = "preonset_failure"
            seed_rows.append(
                {
                    "episode_seed": seed,
                    "reached_onset": False,
                    "failure_step": onset["failure_step"],
                    "pass": False,
                }
            )
            continue

        snapshot = onset["snapshot"]
        phase = phase_descriptor(
            snapshot["arrays"]["qpos"],
            snapshot["arrays"]["qvel"],
            config["phase_descriptor"],
        )
        phase_by_seed[seed] = phase
        restore_delta = _snapshot_restore_delta(
            env,
            snapshot,
            mujoco_module=mujoco_module,
        )
        nominal_first = _transition_from_snapshot(
            env,
            model,
            snapshot,
            mujoco_module=mujoco_module,
            body_id=body_id,
            force_xy=None,
            action_dim=action_dim,
            healthy_z_range=healthy_range,
        )
        nominal_second = _transition_from_snapshot(
            env,
            model,
            snapshot,
            mujoco_module=mujoco_module,
            body_id=body_id,
            force_xy=None,
            action_dim=action_dim,
            healthy_z_range=healthy_range,
        )
        repeat_delta = _transition_delta(nominal_first, nominal_second)

        forward_order: dict[int, dict[str, Any]] = {}
        reverse_order: dict[int, dict[str, Any]] = {}
        for direction_index in range(len(directions)):
            forward_order[direction_index] = _transition_from_snapshot(
                env,
                model,
                snapshot,
                mujoco_module=mujoco_module,
                body_id=body_id,
                force_xy=a0_force * directions[direction_index],
                action_dim=action_dim,
                healthy_z_range=healthy_range,
            )
        for direction_index in reversed(range(len(directions))):
            reverse_order[direction_index] = _transition_from_snapshot(
                env,
                model,
                snapshot,
                mujoco_module=mujoco_module,
                body_id=body_id,
                force_xy=a0_force * directions[direction_index],
                action_dim=action_dim,
                healthy_z_range=healthy_range,
            )

        direction_rows = []
        direction_passes = []
        for direction_index in range(len(directions)):
            first = forward_order[direction_index]
            second = reverse_order[direction_index]
            order_delta = _transition_delta(first, second)
            expected_force = a0_force * directions[direction_index]
            applied_delta = _max_abs_delta(first["applied_force_xy"], expected_force)
            response_norm = float(np.linalg.norm(first["qvel_after"] - nominal_first["qvel_after"]))
            direction_pass = bool(
                _all_numeric_at_most(order_delta, tolerance)
                and bool(order_delta["flags_equal"])
                and applied_delta <= tolerance
                and bool(first["force_cleared"])
                and bool(second["force_cleared"])
                and response_norm >= minimum_response
            )
            direction_passes.append(direction_pass)
            direction_rows.append(
                {
                    "direction_index": direction_index,
                    "direction_name": direction_names[direction_index],
                    "expected_force_xy": expected_force.astype(float).tolist(),
                    "applied_force_max_abs_error": applied_delta,
                    "qvel_response_norm_vs_nominal": response_norm,
                    "order_delta": order_delta,
                    "first_transition": _json_transition(first),
                    "reverse_order_transition": _json_transition(second),
                    "pass": direction_pass,
                }
            )
        seed_pass = bool(
            _all_numeric_at_most(restore_delta, tolerance)
            and _all_numeric_at_most(repeat_delta, tolerance)
            and bool(repeat_delta["flags_equal"])
            and all(direction_passes)
        )
        seed_rows.append(
            {
                "episode_seed": seed,
                "reached_onset": True,
                "phase_descriptor": phase,
                "snapshot_restore_delta": restore_delta,
                "nominal_repeat_delta": repeat_delta,
                "nominal_transition": _json_transition(nominal_first),
                "directions": direction_rows,
                "pass": seed_pass,
            }
        )

    assignment = assign_balanced_directions(
        phase_by_seed,
        direction_count=len(directions),
        salt=config["phase_descriptor"]["assignment_salt"],
    )
    balance = direction_balance_summary(
        phase_by_seed,
        assignment,
        direction_count=len(directions),
    )
    assignment_pass = bool(
        balance["maximum_within_phase_imbalance"] <= 1
        and balance["maximum_overall_direction_imbalance"] <= 1
        and balance["all_directions_represented"]
    )
    passed = bool(all(row["pass"] for row in seed_rows) and assignment_pass)
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "a0_pass" if passed else "a0_failed_stop_before_a1",
        "stage": "candidate_engineering_only_no_backend_or_clae_access",
        "experiment_id": config["experiment_id"],
        "config_path": str(context["config_path"]),
        "config_sha256": context["config_hash"],
        "git_commit": context["git_commit"],
        "package_versions": context["package_versions"],
        "verified_runtime_files": context["verified_runtime_files"],
        "capability_summary_path": str(context["capability_path"]),
        "capability_summary_sha256": context["capability_hash"],
        "selected_policy_seed": context["selected_seed"],
        "selected_model_path": str(context["model_path"]),
        "selected_model_sha256": context["model_hash"],
        "torso_body_id": body_id,
        "force_onset_semantics": (
            "snapshot after 400 nominal transitions; pulse on the next control step"
        ),
        "qualification_force_newtons": a0_force,
        "snapshot_atol": tolerance,
        "minimum_force_response_qvel_norm": minimum_response,
        "phase_by_seed": {str(seed): phase for seed, phase in sorted(phase_by_seed.items())},
        "prospective_direction_assignment": {
            str(seed): int(direction) for seed, direction in sorted(assignment.items())
        },
        "direction_balance": balance,
        "seed_rows": seed_rows,
        "outcome_access_declaration": config["outcome_access"]["declaration"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=False)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return payload


def _load_a0(context: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    config = context["config"]
    path = _resolve(config["paths"]["a0_report"])
    _require(path.is_file(), f"missing A0 report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    _require(report.get("status") == "a0_pass", "A0 did not pass; A1 is prohibited")
    exact = {
        "config_sha256": context["config_hash"],
        "git_commit": context["git_commit"],
        "capability_summary_sha256": context["capability_hash"],
        "selected_policy_seed": context["selected_seed"],
        "selected_model_sha256": context["model_hash"],
    }
    for field, expected in exact.items():
        _require(report.get(field) == expected, f"A0 provenance field {field} differs")
    return path, report


def _continue_fp32(
    env: Any,
    model: Any,
    *,
    followup_steps: int,
    action_dim: int,
    healthy_z_range: tuple[float, float],
) -> dict[str, Any]:
    observation = _observation(env)
    crossing_step: int | None = None
    steps_executed = 0
    final_healthy, final_z = _health(env, healthy_z_range)
    for step in range(1, followup_steps + 1):
        action = _predict_action(model, observation, action_dim)
        env.unwrapped.data.xfrc_applied[:] = 0.0
        observation, reward, terminated, truncated, _ = env.step(action)
        observation = np.asarray(observation, dtype=np.float64).reshape(-1)
        if not np.isfinite(float(reward)):
            raise RuntimeError("non-finite reward during A1 FP32 follow-up")
        steps_executed = step
        final_healthy, final_z = _health(env, healthy_z_range)
        if bool(truncated):
            raise RuntimeError("unexpected TimeLimit truncation inside the locked A1 horizon")
        if bool(terminated) or not final_healthy:
            crossing_step = step
            break
    return {
        "crossing_within_followup": crossing_step is not None,
        "crossing_step": crossing_step,
        "followup_steps_executed": steps_executed,
        "final_healthy": final_healthy,
        "final_z_m": final_z,
    }


def _direction_descriptives(
    rows: list[dict[str, Any]],
    direction_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    summaries = []
    for index, name in enumerate(direction_names):
        selected = [row for row in rows if int(row["direction_index"]) == index]
        survivors = [row for row in selected if bool(row["immediate_survivor"])]
        crossings = [row for row in survivors if bool(row["crossing_within_followup"])]
        summaries.append(
            {
                "direction_index": index,
                "direction_name": name,
                "assigned_count": len(selected),
                "immediate_survivor_count": len(survivors),
                "crossing_count": len(crossings),
                "crossing_prevalence_among_survivors": (
                    float(len(crossings) / len(survivors)) if survivors else None
                ),
            }
        )
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty A1 table")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_a1(
    context: Mapping[str, Any],
    *,
    env: Any,
    model: Any,
    mujoco_module: Any,
    body_id: int,
) -> dict[str, Any]:
    config = context["config"]
    force = config["force_calibration"]
    environment = config["environment"]
    a0_path, _ = _load_a0(context)
    summary_path = _resolve(config["paths"]["a1_summary"])
    table_path = _resolve(config["paths"]["a1_episode_table"])
    _require(summary_path.parent == table_path.parent, "A1 outputs must share a directory")
    if summary_path.parent.exists():
        raise FileExistsError(f"refusing to overwrite A1 stage: {summary_path.parent}")

    seeds = seed_values(config["seed_blocks"]["fp32_calibration"])
    action_dim = int(environment["action_dim"])
    healthy_range = tuple(float(value) for value in environment["healthy_z_range"])
    phase_by_seed: dict[int, str] = {}
    onset_by_seed: dict[int, dict[str, Any]] = {}
    for position, seed in enumerate(seeds, start=1):
        onset = _roll_to_onset(
            env,
            model,
            episode_seed=seed,
            onset_steps=int(force["force_onset_step"]),
            action_dim=action_dim,
        )
        onset_by_seed[seed] = onset
        if onset["reached_onset"]:
            snapshot = onset["snapshot"]
            phase_by_seed[seed] = phase_descriptor(
                snapshot["arrays"]["qpos"],
                snapshot["arrays"]["qvel"],
                config["phase_descriptor"],
            )
        else:
            phase_by_seed[seed] = "preonset_failure"
        if position % 40 == 0:
            print(
                f"A1 onset snapshots: {position}/{len(seeds)}",
                file=sys.stderr,
                flush=True,
            )

    directions = np.asarray(force["directions_xy"], dtype=np.float64)
    direction_names = tuple(str(value) for value in force["direction_names"])
    assignment = assign_balanced_directions(
        phase_by_seed,
        direction_count=len(directions),
        salt=config["phase_descriptor"]["assignment_salt"],
    )
    balance = direction_balance_summary(
        phase_by_seed,
        assignment,
        direction_count=len(directions),
    )
    _require(
        balance["maximum_within_phase_imbalance"] <= 1
        and balance["maximum_overall_direction_imbalance"] <= 1
        and balance["all_directions_represented"],
        "prospective A1 direction assignment is not balanced",
    )

    episode_rows: list[dict[str, Any]] = []
    force_rows: list[dict[str, Any]] = []
    force_grid = tuple(float(value) for value in force["force_grid_newtons"])
    for force_index, force_newtons in enumerate(force_grid, start=1):
        current_rows: list[dict[str, Any]] = []
        for seed in seeds:
            direction_index = int(assignment[seed])
            base_row: dict[str, Any] = {
                "force_newtons": force_newtons,
                "episode_seed": seed,
                "phase_descriptor": phase_by_seed[seed],
                "direction_index": direction_index,
                "direction_name": direction_names[direction_index],
                "direction_x": float(directions[direction_index, 0]),
                "direction_y": float(directions[direction_index, 1]),
                "reached_force_onset": bool(onset_by_seed[seed]["reached_onset"]),
            }
            if not onset_by_seed[seed]["reached_onset"]:
                row = {
                    **base_row,
                    "preonset_failure_step": onset_by_seed[seed]["failure_step"],
                    "immediate_survivor": False,
                    "pulse_terminated": bool(onset_by_seed[seed]["terminated"]),
                    "pulse_truncated": bool(onset_by_seed[seed]["truncated"]),
                    "post_pulse_z_m": None,
                    "crossing_within_followup": False,
                    "crossing_step": None,
                    "followup_steps_executed": 0,
                    "final_healthy": False,
                    "final_z_m": onset_by_seed[seed]["z_m"],
                }
            else:
                pulse = _transition_from_snapshot(
                    env,
                    model,
                    onset_by_seed[seed]["snapshot"],
                    mujoco_module=mujoco_module,
                    body_id=body_id,
                    force_xy=force_newtons * directions[direction_index],
                    action_dim=action_dim,
                    healthy_z_range=healthy_range,
                )
                immediate_survivor = bool(
                    pulse["healthy"]
                    and not pulse["terminated"]
                    and not pulse["truncated"]
                    and pulse["force_cleared"]
                )
                if immediate_survivor:
                    followup = _continue_fp32(
                        env,
                        model,
                        followup_steps=int(force["followup_steps"]),
                        action_dim=action_dim,
                        healthy_z_range=healthy_range,
                    )
                else:
                    followup = {
                        "crossing_within_followup": False,
                        "crossing_step": None,
                        "followup_steps_executed": 0,
                        "final_healthy": bool(pulse["healthy"]),
                        "final_z_m": float(pulse["z_m"]),
                    }
                row = {
                    **base_row,
                    "preonset_failure_step": None,
                    "immediate_survivor": immediate_survivor,
                    "pulse_terminated": bool(pulse["terminated"]),
                    "pulse_truncated": bool(pulse["truncated"]),
                    "post_pulse_z_m": float(pulse["z_m"]),
                    **followup,
                }
            current_rows.append(row)
            episode_rows.append(row)

        survivors = [row for row in current_rows if row["immediate_survivor"]]
        crossings = [row for row in survivors if row["crossing_within_followup"]]
        survivor_count = len(survivors)
        force_rows.append(
            {
                "force_newtons": force_newtons,
                "episode_count": len(current_rows),
                "nominal_preonset_failure_count": sum(
                    not row["reached_force_onset"] for row in current_rows
                ),
                "immediate_survivor_count": survivor_count,
                "immediate_survival_rate": float(survivor_count / len(current_rows)),
                "crossing_count_among_survivors": len(crossings),
                "crossing_prevalence_among_survivors": (
                    float(len(crossings) / survivor_count) if survivor_count else 0.0
                ),
                "maximum_within_phase_direction_imbalance": balance[
                    "maximum_within_phase_imbalance"
                ],
                "maximum_overall_direction_imbalance": balance[
                    "maximum_overall_direction_imbalance"
                ],
                "all_directions_represented": balance["all_directions_represented"],
                "direction_descriptives": _direction_descriptives(
                    current_rows,
                    direction_names,
                ),
            }
        )
        print(
            f"A1 force grid: {force_index}/{len(force_grid)} ({force_newtons:g} N)",
            file=sys.stderr,
            flush=True,
        )

    selection = select_force(force_rows, force)
    phase_counts = Counter(phase_by_seed.values())
    summary_path.parent.mkdir(parents=True, exist_ok=False)
    _write_csv(table_path, episode_rows)
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": selection["status"],
        "stage": "fp32_only_force_calibration_no_backend_or_clae_access",
        "experiment_id": config["experiment_id"],
        "config_path": str(context["config_path"]),
        "config_sha256": context["config_hash"],
        "git_commit": context["git_commit"],
        "package_versions": context["package_versions"],
        "verified_runtime_files": context["verified_runtime_files"],
        "capability_summary_path": str(context["capability_path"]),
        "capability_summary_sha256": context["capability_hash"],
        "a0_report_path": str(a0_path),
        "a0_report_sha256": _sha256_file(a0_path),
        "selected_policy_seed": context["selected_seed"],
        "selected_model_path": str(context["model_path"]),
        "selected_model_sha256": context["model_hash"],
        "torso_body_id": body_id,
        "force_onset_semantics": (
            "snapshot after 400 nominal transitions; one-step pulse next; "
            "crossing clock starts after immediate post-pulse survival"
        ),
        "calibration_episode_seeds": list(seeds),
        "phase_counts": dict(sorted(phase_counts.items())),
        "phase_by_seed": {str(seed): phase_by_seed[seed] for seed in seeds},
        "direction_assignment": {str(seed): int(assignment[seed]) for seed in seeds},
        "direction_balance": balance,
        "force_selection": selection,
        "episode_table_path": str(table_path),
        "episode_table_sha256": _sha256_file(table_path),
        "next_action": (
            "commit this FP32 force lock before any backend action or outcome access"
            if selection["status"] == "force_selected"
            else config["force_calibration"]["no_admissible_force_action"]
        ),
        "outcome_access_declaration": config["outcome_access"]["declaration"],
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("a0", "a1"), required=True)
    args = parser.parse_args()

    context = _load_context(_resolve(args.config))
    config = context["config"]

    import gymnasium as gym
    import mujoco
    from stable_baselines3 import SAC

    env = gym.make(config["environment"]["id"], **config["environment"]["kwargs"])
    try:
        _validate_runtime_env(env, config)
        model = SAC.load(
            str(context["model_path"]),
            device=config["policy"]["device"],
        )
        body_id = int(
            mujoco.mj_name2id(
                env.unwrapped.model,
                mujoco.mjtObj.mjOBJ_BODY,
                config["force_calibration"]["body_name"],
            )
        )
        _require(body_id >= 0, "locked force body was not found")
        if args.stage == "a0":
            _run_a0(
                context,
                env=env,
                model=model,
                mujoco_module=mujoco,
                body_id=body_id,
            )
        else:
            _run_a1(
                context,
                env=env,
                model=model,
                mujoco_module=mujoco,
                body_id=body_id,
            )
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
