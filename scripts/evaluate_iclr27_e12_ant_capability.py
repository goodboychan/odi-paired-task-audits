#!/usr/bin/env python3
"""Run the fresh capability confirmation for the fixed E12 Ant policy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e10 import seed_values, summarize_capability  # noqa: E402
from aep.iclr27.e12 import validate_preoutcome_lock, verify_runtime_files  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e12_ant73102_actual_bridge_v1.json"
REWARD_INFO_KEYS = (
    "reward_forward",
    "reward_survive",
    "reward_ctrl",
    "reward_contact",
)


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


def _tracked_status() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _package_versions() -> dict[str, str]:
    names = ("gymnasium", "mujoco", "stable-baselines3", "torch")
    return {name: metadata.version(name) for name in names}


def _expected_versions(config: Mapping[str, Any]) -> dict[str, str]:
    return {
        "gymnasium": str(config["environment"]["gymnasium_version"]),
        "mujoco": str(config["environment"]["mujoco_version"]),
        "stable-baselines3": str(config["policy"]["stable_baselines3_version"]),
        "torch": str(config["policy"]["torch_version"]),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _normalized_action(action: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    width = high - low
    if np.any(~np.isfinite(width)) or np.any(width <= 0.0):
        raise ValueError("action bounds must be finite and strictly increasing")
    return 2.0 * (action - low) / width - 1.0


def _evaluate(
    model: Any,
    env: Any,
    *,
    policy_seed: int,
    episode_seeds: tuple[int, ...],
    saturation_threshold: float,
) -> list[dict[str, Any]]:
    action_low = np.asarray(env.action_space.low, dtype=np.float64).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float64).reshape(-1)
    rows: list[dict[str, Any]] = []
    for position, episode_seed in enumerate(episode_seeds, start=1):
        observation, _ = env.reset(seed=episode_seed)
        initial_x = float(env.unwrapped.data.qpos[0])
        episode_return = 0.0
        length = 0
        saturated_count = 0
        action_count = 0
        terminated = False
        truncated = False
        reward_sums = {key: 0.0 for key in REWARD_INFO_KEYS}
        reward_seen = {key: False for key in REWARD_INFO_KEYS}
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
            if action_arr.shape != action_low.shape or not np.all(np.isfinite(action_arr)):
                raise RuntimeError(f"invalid action for episode seed {episode_seed}")
            normalized = _normalized_action(action_arr, action_low, action_high)
            saturated_count += int(
                np.count_nonzero(np.abs(normalized) >= saturation_threshold)
            )
            action_count += int(action_arr.size)
            observation, reward, raw_terminated, raw_truncated, info = env.step(action_arr)
            reward_value = float(reward)
            if not np.isfinite(reward_value):
                raise RuntimeError(f"non-finite reward for episode seed {episode_seed}")
            episode_return += reward_value
            length += 1
            terminated = bool(raw_terminated)
            truncated = bool(raw_truncated)
            for key in REWARD_INFO_KEYS:
                if key in info:
                    component = float(info[key])
                    if not np.isfinite(component):
                        raise RuntimeError(f"non-finite {key} for episode seed {episode_seed}")
                    reward_sums[key] += component
                    reward_seen[key] = True
        row: dict[str, Any] = {
            "policy_seed": int(policy_seed),
            "episode_seed": int(episode_seed),
            "return": float(episode_return),
            "length": int(length),
            "terminated": terminated,
            "truncated": truncated,
            "initial_x_m": initial_x,
            "final_x_m": float(env.unwrapped.data.qpos[0]),
            "forward_progress_m": float(env.unwrapped.data.qpos[0] - initial_x),
            "saturated_action_count": int(saturated_count),
            "action_count": int(action_count),
        }
        for key in REWARD_INFO_KEYS:
            row[f"{key}_sum"] = reward_sums[key] if reward_seen[key] else None
        rows.append(row)
        if position % 20 == 0:
            print(
                f"E12 fresh capability: {position}/{len(episode_seeds)}",
                file=sys.stderr,
                flush=True,
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty capability table")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config_path = _resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_preoutcome_lock(config)
    _require(not _tracked_status(), "tracked worktree must be clean")
    config_hash = _sha256_file(config_path)
    commit = _git_commit()
    verified_files = verify_runtime_files(config, repo_root=REPO_ROOT)
    versions = _package_versions()
    _require(versions == _expected_versions(config), f"package versions differ: {versions}")

    policy = config["policy"]
    model_path = _resolve(policy["model_path"]).resolve()
    summary_path = _resolve(policy["training_summary_path"]).resolve()
    _require(model_path.is_file(), f"missing fixed policy: {model_path}")
    _require(summary_path.is_file(), f"missing training summary: {summary_path}")
    _require(_sha256_file(model_path) == policy["model_sha256"], "model SHA-256 differs")
    _require(
        _sha256_file(summary_path) == policy["training_summary_sha256"],
        "training-summary SHA-256 differs",
    )
    training = json.loads(summary_path.read_text(encoding="utf-8"))
    _require(int(training["seed"]) == int(policy["seed"]), "training seed differs")
    _require(int(training["total_timesteps"]) == 1_000_000, "training budget differs")
    _require(training["evaluation"] is None, "policy was evaluated during training")
    _require(int(training["state_count"]) == 0, "training opened a state panel")

    output_summary = _resolve(config["paths"]["capability_summary"])
    output_table = _resolve(config["paths"]["capability_episode_table"])
    _require(output_summary.parent == output_table.parent, "capability outputs must colocate")
    if output_summary.parent.exists():
        raise FileExistsError(f"refusing to overwrite capability stage: {output_summary.parent}")

    import gymnasium as gym
    from stable_baselines3 import SAC

    env = gym.make(config["environment"]["id"], **config["environment"]["kwargs"])
    try:
        _require(
            tuple(env.observation_space.shape)
            == (int(config["environment"]["observation_dim"]),),
            "runtime observation shape differs",
        )
        _require(
            tuple(env.action_space.shape) == (int(config["environment"]["action_dim"]),),
            "runtime action shape differs",
        )
        model = SAC.load(str(model_path), device=policy["device"])
        episode_seeds = seed_values(config["seed_blocks"]["fresh_capability"])
        rows = _evaluate(
            model,
            env,
            policy_seed=int(policy["seed"]),
            episode_seeds=episode_seeds,
            saturation_threshold=float(
                config["capability_gates"]["normalized_action_abs_threshold"]
            ),
        )
    finally:
        env.close()

    summary = summarize_capability(rows, config["capability_gates"])
    output_summary.parent.mkdir(parents=True, exist_ok=False)
    _write_csv(output_table, rows)
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": (
            "fresh_capability_pass"
            if summary["passes_all_capability_gates"]
            else "fresh_capability_failed_stop_e12"
        ),
        "stage": "fresh_capability_only_no_backend_clae_force_or_injection_access",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "git_commit": commit,
        "package_versions": versions,
        "verified_runtime_files": verified_files,
        "policy_seed": int(policy["seed"]),
        "model_path": str(model_path),
        "model_sha256": policy["model_sha256"],
        "policy_selection_disclosure": config["scope"]["policy_selection_timing"],
        "capability_episode_seeds": list(episode_seeds),
        "capability_gates": config["capability_gates"],
        "capability_summary": summary,
        "episode_table_path": str(output_table),
        "episode_table_sha256": _sha256_file(output_table),
        "next_action": (
            "run A0 and FP32-only A1 on the same locked commit"
            if summary["passes_all_capability_gates"]
            else "stop E12 without force calibration, backend work, or injected outcomes"
        ),
        "outcome_access_declaration": config["outcome_access"]["declaration"],
    }
    with output_summary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
