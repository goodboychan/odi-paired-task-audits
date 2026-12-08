#!/usr/bin/env python3
"""Evaluate the three locked E10 Ant checkpoints on capability outcomes only."""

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
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e10 import (  # noqa: E402
    choose_capability_candidate,
    seed_values,
    summarize_capability,
    validate_lock,
    verify_locked_runtime_files,
)

DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e10_ant_plan_a_v1.json"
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
    packages = ("gymnasium", "mujoco", "stable-baselines3", "torch")
    return {package: metadata.version(package) for package in packages}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _expected_versions(config: dict[str, Any]) -> dict[str, str]:
    return {
        "gymnasium": config["environment"]["gymnasium_version"],
        "mujoco": config["environment"]["mujoco_version_from_lock"],
        "stable-baselines3": config["policy"]["stable_baselines3_version"],
        "torch": config["policy"]["torch_version"],
    }


def _validate_training_summary(
    summary: dict[str, Any],
    config: dict[str, Any],
    *,
    policy_seed: int,
    model_path: Path,
) -> None:
    policy = config["policy"]
    environment = config["environment"]
    exact_fields = {
        "algorithm": "SAC",
        "env_id": environment["id"],
        "env_kwargs": environment["kwargs"],
        "obs_dim": environment["observation_dim"],
        "action_dim": environment["action_dim"],
        "hidden_dims": policy["hidden_dims"],
        "seed": policy_seed,
        "total_timesteps": policy["total_timesteps"],
        "buffer_size": policy["buffer_size"],
        "learning_starts": policy["learning_starts"],
        "batch_size": policy["batch_size"],
        "ent_coef": policy["ent_coef"],
        "train_freq": policy["train_freq"],
        "gradient_steps": policy["gradient_steps"],
        "device": policy["device"],
    }
    for field, expected in exact_fields.items():
        _require(
            summary.get(field) == expected,
            f"training summary field {field!r} does not match for seed {policy_seed}",
        )
    float_fields = ("learning_rate", "gamma", "tau")
    for field in float_fields:
        _require(
            float(summary[field]) == float(policy[field]),
            f"training summary field {field!r} does not match for seed {policy_seed}",
        )
    _require(
        summary.get("evaluation") is None,
        f"seed {policy_seed} was evaluated during training",
    )
    _require(
        int(summary.get("state_count", -1)) == 0,
        f"seed {policy_seed} opened a training-time state panel",
    )
    _require(
        summary.get("states_path") is None and summary.get("states_hash") is None,
        f"seed {policy_seed} wrote a prohibited training-time state panel",
    )
    _require(
        summary.get("model_hash") == _sha256_file(model_path),
        f"training summary model hash does not match seed {policy_seed}",
    )


def _load_training_records(
    config: dict[str, Any],
    *,
    config_hash: str,
    git_commit: str,
) -> list[dict[str, Any]]:
    output_root = _resolve(config["paths"]["output_root"])
    manifest_path = output_root / "training_complete_manifest.json"
    _require(manifest_path.is_file(), f"missing training manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _require(
        manifest.get("status") == "three_final_checkpoints_trained_not_capability_evaluated",
        "training manifest is not at the locked pre-capability stage",
    )
    _require(
        manifest.get("config_sha256") == config_hash,
        "training manifest config hash does not match",
    )
    _require(
        manifest.get("git_commit") == git_commit,
        "training commit differs from the current execution commit",
    )
    _require(
        manifest.get("package_versions") == _expected_versions(config),
        "training manifest package versions do not match the lock",
    )

    expected_seeds = seed_values(config["policy"]["training_seeds"])
    raw_records = manifest.get("completed_policies", [])
    records_by_seed = {int(item["policy_seed"]): item for item in raw_records}
    _require(
        set(records_by_seed) == set(expected_seeds) and len(raw_records) == 3,
        "training manifest does not contain exactly the three locked policy seeds",
    )
    policy_root = _resolve(config["paths"]["policy_root"]).resolve()
    records: list[dict[str, Any]] = []
    for seed in expected_seeds:
        item = records_by_seed[seed]
        model_path = _resolve(item["model_path"]).resolve()
        summary_path = _resolve(item["training_summary_path"]).resolve()
        _require(
            model_path.is_relative_to(policy_root),
            f"model for seed {seed} is outside the locked policy root",
        )
        _require(model_path.is_file(), f"missing final model for seed {seed}")
        _require(summary_path.is_file(), f"missing training summary for seed {seed}")
        _require(
            _sha256_file(model_path) == item["model_sha256"],
            f"final model hash changed for seed {seed}",
        )
        _require(
            _sha256_file(summary_path) == item["training_summary_sha256"],
            f"training summary hash changed for seed {seed}",
        )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _validate_training_summary(
            summary,
            config,
            policy_seed=seed,
            model_path=model_path,
        )
        records.append(
            {
                "policy_seed": seed,
                "model_path": model_path,
                "model_sha256": item["model_sha256"],
                "training_summary_path": summary_path,
                "training_summary_sha256": item["training_summary_sha256"],
            }
        )
    return records


def _normalized_action(action: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    width = high - low
    if np.any(~np.isfinite(width)) or np.any(width <= 0.0):
        raise ValueError("action bounds must be finite and strictly increasing")
    return 2.0 * (action - low) / width - 1.0


def _evaluate_one_policy(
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
    for episode_seed in episode_seeds:
        obs, _ = env.reset(seed=episode_seed)
        initial_x = float(env.unwrapped.data.qpos[0])
        episode_return = 0.0
        length = 0
        saturated_action_count = 0
        action_count = 0
        terminated = False
        truncated = False
        reward_sums = {key: 0.0 for key in REWARD_INFO_KEYS}
        reward_seen = {key: False for key in REWARD_INFO_KEYS}
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
            if action_arr.shape != action_low.shape or not np.all(np.isfinite(action_arr)):
                raise RuntimeError(
                    f"non-finite or wrong-shape action for policy {policy_seed}, "
                    f"episode seed {episode_seed}"
                )
            normalized = _normalized_action(action_arr, action_low, action_high)
            saturated_action_count += int(
                np.count_nonzero(np.abs(normalized) >= saturation_threshold)
            )
            action_count += int(action_arr.size)
            obs, reward, terminated_raw, truncated_raw, info = env.step(action_arr)
            reward_value = float(reward)
            if not np.isfinite(reward_value):
                raise RuntimeError(
                    f"non-finite reward for policy {policy_seed}, episode seed {episode_seed}"
                )
            episode_return += reward_value
            length += 1
            terminated = bool(terminated_raw)
            truncated = bool(truncated_raw)
            for key in REWARD_INFO_KEYS:
                if key in info:
                    component = float(info[key])
                    if not np.isfinite(component):
                        raise RuntimeError(f"non-finite {key} in episode {episode_seed}")
                    reward_sums[key] += component
                    reward_seen[key] = True

        final_x = float(env.unwrapped.data.qpos[0])
        row: dict[str, Any] = {
            "policy_seed": int(policy_seed),
            "episode_seed": int(episode_seed),
            "return": float(episode_return),
            "length": int(length),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "initial_x_m": initial_x,
            "final_x_m": final_x,
            "forward_progress_m": float(final_x - initial_x),
            "saturated_action_count": int(saturated_action_count),
            "action_count": int(action_count),
        }
        for key in REWARD_INFO_KEYS:
            row[f"{key}_sum"] = reward_sums[key] if reward_seen[key] else None
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty capability table")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config_path = _resolve(args.config)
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
    records = _load_training_records(
        config,
        config_hash=config_hash,
        git_commit=git_commit,
    )

    summary_path = _resolve(config["paths"]["capability_summary"])
    table_path = _resolve(config["paths"]["capability_episode_table"])
    _require(
        summary_path.parent == table_path.parent,
        "capability outputs must share one stage directory",
    )
    capability_dir = summary_path.parent
    if capability_dir.exists():
        raise FileExistsError(f"refusing to overwrite capability stage: {capability_dir}")

    import gymnasium as gym
    from stable_baselines3 import SAC

    episode_seeds = seed_values(config["seed_blocks"]["capability"])
    gates = config["capability_gates"]
    _require(
        len(episode_seeds) == int(gates["episode_count"]),
        "capability seed count differs from the gate lock",
    )
    all_rows: list[dict[str, Any]] = []
    policy_summaries: list[dict[str, Any]] = []
    for record in records:
        env = gym.make(config["environment"]["id"], **config["environment"]["kwargs"])
        try:
            _require(
                tuple(env.observation_space.shape) == (config["environment"]["observation_dim"],),
                "runtime observation shape differs from the lock",
            )
            _require(
                tuple(env.action_space.shape) == (config["environment"]["action_dim"],),
                "runtime action shape differs from the lock",
            )
            model = SAC.load(str(record["model_path"]), device=config["policy"]["device"])
            rows = _evaluate_one_policy(
                model,
                env,
                policy_seed=record["policy_seed"],
                episode_seeds=episode_seeds,
                saturation_threshold=float(gates["normalized_action_abs_threshold"]),
            )
        finally:
            env.close()
        all_rows.extend(rows)
        summary = summarize_capability(rows, gates)
        policy_summaries.append(
            {
                "policy_seed": int(record["policy_seed"]),
                "model_path": str(record["model_path"]),
                "model_sha256": record["model_sha256"],
                **summary,
            }
        )

    selection = choose_capability_candidate(
        policy_summaries,
        minimum_passing=int(gates["minimum_passing_policy_seeds"]),
    )
    capability_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(table_path, all_rows)
    selected_seed = selection["selected_policy_seed"]
    selected_record = next(
        (summary for summary in policy_summaries if int(summary["policy_seed"]) == selected_seed),
        None,
    )
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": (
            "capability_pass_candidate_selected"
            if selection["plan_a_capability_pass"]
            else "capability_failed_stop_plan_a"
        ),
        "stage": "capability_only_no_backend_or_clae_access",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "git_commit": git_commit,
        "package_versions": versions,
        "verified_runtime_files": verified_runtime_files,
        "outcome_access_declaration": config["outcome_access"]["declaration"],
        "shared_capability_episode_seeds": list(episode_seeds),
        "capability_gates": gates,
        "policy_summaries": policy_summaries,
        "selection": selection,
        "selected_policy": selected_record,
        "episode_table_path": str(table_path),
        "episode_table_sha256": _sha256_file(table_path),
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
