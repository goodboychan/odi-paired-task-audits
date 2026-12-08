#!/usr/bin/env python3
"""Launch the three prospectively locked E10 Ant final-checkpoint training runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e10 import (  # noqa: E402
    seed_values,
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


def _tracked_status() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _training_command(
    config: dict[str, Any],
    *,
    policy_seed: int,
    python: str,
) -> list[str]:
    environment = config["environment"]
    policy = config["policy"]
    policy_root = _resolve(config["paths"]["policy_root"])
    output_dir = policy_root / f"seed{policy_seed}" / "controller"
    command = [
        python,
        str(REPO_ROOT / "scripts/train_mujoco_sac_controller.py"),
        "--output-dir",
        str(output_dir),
        "--env-id",
        str(environment["id"]),
        "--controller-id",
        f"iclr27_e10_ant_plan_a_seed{policy_seed}",
        "--obs-dim",
        str(environment["observation_dim"]),
        "--action-dim",
        str(environment["action_dim"]),
        "--hidden-dims",
        ",".join(str(value) for value in policy["hidden_dims"]),
        "--seed",
        str(policy_seed),
        "--panel-seed",
        str(policy_seed + 1),
        "--total-timesteps",
        str(policy["total_timesteps"]),
        "--learning-rate",
        str(policy["learning_rate"]),
        "--buffer-size",
        str(policy["buffer_size"]),
        "--learning-starts",
        str(policy["learning_starts"]),
        "--batch-size",
        str(policy["batch_size"]),
        "--gamma",
        str(policy["gamma"]),
        "--tau",
        str(policy["tau"]),
        "--ent-coef",
        str(policy["ent_coef"]),
        "--train-freq",
        str(policy["train_freq"]),
        "--gradient-steps",
        str(policy["gradient_steps"]),
        "--gate-state-count",
        str(policy["training_time_state_panel_count"]),
        "--eval-episodes",
        str(policy["training_time_evaluation_episodes"]),
        "--device",
        str(policy["device"]),
        "--verbose",
        "1",
    ]
    for key, value in environment["kwargs"].items():
        command.extend(["--env-kwarg", f"{key}={json.dumps(value)}"])
    return command


def _package_versions() -> dict[str, str]:
    packages = ("gymnasium", "mujoco", "stable-baselines3", "torch")
    return {package: metadata.version(package) for package in packages}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run training. Without this flag, print the exact commands only.",
    )
    args = parser.parse_args()

    config_path = _resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_lock(config)
    policy_seeds = seed_values(config["policy"]["training_seeds"])
    commands = [
        _training_command(config, policy_seed=seed, python=sys.executable) for seed in policy_seeds
    ]
    dry_run = {
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "policy_seeds": list(policy_seeds),
        "checkpoint_rule": config["policy"]["checkpoint_rule"],
        "commands": commands,
        "execute": bool(args.execute),
    }
    if not args.execute:
        print(json.dumps(dry_run, indent=2, sort_keys=True))
        return 0

    output_root = _resolve(config["paths"]["output_root"])
    if output_root.exists():
        raise FileExistsError(
            f"refusing to start locked training because output root exists: {output_root}"
        )
    if _tracked_status():
        raise RuntimeError("tracked worktree must be clean before locked training")
    verified_runtime_files = verify_locked_runtime_files(config, repo_root=REPO_ROOT)
    versions = _package_versions()
    expected_versions = {
        "gymnasium": config["environment"]["gymnasium_version"],
        "mujoco": config["environment"]["mujoco_version_from_lock"],
        "stable-baselines3": config["policy"]["stable_baselines3_version"],
        "torch": config["policy"]["torch_version"],
    }
    if versions != expected_versions:
        raise RuntimeError(
            f"locked package versions do not match: observed={versions}, expected={expected_versions}"
        )

    output_root.mkdir(parents=True, exist_ok=False)
    launch_manifest = {
        **dry_run,
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "package_versions": versions,
        "verified_runtime_files": verified_runtime_files,
        "status": "training_launched_no_checkpoint_evaluation",
        "outcome_access_declaration": config["outcome_access"]["declaration"],
    }
    launch_path = output_root / "training_launch_manifest.json"
    launch_path.write_text(
        json.dumps(launch_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    completed = []
    for policy_seed, command in zip(policy_seeds, commands, strict=True):
        subprocess.run(command, cwd=REPO_ROOT, check=True)
        model_path = (
            _resolve(config["paths"]["policy_root"])
            / f"seed{policy_seed}"
            / "controller/sb3_sac_model.zip"
        )
        summary_path = model_path.parent / "sac_controller_summary.json"
        if not model_path.is_file() or not summary_path.is_file():
            raise RuntimeError(
                f"training did not produce the locked final files for seed {policy_seed}"
            )
        completed.append(
            {
                "policy_seed": int(policy_seed),
                "model_path": str(model_path),
                "model_sha256": _sha256_file(model_path),
                "training_summary_path": str(summary_path),
                "training_summary_sha256": _sha256_file(summary_path),
            }
        )

    completion = {
        **launch_manifest,
        "completed_utc": datetime.now(UTC).isoformat(),
        "status": "three_final_checkpoints_trained_not_capability_evaluated",
        "completed_policies": completed,
    }
    completion_path = output_root / "training_complete_manifest.json"
    completion_path.write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(completion, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
