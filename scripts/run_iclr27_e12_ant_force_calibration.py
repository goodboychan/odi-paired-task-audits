#!/usr/bin/env python3
"""Run E12 A0 qualification or FP32-only A1 force calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e12 import validate_preoutcome_lock, verify_runtime_files  # noqa: E402
from scripts.run_iclr27_e10_ant_force_calibration import (  # noqa: E402
    _run_a0,
    _run_a1,
    _validate_runtime_env,
)

DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e12_ant73102_actual_bridge_v1.json"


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


def _load_context(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_preoutcome_lock(config)
    _require(not _tracked_status(), "tracked worktree must be clean")
    config_hash = _sha256_file(config_path)
    commit = _git_commit()
    verified_files = verify_runtime_files(config, repo_root=REPO_ROOT)
    versions = _package_versions()
    _require(versions == _expected_versions(config), f"package versions differ: {versions}")

    capability_path = _resolve(config["paths"]["capability_summary"])
    _require(capability_path.is_file(), f"missing E12 capability summary: {capability_path}")
    capability = json.loads(capability_path.read_text(encoding="utf-8"))
    _require(capability.get("status") == "fresh_capability_pass", "fresh capability failed")
    _require(capability.get("config_sha256") == config_hash, "capability config hash differs")
    _require(capability.get("git_commit") == commit, "capability execution commit differs")
    _require(
        bool(capability["capability_summary"]["passes_all_capability_gates"]),
        "fresh capability gates did not all pass",
    )

    policy = config["policy"]
    model_path = _resolve(policy["model_path"]).resolve()
    _require(model_path.is_file(), f"missing fixed policy: {model_path}")
    model_hash = _sha256_file(model_path)
    _require(model_hash == policy["model_sha256"], "model SHA-256 differs")
    _require(capability.get("model_sha256") == model_hash, "capability model hash differs")
    return {
        "config": config,
        "config_path": config_path,
        "config_hash": config_hash,
        "git_commit": commit,
        "package_versions": versions,
        "verified_runtime_files": verified_files,
        "capability_path": capability_path,
        "capability_hash": _sha256_file(capability_path),
        "selected_seed": int(policy["seed"]),
        "model_path": model_path,
        "model_hash": model_hash,
    }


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
        model = SAC.load(str(context["model_path"]), device=config["policy"]["device"])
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
