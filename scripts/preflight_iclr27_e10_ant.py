#!/usr/bin/env python3
"""Validate the prospective E10 Ant lock without importing MuJoCo or opening outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e10 import validate_lock  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e10_ant_plan_a_v1.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _git(command: list[str]) -> str:
    result = subprocess.run(
        ["git", *command],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _check(
    condition: bool,
    message: str,
    checks: list[dict[str, Any]],
) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def build_report(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("E10 config must contain one JSON object")
    checks = validate_lock(config)

    output_root = _resolve(config["paths"]["output_root"])
    _check(
        not output_root.exists(),
        f"prospective output root is absent: {output_root}",
        checks,
    )
    _check(
        bool(config["locked_runtime_files"]),
        "locked runtime file list is non-empty",
        checks,
    )
    verified_files = []
    for item in config["locked_runtime_files"]:
        path = _resolve(item["path"])
        _check(path.is_file(), f"locked runtime file exists: {path}", checks)
        observed = _sha256_file(path)
        _check(
            observed == item["sha256"],
            f"locked runtime file hash matches: {path}",
            checks,
        )
        verified_files.append({"path": str(path), "sha256": observed})

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    environment = config["environment"]
    policy = config["policy"]
    expected_requirements = (
        f"gymnasium[mujoco]=={environment['gymnasium_version']}",
        f"stable-baselines3=={policy['stable_baselines3_version']}",
        f"torch=={policy['torch_version']}",
    )
    for requirement in expected_requirements:
        _check(
            requirement in pyproject,
            f"pyproject contains locked requirement {requirement}",
            checks,
        )
    uv_lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked_versions = {
        str(package["name"]): str(package["version"]) for package in uv_lock["package"]
    }
    expected_lock_versions = {
        "gymnasium": environment["gymnasium_version"],
        "mujoco": environment["mujoco_version_from_lock"],
        "stable-baselines3": policy["stable_baselines3_version"],
        "torch": policy["torch_version"],
    }
    for package, version in expected_lock_versions.items():
        _check(
            locked_versions.get(package) == version,
            f"uv.lock pins {package}=={version}",
            checks,
        )

    tracked_status = _git(["status", "--porcelain", "--untracked-files=no"])
    _check(not tracked_status, "tracked worktree is clean", checks)
    commit = _git(["rev-parse", "HEAD"])
    config_hash = _sha256_file(config_path)
    output_root_text = config["paths"]["output_root"]
    try:
        command_config_path = config_path.relative_to(REPO_ROOT)
    except ValueError:
        command_config_path = config_path
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "preflight_passed_not_started",
        "experiment_id": config["experiment_id"],
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "git_commit": commit,
        "outcome_access_declaration": config["outcome_access"]["declaration"],
        "checks": checks,
        "verified_runtime_files": verified_files,
        "next_commands": [
            (
                "python scripts/run_iclr27_e10_ant_training.py "
                f"--config {command_config_path} --execute"
            ),
            (
                "python scripts/evaluate_iclr27_e10_ant_capability.py "
                f"--config {command_config_path}"
            ),
            (
                "python scripts/run_iclr27_e10_ant_force_calibration.py "
                f"--config {command_config_path} --stage a0"
            ),
            (
                "python scripts/run_iclr27_e10_ant_force_calibration.py "
                f"--config {command_config_path} --stage a1"
            ),
        ],
        "output_root": output_root_text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    config_path = _resolve(args.config)
    report = build_report(config_path)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report_path is not None:
        report_path = _resolve(args.report_path)
        if report_path.exists():
            raise FileExistsError(f"refusing to overwrite {report_path}")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
