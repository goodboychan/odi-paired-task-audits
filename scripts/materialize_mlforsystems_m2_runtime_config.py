#!/usr/bin/env python3
"""Combine the public M2 lock with a user-supplied private Hailo profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m2_dfc_row_order_v1.json"


def materialize(config: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    required = {
        "host",
        "remote_repo",
        "remote_python",
        "remote_artifact_dir",
        "remote_work_dir",
        "remote_runner_path",
    }
    missing = sorted(required.difference(profile))
    if missing:
        raise ValueError(f"runtime profile is missing fields: {', '.join(missing)}")
    runner_sha = str(config["public_runtime_contract"]["remote_runner_sha256"])
    for condition, artifact in config["artifacts"].items():
        artifact.update(
            {
                "host": str(profile["host"]),
                "remote_repo": str(profile["remote_repo"]),
                "remote_python": str(profile["remote_python"]),
                "remote_model_path": str(
                    Path(str(profile["remote_artifact_dir"])) / f"{condition}.hef"
                ),
                "remote_work_dir": str(profile["remote_work_dir"]),
                "remote_runner_path": str(profile["remote_runner_path"]),
                "remote_runner_sha256": runner_sha,
            }
        )
    config["materialized_private_runtime_profile"] = {
        "source": "user supplied; excluded from the public artifact",
        "host": str(profile["host"]),
    }
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    profile_path = args.profile if args.profile.is_absolute() else REPO_ROOT / args.profile
    output_path = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    config = json.loads(config_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    result = materialize(config, profile)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
