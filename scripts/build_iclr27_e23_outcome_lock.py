#!/usr/bin/env python3
"""Build the final E23 pre-outcome lock from committed artifact manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file  # noqa: E402
from aep.iclr27.e23 import CALIBRATION_VARIANTS  # noqa: E402
from aep.iclr27.e23_execution import policy_conditions  # noqa: E402


DEFAULT_PANEL_MANIFEST = (
    REPO_ROOT
    / "docs/iclr27/E23/2026-08-03_panel_lock/e23_preartifact_manifest.json"
)
DEFAULT_COMPILE_MANIFEST = (
    REPO_ROOT
    / "runs/iclr27/E23/fetchreach_cross_policy_v1/compiled_udoo/"
    "e23_compile_manifest.json"
)
DEFAULT_OUTPUT = REPO_ROOT / "configs/iclr27_e23_outcome_v1.json"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT.resolve()))


def _locked_file(path: str | Path) -> dict[str, str]:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"missing E23 locked input: {resolved}")
    return {"path": _relative(resolved), "sha256": sha256_file(resolved)}


def _runtime_artifact(
    row: dict[str, Any],
    *,
    backend: str,
) -> dict[str, Any]:
    policy_seed = int(row["policy_seed"])
    variant_id = str(row["variant_id"])
    if backend == "edgetpu":
        local_path = str(row["edgetpu_path"])
        expected_hash = str(row["edgetpu_sha256"])
        runtime_fields: dict[str, Any] = {
            "runtime": "edgetpu_tflite",
            "host": "coral",
            "remote_python": "/home/chans/research-worker-kit/.venv_coral39/bin/python",
            "remote_runner_path": (
                "/home/chans/workspace/AEP/scripts/"
                "run_tflite_backend_action_dump_standalone.py"
            ),
            "remote_runner_sha256": (
                "400c02442e72ff3f8995e8bd6bee142577c543902b534c7b45ebaafd2591f913"
            ),
            "delegate_library": "/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
            "delegate_device": "usb",
            "batch_size": 64,
        }
    elif backend == "hailo":
        local_path = str(row["hailo_path"])
        expected_hash = str(row["hailo_sha256"])
        runtime_fields = {
            "runtime": "hailo_hef",
            "host": "hailo",
            "remote_python": "python3",
            "remote_runner_path": (
                "/home/chans/workspace/AEP/scripts/run_hailo_backend_action_dump.py"
            ),
            "remote_runner_sha256": (
                "7defd206a5835f4b451ed6e704fffc9483b7e5e4cf8c12140a8ad3a6b24f80fd"
            ),
            "batch_size": 64,
            "interface": "pcie",
        }
    else:
        raise ValueError(f"unsupported E23 backend: {backend}")
    local_model = REPO_ROOT / local_path
    if sha256_file(local_model) != expected_hash:
        raise RuntimeError(
            f"E23 local artifact hash differs: seed {policy_seed}, "
            f"{variant_id}, {backend}"
        )
    return {
        "policy_seed": policy_seed,
        "backend": backend,
        "variant_id": variant_id,
        "local_model_path": local_path,
        "model_sha256": expected_hash,
        "remote_repo": "/home/chans/workspace/AEP",
        "remote_model_path": f"/home/chans/workspace/AEP/{local_path}",
        "remote_work_dir": "/tmp/aep_e23_fetchreach/online",
        **runtime_fields,
    }


def build_lock(
    *,
    panel_manifest_path: Path = DEFAULT_PANEL_MANIFEST,
    compile_manifest_path: Path = DEFAULT_COMPILE_MANIFEST,
) -> dict[str, Any]:
    panel = _read_json(panel_manifest_path)
    compiled = _read_json(compile_manifest_path)
    if panel["status"] != "prepared_pending_commit_and_artifact_lock":
        raise RuntimeError("E23 panel manifest is not ready for outcome locking")
    if compiled["status"] != "compile_complete_pending_runtime_distribution_and_outcome_lock":
        raise RuntimeError("E23 compile manifest is not ready for outcome locking")
    if compiled["panel_manifest_sha256"] != sha256_file(panel_manifest_path):
        raise RuntimeError("E23 compile and panel manifests differ")
    if bool(compiled.get("backend_outcomes_accessed")):
        raise RuntimeError("E23 compile manifest reports backend-outcome access")

    policy_seeds = [int(value) for value in panel["qualified_policy_seeds"]]
    policies = []
    for row in panel["policies"]:
        policy_path = REPO_ROOT / str(row["policy_path"])
        if sha256_file(policy_path) != str(row["policy_sha256"]):
            raise RuntimeError(f"E23 policy hash differs: seed {row['policy_seed']}")
        policies.append(
            {
                "policy_seed": int(row["policy_seed"]),
                "model_path": str(row["policy_path"]),
                "model_sha256": str(row["policy_sha256"]),
            }
        )
    if [row["policy_seed"] for row in policies] != policy_seeds:
        raise RuntimeError("E23 policy order differs from the panel lock")

    compiled_rows = list(compiled["artifacts"])
    expected_cells = {
        (seed, variant) for seed in policy_seeds for variant in CALIBRATION_VARIANTS
    }
    observed_cells = {
        (int(row["policy_seed"]), str(row["variant_id"])) for row in compiled_rows
    }
    if observed_cells != expected_cells or len(compiled_rows) != len(expected_cells):
        raise RuntimeError("E23 compiled artifact family is incomplete")
    artifacts = [
        _runtime_artifact(row, backend=backend)
        for row in compiled_rows
        for backend in ("edgetpu", "hailo")
    ]

    inference_path = REPO_ROOT / "configs/iclr27_e23_policy_inference_v1.json"
    diagnostic_path = REPO_ROOT / "configs/iclr27_e23_measurement_diagnostic_v1.json"
    fixed_inputs = [
        _locked_file(
            "docs/iclr27/E23/2026-08-03_capability/e23_capability_summary.json"
        ),
        _locked_file(panel_manifest_path),
        _locked_file(
            "docs/iclr27/E23/2026-08-03_panel_lock/"
            "e23_compilation_authorization.json"
        ),
        _locked_file(compile_manifest_path),
        _locked_file(
            "runs/iclr27/E23/fetchreach_cross_policy_v1/compiled_udoo/"
            "e23_runtime_artifacts.sha256"
        ),
        *[_locked_file(row["model_path"]) for row in policies],
    ]
    locked_runtime_files = [
        _locked_file("scripts/run_iclr27_e23_outcome.py"),
        _locked_file("scripts/analyze_iclr27_e23_outcome.py"),
        _locked_file("scripts/analyze_iclr27_e23_measurement_diagnostic.py"),
        _locked_file("src/aep/iclr27/e23_execution.py"),
        _locked_file("src/aep/iclr27/e23_outcome.py"),
        _locked_file("scripts/run_tflite_backend_action_dump_standalone.py"),
        _locked_file("scripts/run_hailo_backend_action_dump.py"),
    ]
    return {
        "schema_version": 1,
        "experiment_id": "iclr27_e23_fetchreach_cross_policy_v1",
        "lock_date": "2026-08-03",
        "status": "outcome_locked_before_backend_task_outcomes",
        "role": (
            "E21/E22-informed cross-policy replication of the Hailo "
            "phase-early versus phase-middle task-return contrast"
        ),
        "backend_outcomes_authorized": True,
        "qualified_policy_seeds": policy_seeds,
        "policies": policies,
        "artifacts": artifacts,
        "conditions_per_policy": list(policy_conditions()),
        "evaluation": {
            "seed_start": 123101,
            "seed_count": 256,
            "episode_cap": 50,
            "repeatability_probe_count": 32,
            "repeatability_max_abs_action_difference": 0.0,
        },
        "primary": {
            "backend": "hailo",
            "condition_a": "hailo_phase_early",
            "condition_b": "hailo_phase_middle",
            "estimand": (
                "per-policy mean paired return for phase-early minus phase-middle"
            ),
            "top_level_unit": "independently_trained_policy_seed",
        },
        "environment": {
            "id": "FetchReachDense-v4",
            "action_low": [-1.0, -1.0, -1.0, -1.0],
            "action_high": [1.0, 1.0, 1.0, 1.0],
            "success_distance_m": 0.05,
        },
        "inference_config_path": _relative(inference_path),
        "inference_config_sha256": sha256_file(inference_path),
        "measurement_diagnostic_config_path": _relative(diagnostic_path),
        "measurement_diagnostic_config_sha256": sha256_file(diagnostic_path),
        "panel_manifest_path": _relative(panel_manifest_path),
        "panel_manifest_sha256": sha256_file(panel_manifest_path),
        "compile_manifest_path": _relative(compile_manifest_path),
        "compile_manifest_sha256": sha256_file(compile_manifest_path),
        "paths": {
            "run_root": "runs/iclr27/E23/fetchreach_cross_policy_v1/final_execution",
            "outcome_dir": "runs/iclr27/E23/fetchreach_cross_policy_v1/outcomes_v1",
        },
        "fixed_inputs": fixed_inputs,
        "locked_runtime_files": locked_runtime_files,
        "access_boundary": {
            "measurement_dumps_authorized": True,
            "task_outcomes_accessed_before_this_lock": False,
            "measurement_diagnostic_cannot_gate_or_change_the_outcome_family": True,
        },
        "no_extension": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-manifest", type=Path, default=DEFAULT_PANEL_MANIFEST)
    parser.add_argument("--compile-manifest", type=Path, default=DEFAULT_COMPILE_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    if output.exists():
        raise FileExistsError(f"refusing to overwrite E23 outcome lock: {output}")
    lock = build_lock(
        panel_manifest_path=(
            args.panel_manifest
            if args.panel_manifest.is_absolute()
            else REPO_ROOT / args.panel_manifest
        ),
        compile_manifest_path=(
            args.compile_manifest
            if args.compile_manifest.is_absolute()
            else REPO_ROOT / args.compile_manifest
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(lock, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
