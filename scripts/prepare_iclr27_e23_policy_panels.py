#!/usr/bin/env python3
"""Prepare outcome-blind E23 policy exports, panels, and calibration inputs."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.iclr27.e18 import sha256_file  # noqa: E402
from aep.iclr27.e20 import calibration_dfc_indices, calibration_indices  # noqa: E402
from aep.iclr27.e23 import (  # noqa: E402
    POLICY_SEEDS,
    validate_panel_design,
    validate_pretraining_lock,
)


DEFAULT_CONFIG = REPO_ROOT / "configs/iclr27_e23_fetchreach_cross_policy_v1.json"
DEFAULT_CAPABILITY = (
    REPO_ROOT / "docs/iclr27/E23/2026-08-03_capability/e23_capability_summary.json"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs/iclr27/E23/fetchreach_cross_policy_v1/preartifact"
DEFAULT_TRACKED_DIR = REPO_ROOT / "docs/iclr27/E23/2026-08-03_panel_lock"


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1"}:
        return True
    if lowered in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _qualified_rows(
    summary: dict[str, Any], *, minimum_qualified: int
) -> list[dict[str, str]]:
    if summary.get("status") != "capability_pass":
        raise RuntimeError("E23 capability family did not pass")
    if bool(summary.get("backend_artifacts_created")) or bool(
        summary.get("backend_outcomes_accessed")
    ):
        raise RuntimeError("E23 capability stage contains backend access")
    manifest_path = _resolve(summary["policy_manifest_path"])
    if sha256_file(manifest_path) != str(summary["policy_manifest_sha256"]):
        raise RuntimeError("E23 capability manifest hash differs")
    rows = _read_csv(manifest_path)
    if tuple(int(row["policy_seed"]) for row in rows) != POLICY_SEEDS:
        raise RuntimeError("E23 capability manifest seed family differs")
    qualified = [row for row in rows if _as_bool(row["capability_pass"])]
    expected = list(summary["family_decision"]["qualified_policy_seeds"])
    if [int(row["policy_seed"]) for row in qualified] != expected:
        raise RuntimeError("E23 qualified-policy order differs")
    recorded_minimum = int(summary["family_decision"]["minimum_qualified_policies"])
    if recorded_minimum != minimum_qualified:
        raise RuntimeError("E23 capability support threshold differs from the config")
    if len(qualified) < minimum_qualified:
        raise RuntimeError("E23 qualified-policy support is below the lock")
    return qualified


def _run_logged(command: list[str], *, stdout_path: Path, stderr_path: Path) -> None:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        subprocess.run(command, cwd=REPO_ROOT, check=True, stdout=stdout, stderr=stderr)


def _collect_panel(
    *,
    model_path: Path,
    output_dir: Path,
    seed_start: int,
    config: dict[str, Any],
    log_dir: Path,
    label: str,
) -> None:
    panel = config["panel_design_after_capability"]
    _run_logged(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/collect_fetch_goal_policy_state_segments.py"),
            "--model-path",
            str(model_path),
            "--output-dir",
            str(output_dir),
            "--env-id",
            str(config["training"]["environment"]),
            "--task-kind",
            "reach",
            "--seed",
            str(seed_start),
            "--episodes",
            str(panel["episodes_per_panel"]),
            "--segment-length",
            str(panel["states_per_episode"]),
            "--segments-per-episode",
            "1",
            "--algorithm",
            "SAC",
            "--model-input",
            "flat",
        ],
        stdout_path=log_dir / f"{label}.stdout.log",
        stderr_path=log_dir / f"{label}.stderr.log",
    )
    summary = _read_json(output_dir / "state_segment_collection_summary.json")
    if int(summary["state_count"]) != int(panel["state_count_per_panel"]):
        raise RuntimeError(f"E23 {label} state count differs")
    if int(summary["episode_count_with_segments"]) != int(panel["episodes_per_panel"]):
        raise RuntimeError(f"E23 {label} episode support differs")


def _export_source(
    *, model_path: Path, states_path: Path, output_dir: Path, policy_seed: int, log_dir: Path
) -> None:
    _run_logged(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/export_mujoco_sac_actor_onnx.py"),
            "--model-path",
            str(model_path),
            "--states-path",
            str(states_path),
            "--output-dir",
            str(output_dir),
            "--policy-id",
            f"iclr27_e23_fetchreach_sac_tanh_seed{policy_seed}",
            "--input-key",
            "observation",
            "--input-name",
            "observation",
            "--output-name",
            "action",
            "--opset",
            "17",
            "--onnx-ir-version",
            "10",
            "--parity-count",
            "256",
            "--action-scale-mode",
            "in_graph",
        ],
        stdout_path=log_dir / "onnx_export.stdout.log",
        stderr_path=log_dir / "onnx_export.stderr.log",
    )
    summary = _read_json(output_dir / "sac_actor_onnx_export_summary.json")
    if summary.get("status") != "ok":
        raise RuntimeError(f"E23 ONNX export failed: seed {policy_seed}")
    if float(summary["torch_wrapper_vs_expected"]["abs_error"]["max"]) > 1.0e-5:
        raise RuntimeError(f"E23 torch parity failed: seed {policy_seed}")
    ort = summary["onnxruntime_vs_expected"]
    if ort.get("status") != "ok" or float(ort["abs_error"]["max"]) > 1.0e-5:
        raise RuntimeError(f"E23 ONNX parity failed: seed {policy_seed}")


def _prepare_variants(
    *, calibration_states: Path, variants_dir: Path, config: dict[str, Any]
) -> list[dict[str, Any]]:
    with np.load(calibration_states, allow_pickle=False) as loaded:
        state_id = np.asarray(loaded["state_id"], dtype=np.int64)
        episode_id = np.asarray(loaded["episode_id"], dtype=np.int64)
        timestep = np.asarray(loaded["t"], dtype=np.int64)
        observation = np.asarray(loaded["observation"], dtype=np.float32)
        pi_fp32 = np.asarray(loaded["pi_fp32"], dtype=np.float32)
    family = config["calibration_family"]
    representative_count = int(family["representative_count"])
    dfc_count = int(family["dfc_count"])
    dfc_positions = calibration_dfc_indices(representative_count, dfc_count)
    variants_dir.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    for variant_id in family["variant_ids"]:
        indices = calibration_indices(
            episode_id,
            timestep,
            variant_id=str(variant_id),
            count=representative_count,
            random_seed=int(family["fixed_random_seed"]),
        )
        variant_dir = variants_dir / str(variant_id)
        variant_dir.mkdir()
        reference_path = variant_dir / "reference_inputs.npz"
        np.savez_compressed(
            reference_path,
            state_id=state_id[indices],
            observation=observation[indices],
            pi_expected_onnx=pi_fp32[indices],
        )
        dfc_path = variant_dir / "dfc64_observations.npy"
        np.save(dfc_path, observation[indices][dfc_positions].astype(np.float32))
        selection_path = variant_dir / "selection.json"
        _write_json(
            selection_path,
            {
                "variant_id": str(variant_id),
                "selection_inputs": ["episode_id", "t", "row_index"],
                "task_outcome_fields_read": [],
                "source_row_indices": indices.tolist(),
                "source_state_ids": state_id[indices].tolist(),
                "episode_ids": sorted(int(value) for value in np.unique(episode_id[indices])),
                "t_min": int(np.min(timestep[indices])),
                "t_max": int(np.max(timestep[indices])),
            },
        )
        records.append(
            {
                "variant_id": str(variant_id),
                "reference_inputs_path": str(reference_path.relative_to(REPO_ROOT)),
                "reference_inputs_sha256": sha256_file(reference_path),
                "dfc64_observations_path": str(dfc_path.relative_to(REPO_ROOT)),
                "dfc64_observations_sha256": sha256_file(dfc_path),
                "selection_path": str(selection_path.relative_to(REPO_ROOT)),
                "selection_sha256": sha256_file(selection_path),
            }
        )
    return records


def run(
    config_path: Path,
    capability_path: Path,
    output_root: Path,
    tracked_dir: Path,
) -> dict[str, Any]:
    config = _read_json(config_path)
    pretraining_checks = validate_pretraining_lock(config)
    panel_checks = validate_panel_design(config)
    capability = _read_json(capability_path)
    if sha256_file(config_path) != str(capability["config_sha256"]):
        raise RuntimeError("E23 config changed after capability execution")
    qualified = _qualified_rows(
        capability,
        minimum_qualified=int(config["capability"]["minimum_qualified_policies"]),
    )
    if output_root.exists() or tracked_dir.exists():
        raise FileExistsError("refusing to overwrite E23 panel preparation")
    output_root.mkdir(parents=True)
    tracked_dir.mkdir(parents=True)

    panel = config["panel_design_after_capability"]
    policy_records: list[dict[str, Any]] = []
    for row in qualified:
        policy_seed = int(row["policy_seed"])
        policy_path = _resolve(row["policy_path"])
        if sha256_file(policy_path) != str(row["policy_sha256"]):
            raise RuntimeError(f"E23 policy hash differs: seed {policy_seed}")
        policy_root = output_root / f"seed{policy_seed}"
        log_dir = policy_root / "logs"
        calibration_dir = policy_root / "calibration_panel"
        measurement_dir = policy_root / "measurement_panel"
        source_dir = policy_root / "source"
        _collect_panel(
            model_path=policy_path,
            output_dir=calibration_dir,
            seed_start=int(panel["calibration_panel_seed_start"]),
            config=config,
            log_dir=log_dir,
            label="calibration_panel",
        )
        _collect_panel(
            model_path=policy_path,
            output_dir=measurement_dir,
            seed_start=int(panel["measurement_panel_seed_start"]),
            config=config,
            log_dir=log_dir,
            label="measurement_panel",
        )
        calibration_states = calibration_dir / "states.npz"
        measurement_states = measurement_dir / "states.npz"
        _export_source(
            model_path=policy_path,
            states_path=calibration_states,
            output_dir=source_dir,
            policy_seed=policy_seed,
            log_dir=log_dir,
        )
        variant_records = _prepare_variants(
            calibration_states=calibration_states,
            variants_dir=policy_root / "variants",
            config=config,
        )
        source_files = {
            name: sha256_file(source_dir / name)
            for name in (
                "sac_actor_tanh.onnx",
                "policy_manifest.json",
                "normalization.json",
                "action_scale.json",
                "sac_actor_reference_outputs.npz",
                "sac_actor_onnx_export_summary.json",
            )
        }
        policy_records.append(
            {
                "policy_seed": policy_seed,
                "policy_path": str(policy_path.relative_to(REPO_ROOT)),
                "policy_sha256": sha256_file(policy_path),
                "calibration_seed_start": int(panel["calibration_panel_seed_start"]),
                "calibration_states_path": str(calibration_states.relative_to(REPO_ROOT)),
                "calibration_states_sha256": sha256_file(calibration_states),
                "measurement_seed_start": int(panel["measurement_panel_seed_start"]),
                "measurement_states_path": str(measurement_states.relative_to(REPO_ROOT)),
                "measurement_states_sha256": sha256_file(measurement_states),
                "source_dir": str(source_dir.relative_to(REPO_ROOT)),
                "source_hashes": source_files,
                "variants": variant_records,
            }
        )

    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "stage": "outcome_blind_policy_export_panel_and_calibration_preparation",
        "status": "prepared_pending_commit_and_artifact_lock",
        "git_commit_before_preparation": _git_head(),
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "capability_summary_path": str(capability_path.relative_to(REPO_ROOT)),
        "capability_summary_sha256": sha256_file(capability_path),
        "pretraining_checks": pretraining_checks,
        "panel_checks": panel_checks,
        "qualified_policy_count": len(policy_records),
        "qualified_policy_seeds": [record["policy_seed"] for record in policy_records],
        "backend_artifacts_created": False,
        "backend_outcomes_accessed": False,
        "calibration_selection_arrays_read": ["state_id", "episode_id", "t", "observation", "pi_fp32"],
        "task_outcome_files_read_for_selection": [],
        "policies": policy_records,
        "next_action": (
            "commit exact policy, source, panel, and calibration-input hashes; then lock "
            "backend compilation before creating artifacts"
        ),
    }
    manifest_path = tracked_dir / "e23_preartifact_manifest.json"
    _write_json(manifest_path, manifest)
    (tracked_dir / "README.md").write_text(
        "# E23 policy and panel lock\n\n"
        "This stage exports every capability-qualified policy and prepares two "
        "disjoint FP32 state panels plus the fixed phase-early, phase-middle, "
        "and fixed-random calibration inputs. No backend artifact or backend "
        "task outcome is accessed. The manifest must be committed before "
        "artifact compilation.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--capability-summary", type=Path, default=DEFAULT_CAPABILITY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tracked-dir", type=Path, default=DEFAULT_TRACKED_DIR)
    args = parser.parse_args()
    run(
        _resolve(args.config),
        _resolve(args.capability_summary),
        _resolve(args.output_root),
        _resolve(args.tracked_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
