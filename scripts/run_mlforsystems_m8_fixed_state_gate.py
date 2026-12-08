#!/usr/bin/env python3
"""Run the outcome-blind M8 fixed-state Hailo gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from scripts.run_online_backend_rollout_sanity import (  # noqa: E402
    RemoteBackendConfig,
    RemoteBatchPredictor,
)


DEFAULT_PUBLIC_MANIFEST = (
    REPO_ROOT
    / "data/mlforsystems2026/m8_dfc_level1_robustness/stage_a_public_manifest.json"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT
    / "runs/mlforsystems2026/M8/dfc_level1_robustness_v1/stage_a_fixed_state_gate"
)
E20_PANEL = (
    REPO_ROOT
    / "runs/iclr27/E20/fetchreach_calibration_match_v1/measurement_panel/states.npz"
)
E20_PANEL_SHA256 = "c77a361105e7c7fad19fbe67c969897180410598764e74cc5fd3065fda743b80"
E20_DUMP_ROOT = REPO_ROOT / "runs/iclr27/E20/fetchreach_calibration_match_v1/dumps/hailo"
E23_MANIFEST = (
    REPO_ROOT
    / "docs/iclr27/E23/2026-08-03_panel_lock/e23_preartifact_manifest.json"
)
E23_DUMP_ROOT = (
    REPO_ROOT
    / "runs/iclr27/E23/fetchreach_cross_policy_v1/measurement_dumps_v1"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _load_historical_dump(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    ids = np.asarray([int(row["state_id"]) for row in rows], dtype=np.int64)
    actions = np.asarray([row["pi_backend"] for row in rows], dtype=np.float64)
    valid = np.asarray([bool(row.get("valid", True)) for row in rows], dtype=bool)
    if ids.ndim != 1 or actions.shape != (ids.size, 4):
        raise ValueError(f"invalid historical dump shape: {path}")
    if len(set(int(value) for value in ids)) != ids.size or not np.all(valid):
        raise ValueError(f"invalid historical dump rows: {path}")
    if not np.all(np.isfinite(actions)):
        raise ValueError(f"non-finite historical actions: {path}")
    return ids, actions


def _panel_index() -> dict[int, dict[str, str]]:
    if sha256_file(E20_PANEL) != E20_PANEL_SHA256:
        raise RuntimeError("M8 seed-9500 measurement panel hash differs")
    index = {
        9500: {
            "path": str(E20_PANEL),
            "sha256": E20_PANEL_SHA256,
        }
    }
    source = _read_json(E23_MANIFEST)
    for row in source["policies"]:
        seed = int(row["policy_seed"])
        path = REPO_ROOT / str(row["measurement_states_path"])
        expected = str(row["measurement_states_sha256"])
        if sha256_file(path) != expected:
            raise RuntimeError(f"M8 seed-{seed} measurement panel hash differs")
        index[seed] = {"path": str(path), "sha256": expected}
    if set(index) != {9500, *range(9510, 9518)}:
        raise RuntimeError("M8 measurement-panel policy support differs")
    return index


def _historical_dump_path(policy_seed: int, variant_id: str) -> Path:
    if policy_seed == 9500:
        return E20_DUMP_ROOT / variant_id / "repeat0.jsonl"
    return E23_DUMP_ROOT / f"seed{policy_seed}" / f"hailo_{variant_id}" / "repeat0.jsonl"


def _remote_sha256(host: str, paths: list[str]) -> dict[str, str]:
    command = "sha256sum " + " ".join(paths)
    completed = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, command],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        fields[1]: fields[0]
        for line in completed.stdout.splitlines()
        if len(fields := line.split()) >= 2
    }


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty M8 summary")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    public_manifest_path: Path,
    output_root: Path,
    *,
    host: str,
    remote_repo: str,
) -> dict[str, Any]:
    public_manifest = _read_json(public_manifest_path)
    if public_manifest["status"] != "packaged_pending_fixed_state_runtime_gate":
        raise RuntimeError("M8 public compile bundle is not ready for the fixed-state gate")
    if bool(public_manifest["task_outcomes_accessed"]):
        raise RuntimeError("M8 fixed-state gate refuses a task-outcome-authorized bundle")
    artifacts = [dict(row) for row in public_manifest["artifacts"]]
    if len(artifacts) != 48:
        raise RuntimeError("M8 fixed-state gate requires all 48 HEFs")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite M8 fixed-state gate: {output_root}")
    output_root.mkdir(parents=True)

    panels = _panel_index()
    local_runner = REPO_ROOT / "scripts/run_hailo_backend_action_dump.py"
    local_library = REPO_ROOT / "src/aep/gate0/runners.py"
    remote_runner = f"{remote_repo}/scripts/run_hailo_backend_action_dump.py"
    remote_library = f"{remote_repo}/src/aep/gate0/runners.py"
    expected_remote = {
        remote_runner: sha256_file(local_runner),
        remote_library: sha256_file(local_library),
    }
    for row in artifacts:
        local_hef = REPO_ROOT / str(row["public_hef_path"])
        if sha256_file(local_hef) != str(row["public_hef_sha256"]):
            raise RuntimeError(f"M8 local HEF hash differs: {row['cell_id']}/{row['level']}")
        remote_hef = f"{remote_repo}/{row['public_hef_path']}"
        row["remote_hef_path"] = remote_hef
        expected_remote[remote_hef] = str(row["public_hef_sha256"])
    observed_remote = _remote_sha256(host, list(expected_remote))
    for path, expected in expected_remote.items():
        if observed_remote.get(path) != expected:
            raise RuntimeError(f"M8 remote integrity differs: {path}")

    raw: dict[tuple[str, str], np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="aep_m8_fixed_state_") as temporary_name:
        temporary = Path(temporary_name)
        for artifact_index, artifact in enumerate(artifacts):
            cell_id = str(artifact["cell_id"])
            level = str(artifact["level"])
            seed = int(artifact["policy_seed"])
            variant = str(artifact["variant_id"])
            panel_record = panels[seed]
            panel_path = Path(panel_record["path"])
            with np.load(panel_path, allow_pickle=False) as loaded:
                state_ids = np.asarray(loaded["state_id"], dtype=np.int64)
                observations = np.asarray(loaded["observation"], dtype=np.float32)
                fp32 = np.asarray(loaded["pi_fp32"], dtype=np.float64)
            if state_ids.shape != (800,) or observations.shape != (800, 13):
                raise RuntimeError(f"M8 fixed-state panel shape differs: seed {seed}")

            predictor = RemoteBatchPredictor(
                RemoteBackendConfig(
                    backend_id=f"m8_{cell_id}_{level}",
                    runtime="hailo_hef",
                    host=host,
                    remote_repo=remote_repo,
                    remote_python="python3",
                    remote_model_path=str(artifact["remote_hef_path"]),
                    remote_work_dir=f"{remote_repo}/runs/m8_fixed_state_remote",
                    input_key="observation",
                    batch_size=64,
                    interface="pcie",
                ),
                temporary,
                f"m8_fixed_state_{artifact_index:02d}_{cell_id}_{level}",
            )
            repeats = [predictor(observations, state_ids, repeat) for repeat in range(2)]
            if repeats[0].shape != (800, 4) or not np.all(np.isfinite(repeats[0])):
                raise RuntimeError(f"M8 invalid hardware action dump: {cell_id}/{level}")
            maximum_repeat_difference = float(np.max(np.abs(repeats[1] - repeats[0])))
            if maximum_repeat_difference != 0.0:
                raise RuntimeError(f"M8 exact repeatability failed: {cell_id}/{level}")
            dump_dir = output_root / "hardware_dumps" / cell_id / level
            dump_dir.mkdir(parents=True)
            for repeat, actions in enumerate(repeats):
                np.savez_compressed(
                    dump_dir / f"repeat{repeat}.npz",
                    state_id=state_ids,
                    pi_backend=np.asarray(actions, dtype=np.float32),
                    valid=np.ones(state_ids.size, dtype=bool),
                    repeat_id=np.full(state_ids.size, repeat, dtype=np.int64),
                )
            historical_path = _historical_dump_path(seed, variant)
            historical_ids, historical_actions = _load_historical_dump(historical_path)
            if not np.array_equal(historical_ids, state_ids):
                raise RuntimeError(f"M8 historical state support differs: {cell_id}")
            historical_difference = repeats[0] - historical_actions
            fp32_difference = repeats[0] - fp32
            raw[(cell_id, level)] = repeats[0]
            rows.append(
                {
                    "cell_id": cell_id,
                    "cohort": artifact["cohort"],
                    "policy_seed": seed,
                    "variant_id": variant,
                    "level": level,
                    "requested_optimization_level": artifact["requested_optimization_level"],
                    "repeat_exact": True,
                    "maximum_repeat_action_difference": maximum_repeat_difference,
                    "action_sha256": sha256_array(np.asarray(repeats[0], dtype=np.float32)),
                    "rmse_vs_historical_level0": float(
                        np.sqrt(np.mean(np.square(historical_difference)))
                    ),
                    "maximum_absolute_difference_vs_historical_level0": float(
                        np.max(np.abs(historical_difference))
                    ),
                    "rmse_vs_fp32": float(np.sqrt(np.mean(np.square(fp32_difference)))),
                    "maximum_absolute_error_vs_fp32": float(np.max(np.abs(fp32_difference))),
                    "historical_dump_path": str(historical_path.relative_to(REPO_ROOT)),
                    "historical_dump_sha256": sha256_file(historical_path),
                    "measurement_panel_path": str(panel_path.relative_to(REPO_ROOT)),
                    "measurement_panel_sha256": panel_record["sha256"],
                    "hef_sha256": artifact["public_hef_sha256"],
                }
            )
            print(f"[M8 fixed-state] {artifact_index + 1}/48 {cell_id} {level}", flush=True)

    pair_rows: list[dict[str, Any]] = []
    for cell_id in sorted({str(row["cell_id"]) for row in artifacts}):
        level0 = raw[(cell_id, "level0")]
        level1 = raw[(cell_id, "level1")]
        difference = level1 - level0
        metadata = next(row for row in rows if row["cell_id"] == cell_id)
        pair_rows.append(
            {
                "cell_id": cell_id,
                "cohort": metadata["cohort"],
                "policy_seed": metadata["policy_seed"],
                "variant_id": metadata["variant_id"],
                "rmse_level1_minus_level0": float(np.sqrt(np.mean(np.square(difference)))),
                "maximum_absolute_level1_minus_level0": float(np.max(np.abs(difference))),
                "fraction_components_changed": float(np.mean(difference != 0.0)),
            }
        )

    _write_csv(output_root / "m8_fixed_state_artifact_summary.csv", rows)
    _write_csv(output_root / "m8_fixed_state_level_pair_summary.csv", pair_rows)
    manifest = {
        "schema_version": 1,
        "experiment_id": public_manifest["experiment_id"],
        "created_utc": datetime.now(UTC).isoformat(),
        "stage": "A_outcome_blind_fixed_state_runtime_gate",
        "status": "fixed_state_gate_complete_task_outcomes_still_locked",
        "task_outcomes_accessed": False,
        "public_manifest_path": str(public_manifest_path.relative_to(REPO_ROOT)),
        "public_manifest_sha256": sha256_file(public_manifest_path),
        "host": host,
        "remote_repo": remote_repo,
        "remote_integrity": observed_remote,
        "artifact_count": len(rows),
        "base_cell_count": len(pair_rows),
        "all_repeats_exact": all(bool(row["repeat_exact"]) for row in rows),
        "matched_level0_exact_historical_cell_count": sum(
            row["level"] == "level0"
            and row["maximum_absolute_difference_vs_historical_level0"] == 0.0
            for row in rows
        ),
        "level_pair_changed_cell_count": sum(
            row["maximum_absolute_level1_minus_level0"] > 0.0 for row in pair_rows
        ),
        "artifact_summary_path": "m8_fixed_state_artifact_summary.csv",
        "level_pair_summary_path": "m8_fixed_state_level_pair_summary.csv",
    }
    (output_root / "m8_fixed_state_gate_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--host", default="hailo")
    parser.add_argument("--remote-repo", required=True)
    args = parser.parse_args()
    run(
        args.public_manifest.resolve(),
        args.output_root.resolve(),
        host=args.host,
        remote_repo=args.remote_repo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
