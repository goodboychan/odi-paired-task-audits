#!/usr/bin/env python3
"""Compile the outcome-blind M8 DFC level-1 robustness artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m8_dfc_level1_stage_a_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _run(
    command: list[str],
    *,
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
) -> dict[str, Any]:
    start = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            stdout=stdout,
            stderr=stderr,
        )
    elapsed = time.perf_counter() - start
    record = {
        "command": command,
        "cwd": _display(cwd),
        "elapsed_seconds": elapsed,
        "returncode": int(completed.returncode),
        "stdout_path": _display(stdout_path),
        "stderr_path": _display(stderr_path),
    }
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}")
    return record


def _capture(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    except OSError as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
        }
    return {
        "command": command,
        "returncode": int(completed.returncode),
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _verify_hash(path: Path, expected: str, label: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"{label} hash differs: {path}: {observed} != {expected}")


def _load_cells(config: dict[str, Any]) -> list[dict[str, Any]]:
    sources = config["source_manifests"]
    e20_record = sources["single_policy_family"]
    e20_path = _resolve(e20_record["path"])
    _verify_hash(e20_path, str(e20_record["sha256"]), "E20 family manifest")
    e20 = _read_json(e20_path)
    e20_root = _resolve(config["single_policy_family"]["family_root"])
    source_onnx = e20_root / "source" / "sac_actor_tanh.onnx"
    _verify_hash(
        source_onnx,
        str(e20["source_hashes"]["source/sac_actor_tanh.onnx"]),
        "E20 source ONNX",
    )
    e20_by_variant = {str(row["variant_id"]): row for row in e20["variants"]}

    cells: list[dict[str, Any]] = []
    for variant in config["single_policy_family"]["variants"]:
        row = e20_by_variant[str(variant)]
        calibration = e20_root / "variants" / str(variant) / "dfc64_observations.npy"
        _verify_hash(
            calibration,
            str(row["dfc64_observations_sha256"]),
            f"E20 {variant} calibration",
        )
        cells.append(
            {
                "cell_id": f"family_seed9500_{variant}",
                "cohort": "single_policy_eight_rule_family",
                "policy_seed": 9500,
                "variant_id": str(variant),
                "onnx_path": source_onnx,
                "onnx_sha256": sha256_file(source_onnx),
                "calibration_path": calibration,
                "calibration_sha256": sha256_file(calibration),
                "calibration_row_count": int(row["dfc_count"]),
            }
        )

    e23_record = sources["cross_policy_family"]
    e23_path = _resolve(e23_record["path"])
    _verify_hash(e23_path, str(e23_record["sha256"]), "E23 preartifact manifest")
    e23 = _read_json(e23_path)
    by_seed = {int(row["policy_seed"]): row for row in e23["policies"]}
    for policy_seed in config["cross_policy_replication"]["policy_seeds"]:
        policy = by_seed[int(policy_seed)]
        source_dir = _resolve(policy["source_dir"])
        onnx = source_dir / "sac_actor_tanh.onnx"
        _verify_hash(
            onnx,
            str(policy["source_hashes"]["sac_actor_tanh.onnx"]),
            f"E23 seed {policy_seed} source ONNX",
        )
        variants = {str(row["variant_id"]): row for row in policy["variants"]}
        for variant in config["cross_policy_replication"]["variants"]:
            row = variants[str(variant)]
            calibration = _resolve(row["dfc64_observations_path"])
            _verify_hash(
                calibration,
                str(row["dfc64_observations_sha256"]),
                f"E23 seed {policy_seed} {variant} calibration",
            )
            cells.append(
                {
                    "cell_id": f"cross_policy_seed{policy_seed}_{variant}",
                    "cohort": "eight_policy_early_middle_replication",
                    "policy_seed": int(policy_seed),
                    "variant_id": str(variant),
                    "onnx_path": onnx,
                    "onnx_sha256": sha256_file(onnx),
                    "calibration_path": calibration,
                    "calibration_sha256": sha256_file(calibration),
                    "calibration_row_count": int(config["compile_contract"]["expected_consumed_rows"]),
                }
            )
    expected = int(config["compile_contract"]["expected_base_cell_count"])
    if len(cells) != expected:
        raise RuntimeError(f"M8 cell count differs: {len(cells)} != {expected}")
    return cells


def _log_gate(
    log: str,
    config: dict[str, Any],
    cell_id: str,
    level_name: str,
) -> dict[str, Any]:
    counts = re.findall(r"Using dataset with\s+(\d+)\s+entries for calibration", log)
    consumed = int(counts[-1]) if counts else None
    record = {
        "reported_consumed_rows": consumed,
        "cpu_fallback": "falling back to CPU" in log,
        "optimization_level_zero_reduction": "Reducing optimization level to 0" in log,
        "bias_correction_skipped": "Bias Correction skipped" in log,
        "bias_correction_mentioned": "Bias Correction" in log,
        "bias_correction_completed": str(
            config["compile_contract"]["required_level1_completion_log"]
        )
        in log,
    }
    contract = config["compile_contract"]
    level = contract["model_scripts"][level_name]
    if consumed != int(contract["expected_consumed_rows"]):
        raise RuntimeError(
            f"M8 consumed-row gate failed for {cell_id}/{level_name}: {consumed}"
        )
    expected_bias = str(level["expected_bias_correction"])
    if expected_bias == "skipped" and not record["bias_correction_skipped"]:
        raise RuntimeError(
            f"M8 Bias Correction gate failed for {cell_id}/{level_name}: not skipped"
        )
    if expected_bias == "completed":
        if record["optimization_level_zero_reduction"]:
            raise RuntimeError(
                f"M8 level-1 gate failed for {cell_id}: DFC reduced to level 0"
            )
        if record["bias_correction_skipped"]:
            raise RuntimeError(f"M8 Bias Correction gate failed for {cell_id}: skipped")
        if not record["bias_correction_completed"]:
            raise RuntimeError(
                f"M8 Bias Correction gate failed for {cell_id}: no completion evidence"
            )
    return record


def run(config_path: Path, *, hailo_dfc: Path, output_root: Path | None) -> dict[str, Any]:
    config = _read_json(config_path)
    if config["status"] != "stage_a_amended_before_matched_level0_level1_compilation":
        raise ValueError("M8 Stage A config is not in the locked compile-only state")
    if bool(config["scope"]["task_outcomes_authorized"]):
        raise ValueError("M8 Stage A must not authorize task outcomes")
    model_scripts: dict[str, Path] = {}
    for level_name, record in config["compile_contract"]["model_scripts"].items():
        model_script = _resolve(record["path"])
        _verify_hash(model_script, str(record["sha256"]), f"M8 {level_name} model script")
        model_scripts[str(level_name)] = model_script
    if not hailo_dfc.is_file() or not os.access(hailo_dfc, os.X_OK):
        raise FileNotFoundError(f"Hailo DFC executable is unavailable: {hailo_dfc}")
    version = _capture([str(hailo_dfc), "--version"])
    version_text = f"{version['stdout']}\n{version['stderr']}"
    if str(config["compile_contract"]["expected_dfc_version"]) not in version_text:
        raise RuntimeError(f"unexpected Hailo DFC version: {version_text.strip()}")

    cells = _load_cells(config)
    root = output_root or _resolve(config["paths"]["compile_root"])
    root = root.resolve()
    if root.exists():
        raise FileExistsError(f"refusing to overwrite M8 compile root: {root}")
    root.mkdir(parents=True)

    environment = {
        "hostname": socket.gethostname(),
        "hailo_dfc": version,
        "nvidia_smi": _capture(["nvidia-smi", "-L"]),
        "model_scripts": {
            name: {"path": _display(path), "sha256": sha256_file(path)}
            for name, path in model_scripts.items()
        },
    }
    commands: list[dict[str, Any]] = []
    parsed_by_policy: dict[int, Path] = {}
    onnx_by_policy: dict[int, str] = {}
    hw_arch = str(config["compile_contract"]["hw_arch"])

    for cell in cells:
        policy_seed = int(cell["policy_seed"])
        onnx_hash = str(cell["onnx_sha256"])
        if policy_seed in onnx_by_policy and onnx_by_policy[policy_seed] != onnx_hash:
            raise RuntimeError(f"M8 policy {policy_seed} maps to multiple ONNX hashes")
        onnx_by_policy[policy_seed] = onnx_hash
        if policy_seed in parsed_by_policy:
            continue
        parse_root = root / "parsed" / f"seed{policy_seed}"
        parse_root.mkdir(parents=True)
        network_name = f"aep_m8_s{policy_seed}"
        parsed = parse_root / f"{network_name}.har"
        commands.append(
            _run(
                [
                    str(hailo_dfc),
                    "parser",
                    "onnx",
                    str(cell["onnx_path"]),
                    "--net-name",
                    network_name,
                    "--har-path",
                    str(parsed),
                    "--hw-arch",
                    hw_arch,
                    "-y",
                    "--tensor-shapes",
                    "observation=[1,13]",
                    "--parsing-report-path",
                    str(parse_root / "parsing_report.json"),
                ],
                cwd=parse_root,
                stdout_path=parse_root / "parser.stdout.log",
                stderr_path=parse_root / "parser.stderr.log",
            )
        )
        if not parsed.is_file():
            raise RuntimeError(f"M8 parser produced no HAR for policy {policy_seed}")
        parsed_by_policy[policy_seed] = parsed

    artifacts: list[dict[str, Any]] = []
    for cell in cells:
        cell_root = root / str(cell["cell_id"])
        cell_root.mkdir(parents=True)
        policy_seed = int(cell["policy_seed"])
        source_calibration = np.load(Path(cell["calibration_path"]), allow_pickle=False)
        expected_shape = (int(cell["calibration_row_count"]), 13)
        if source_calibration.shape != expected_shape or source_calibration.dtype != np.float32:
            raise RuntimeError(
                f"M8 source calibration contract differs for {cell['cell_id']}: "
                f"{source_calibration.shape}/{source_calibration.dtype}"
            )
        derived = np.asarray(source_calibration, dtype=np.float32).reshape(
            expected_shape[0], 1, 1, expected_shape[1]
        )
        derived_path = cell_root / "calibration_4d.npy"
        np.save(derived_path, derived, allow_pickle=False)
        if not np.array_equal(derived.reshape(expected_shape), source_calibration):
            raise RuntimeError(f"M8 4D reshape changed values for {cell['cell_id']}")

        for level_name in ("level0", "level1"):
            output = cell_root / level_name
            output.mkdir()
            optimized = output / (
                f"aep_m8_s{policy_seed}_{cell['variant_id']}_{level_name}_optimized.har"
            )
            optimize_stdout = output / "optimize.stdout.log"
            optimize_stderr = output / "optimize.stderr.log"
            commands.append(
                _run(
                    [
                        str(hailo_dfc),
                        "optimize",
                        str(parsed_by_policy[policy_seed]),
                        "--hw-arch",
                        hw_arch,
                        "--calib-set-path",
                        str(derived_path),
                        "--model-script",
                        str(model_scripts[level_name]),
                        "--output-har-path",
                        str(optimized),
                    ],
                    cwd=output,
                    stdout_path=optimize_stdout,
                    stderr_path=optimize_stderr,
                )
            )
            optimize_log = optimize_stdout.read_text(
                encoding="utf-8", errors="replace"
            ) + optimize_stderr.read_text(encoding="utf-8", errors="replace")
            log_gate = _log_gate(
                optimize_log,
                config,
                str(cell["cell_id"]),
                level_name,
            )
            commands.append(
                _run(
                    [
                        str(hailo_dfc),
                        "compiler",
                        str(optimized),
                        "--hw-arch",
                        hw_arch,
                        "--output-dir",
                        str(output),
                    ],
                    cwd=output,
                    stdout_path=output / "compiler.stdout.log",
                    stderr_path=output / "compiler.stderr.log",
                )
            )
            hefs = sorted(output.glob("*.hef"))
            if len(hefs) != 1:
                raise RuntimeError(
                    f"unexpected M8 HEF count for {cell['cell_id']}/{level_name}: "
                    f"{len(hefs)}"
                )
            artifacts.append(
                {
                    "cell_id": cell["cell_id"],
                    "cohort": cell["cohort"],
                    "policy_seed": policy_seed,
                    "variant_id": cell["variant_id"],
                    "level": level_name,
                    "requested_optimization_level": int(
                        config["compile_contract"]["model_scripts"][level_name][
                            "optimization_level"
                        ]
                    ),
                    "onnx_path": _display(Path(cell["onnx_path"])),
                    "onnx_sha256": cell["onnx_sha256"],
                    "source_calibration_path": _display(Path(cell["calibration_path"])),
                    "source_calibration_sha256": cell["calibration_sha256"],
                    "derived_calibration_path": _display(derived_path),
                    "derived_calibration_sha256": sha256_file(derived_path),
                    "source_calibration_shape": list(source_calibration.shape),
                    "derived_calibration_shape": list(derived.shape),
                    "calibration_row_count": cell["calibration_row_count"],
                    "value_and_order_equality_after_squeeze": True,
                    "model_script_path": _display(model_scripts[level_name]),
                    "model_script_sha256": sha256_file(model_scripts[level_name]),
                    "optimization_log_gate": log_gate,
                    "hef_path": _display(hefs[0]),
                    "hef_sha256": sha256_file(hefs[0]),
                    "hef_size_bytes": hefs[0].stat().st_size,
                }
            )

    expected_artifacts = int(config["compile_contract"]["expected_artifact_count"])
    if len(artifacts) != expected_artifacts:
        raise RuntimeError(
            f"M8 artifact count differs: {len(artifacts)} != {expected_artifacts}"
        )

    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "stage": "A_outcome_blind_matched_level0_level1_compilation",
        "status": "compile_complete_pending_fixed_state_runtime_gate",
        "config_path": _display(config_path),
        "config_sha256": sha256_file(config_path),
        "task_outcomes_accessed": False,
        "environment": environment,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "commands": commands,
    }
    manifest_path = root / "m8_stage_a_compile_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hailo-dfc", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    config = _resolve(args.config)
    output = _resolve(args.output_root) if args.output_root else None
    run(config, hailo_dfc=args.hailo_dfc.resolve(), output_root=output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
