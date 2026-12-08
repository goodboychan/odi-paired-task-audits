#!/usr/bin/env python3
"""Compile the outcome-blind M10 calibration-budget artifacts.

M10 supplies the full 256-row representative set for every seed-9500
calibration rule and crosses two factors that M9 could not separate:

* ``calibset_size`` (64 or 256) -- how many rows the quantizer's statistics
  pass consumes. The DFC default is 64, which is the mechanism behind the
  reported effective first-64 behaviour.
* optimization level (0 or 3) -- whether AdaRound runs. With 256 rows supplied
  AdaRound trains on its full 256-row default in both calibset arms, so no
  build in M10 is clamped.

Run this with the interpreter that owns the Hailo Dataflow Compiler: the
SDK_QUANTIZED emulator gate imports ``hailo_sdk_client`` in-process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_a_v1.json"
)
LOCKED_STATUS = "stage_a_locked_before_calibration_budget_compilation"
CLAMP_MARKER = "didn't have enough data for dataset_size"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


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
    command: list[str], *, cwd: Path, stdout_path: Path, stderr_path: Path
) -> dict[str, Any]:
    start = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        completed = subprocess.run(command, cwd=cwd, check=False, stdout=stdout, stderr=stderr)
    record = {
        "command": command,
        "cwd": _display(cwd),
        "elapsed_seconds": time.perf_counter() - start,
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
        return {"command": command, "returncode": None, "stdout": "", "stderr": str(exc)}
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
    record = config["source_manifests"]["single_policy_family"]
    manifest_path = _resolve(record["path"])
    _verify_hash(manifest_path, str(record["sha256"]), "E20 family manifest")
    manifest = _read_json(manifest_path)

    family = config["single_policy_family"]
    root = _resolve(family["family_root"])
    source_onnx = root / "source" / "sac_actor_tanh.onnx"
    _verify_hash(
        source_onnx,
        str(manifest["source_hashes"]["source/sac_actor_tanh.onnx"]),
        "E20 source ONNX",
    )
    by_variant = {str(row["variant_id"]): row for row in manifest["variants"]}
    supplied = int(family["supplied_rows"])

    cells: list[dict[str, Any]] = []
    for variant in family["variants"]:
        row = by_variant[str(variant)]
        if int(row["representative_count"]) != supplied:
            raise RuntimeError(f"M10 representative count differs for {variant}")
        archive = root / "variants" / str(variant) / str(family["calibration_source"])
        with np.load(archive, allow_pickle=False) as loaded:
            observations = np.asarray(loaded[str(family["calibration_key"])], dtype=np.float32)
        if observations.shape != (supplied, 13):
            raise RuntimeError(
                f"M10 calibration shape differs for {variant}: {observations.shape}"
            )
        stride = np.load(
            root / "variants" / str(variant) / "dfc64_observations.npy", allow_pickle=False
        )
        _verify_hash(
            root / "variants" / str(variant) / "dfc64_observations.npy",
            str(row["dfc64_observations_sha256"]),
            f"E20 {variant} stride-4 array",
        )
        head_matches_stride = bool(np.array_equal(stride, observations[: stride.shape[0]]))
        cells.append(
            {
                "cell_id": f"family_seed9500_{variant}",
                "cohort": "single_policy_eight_rule_family",
                "policy_seed": int(family["policy_seed"]),
                "variant_id": str(variant),
                "onnx_path": source_onnx,
                "onnx_sha256": sha256_file(source_onnx),
                "calibration_archive": archive,
                "calibration_archive_sha256": sha256_file(archive),
                "observations": observations,
                "supplied_rows": supplied,
                "m9_stride_array_is_head_block": head_matches_stride,
            }
        )
    expected = int(config["compile_contract"]["expected_base_cell_count"])
    if len(cells) != expected:
        raise RuntimeError(f"M10 cell count differs: {len(cells)} != {expected}")
    if any(cell["m9_stride_array_is_head_block"] for cell in cells):
        raise RuntimeError(
            "M10 subset disclosure is wrong: some M9 64-row array is the head block"
        )
    return cells


def _load_panel(config: dict[str, Any]) -> dict[str, Any]:
    gate = config["emulator_gate"]
    record = gate["panel"]
    path = _resolve(record["path"])
    _verify_hash(path, str(record["sha256"]), "M10 measurement panel")
    expected = int(gate["expected_panel_states"])
    with np.load(path, allow_pickle=False) as loaded:
        observations = np.asarray(loaded["observation"], dtype=np.float32)
        state_ids = np.asarray(loaded["state_id"], dtype=np.int64)
    if observations.shape != (expected, 13) or state_ids.shape != (expected,):
        raise RuntimeError("M10 measurement panel shape differs")
    return {
        "path": path,
        "sha256": str(record["sha256"]),
        "observations": observations.reshape(expected, 1, 1, 13),
    }


def _log_gate(log: str, config: dict[str, Any], cell_id: str, spec_name: str) -> dict[str, Any]:
    contract = config["compile_contract"]
    spec = contract["build_specs"][spec_name]

    if CLAMP_MARKER in log:
        raise RuntimeError(
            f"M10 no-clamp gate failed for {cell_id}/{spec_name}: a learned stage was clamped"
        )
    if "Reducing optimization level" in log:
        raise RuntimeError(
            f"M10 level gate failed for {cell_id}/{spec_name}: DFC reduced the requested level"
        )

    counts = re.findall(r"Using dataset with\s+(\d+)\s+entries for calibration", log)
    consumed = int(counts[-1]) if counts else None
    if consumed != int(spec["expected_calibration_entries"]):
        raise RuntimeError(
            f"M10 calibration-entry gate failed for {cell_id}/{spec_name}: {consumed}"
        )

    adaround_expected = spec["expected_adaround_entries"]
    adaround_entries = None
    if adaround_expected is not None:
        found = re.findall(r"Using dataset with\s+(\d+)\s+entries for Adaround", log)
        adaround_entries = int(found[-1]) if found else None
        if adaround_entries != int(adaround_expected):
            raise RuntimeError(
                f"M10 Adaround-entry gate failed for {cell_id}/{spec_name}: {adaround_entries}"
            )

    for required in spec["required_log_lines"] + spec["required_substrings"]:
        if str(required) not in log:
            raise RuntimeError(
                f"M10 log gate failed for {cell_id}/{spec_name}: missing {required!r}"
            )
    for forbidden in spec["forbidden_log_lines"]:
        if str(forbidden) in log:
            raise RuntimeError(
                f"M10 log gate failed for {cell_id}/{spec_name}: found {forbidden!r}"
            )

    return {
        "reported_calibration_entries": consumed,
        "reported_adaround_entries": adaround_entries,
        "clamped": False,
        "requested_level_reduced": False,
        "cpu_fallback": "falling back to CPU" in log,
        "learned_stage": str(spec["learned_stage"]),
        "calibset_size": int(spec["calibset_size"]),
    }


def _emulate(optimized_har: Path, observations: np.ndarray) -> np.ndarray:
    from hailo_sdk_client import ClientRunner, InferenceContext

    runner = ClientRunner(har=str(optimized_har))
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        predicted = runner.infer(context, observations)
    actions = np.asarray(predicted, dtype=np.float32).reshape(observations.shape[0], -1)
    if actions.shape != (observations.shape[0], 4) or not np.all(np.isfinite(actions)):
        raise RuntimeError(f"M10 emulator produced an invalid action field: {optimized_har}")
    return actions


def run(config_path: Path, *, hailo_dfc: Path, output_root: Path | None) -> dict[str, Any]:
    config = _read_json(config_path)
    if config["status"] != LOCKED_STATUS:
        raise ValueError("M10 Stage A config is not in the locked compile-only state")
    if bool(config["scope"]["task_outcomes_authorized"]):
        raise ValueError("M10 Stage A must not authorize task outcomes")

    contract = config["compile_contract"]
    specs = contract["build_specs"]
    model_scripts: dict[str, Path] = {}
    for name, spec in specs.items():
        path = _resolve(spec["path"])
        _verify_hash(path, str(spec["sha256"]), f"M10 {name} model script")
        body = path.read_text(encoding="utf-8")
        if (
            f"optimization_level={spec['optimization_level']}" not in body
            or f"calibset_size={spec['calibset_size']}" not in body
        ):
            raise RuntimeError(f"M10 {name} model script body differs: {path}")
        model_scripts[name] = path

    if not hailo_dfc.is_file() or not os.access(hailo_dfc, os.X_OK):
        raise FileNotFoundError(f"Hailo DFC executable is unavailable: {hailo_dfc}")
    version = _capture([str(hailo_dfc), "--version"])
    if str(contract["expected_dfc_version"]) not in f"{version['stdout']}\n{version['stderr']}":
        raise RuntimeError("unexpected Hailo DFC version")

    cells = _load_cells(config)
    panel = _load_panel(config)

    root = output_root or _resolve(config["paths"]["compile_root"])
    root = root.resolve()
    if root.exists():
        raise FileExistsError(f"refusing to overwrite M10 compile root: {root}")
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
    hw_arch = str(contract["hw_arch"])

    parse_root = root / "parsed"
    parse_root.mkdir()
    parsed = parse_root / "aep_m10_s9500.har"
    commands.append(
        _run(
            [
                str(hailo_dfc), "parser", "onnx", str(cells[0]["onnx_path"]),
                "--net-name", "aep_m10_s9500", "--har-path", str(parsed),
                "--hw-arch", hw_arch, "-y", "--tensor-shapes", "observation=[1,13]",
                "--parsing-report-path", str(parse_root / "parsing_report.json"),
            ],
            cwd=parse_root,
            stdout_path=parse_root / "parser.stdout.log",
            stderr_path=parse_root / "parser.stderr.log",
        )
    )

    artifacts: list[dict[str, Any]] = []
    emulated: dict[tuple[str, str], np.ndarray] = {}
    spec_order = list(specs)

    for cell_index, cell in enumerate(cells):
        cell_root = root / str(cell["cell_id"])
        cell_root.mkdir()
        observations = cell.pop("observations")
        derived = observations.reshape(int(cell["supplied_rows"]), 1, 1, 13)
        derived_path = cell_root / "calibration_256_4d.npy"
        np.save(derived_path, derived, allow_pickle=False)
        if not np.array_equal(derived.reshape(observations.shape), observations):
            raise RuntimeError(f"M10 4D reshape changed values for {cell['cell_id']}")

        for spec_name in spec_order:
            output = cell_root / spec_name
            output.mkdir()
            optimized = output / f"aep_m10_{cell['variant_id']}_{spec_name}_optimized.har"
            stdout_path = output / "optimize.stdout.log"
            stderr_path = output / "optimize.stderr.log"
            commands.append(
                _run(
                    [
                        str(hailo_dfc), "optimize", str(parsed), "--hw-arch", hw_arch,
                        "--calib-set-path", str(derived_path),
                        "--model-script", str(model_scripts[spec_name]),
                        "--output-har-path", str(optimized),
                    ],
                    cwd=output,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                )
            )
            log = stdout_path.read_text(encoding="utf-8", errors="replace") + stderr_path.read_text(
                encoding="utf-8", errors="replace"
            )
            log_gate = _log_gate(log, config, str(cell["cell_id"]), spec_name)
            actions = _emulate(optimized, panel["observations"])
            emulated[(str(cell["cell_id"]), spec_name)] = actions

            commands.append(
                _run(
                    [
                        str(hailo_dfc), "compiler", str(optimized), "--hw-arch", hw_arch,
                        "--output-dir", str(output),
                    ],
                    cwd=output,
                    stdout_path=output / "compiler.stdout.log",
                    stderr_path=output / "compiler.stderr.log",
                )
            )
            hefs = sorted(output.glob("*.hef"))
            if len(hefs) != 1:
                raise RuntimeError(
                    f"unexpected M10 HEF count for {cell['cell_id']}/{spec_name}: {len(hefs)}"
                )
            artifacts.append(
                {
                    "cell_id": cell["cell_id"],
                    "cohort": cell["cohort"],
                    "policy_seed": cell["policy_seed"],
                    "variant_id": cell["variant_id"],
                    "build_spec": spec_name,
                    "requested_optimization_level": int(specs[spec_name]["optimization_level"]),
                    "calibset_size": int(specs[spec_name]["calibset_size"]),
                    "onnx_path": _display(Path(cell["onnx_path"])),
                    "onnx_sha256": cell["onnx_sha256"],
                    "calibration_archive_path": _display(Path(cell["calibration_archive"])),
                    "calibration_archive_sha256": cell["calibration_archive_sha256"],
                    "derived_calibration_path": _display(derived_path),
                    "derived_calibration_sha256": sha256_file(derived_path),
                    "supplied_rows": int(cell["supplied_rows"]),
                    "model_script_path": _display(model_scripts[spec_name]),
                    "model_script_sha256": sha256_file(model_scripts[spec_name]),
                    "optimization_log_gate": log_gate,
                    "optimized_har_sha256": sha256_file(optimized),
                    "emulator_panel_path": _display(panel["path"]),
                    "emulator_panel_sha256": panel["sha256"],
                    "emulator_action_sha256": sha256_array(actions),
                    "hef_path": _display(hefs[0]),
                    "hef_sha256": sha256_file(hefs[0]),
                    "hef_size_bytes": hefs[0].stat().st_size,
                }
            )
            print(
                f"[M10 compile] cell {cell_index + 1}/{len(cells)} "
                f"{cell['cell_id']} {spec_name} ok",
                flush=True,
            )

    expected_artifacts = int(contract["expected_artifact_count"])
    if len(artifacts) != expected_artifacts:
        raise RuntimeError(
            f"M10 artifact count differs: {len(artifacts)} != {expected_artifacts}"
        )

    emulator_rows: list[dict[str, Any]] = []
    for cell in cells:
        cell_id = str(cell["cell_id"])
        row: dict[str, Any] = {"cell_id": cell_id}
        for level in ("level0", "level3"):
            small = emulated[(cell_id, f"{level}_calibset64")]
            large = emulated[(cell_id, f"{level}_calibset256")]
            row[f"{level}_budget_rmse"] = float(np.sqrt(np.mean(np.square(large - small))))
            row[f"{level}_budget_changed"] = bool(np.any(large != small))
        for calibset in ("calibset64", "calibset256"):
            base = emulated[(cell_id, f"level0_{calibset}")]
            learned = emulated[(cell_id, f"level3_{calibset}")]
            row[f"{calibset}_level_rmse"] = float(np.sqrt(np.mean(np.square(learned - base))))
            row[f"{calibset}_level_changed"] = bool(np.any(learned != base))
        emulator_rows.append(row)

    for key in (
        "level0_budget_changed",
        "level3_budget_changed",
        "calibset64_level_changed",
        "calibset256_level_changed",
    ):
        failed = [row["cell_id"] for row in emulator_rows if not row[key]]
        if failed:
            raise RuntimeError(f"M10 emulator gate failed on {key} in {failed}")

    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "A_outcome_blind_calibration_budget_compilation",
        "status": "compile_complete_pending_fixed_state_runtime_gate",
        "config_path": _display(config_path),
        "config_sha256": sha256_file(config_path),
        "task_outcomes_accessed": False,
        "environment": environment,
        "build_specs": spec_order,
        "base_cell_count": len(cells),
        "artifact_count": len(artifacts),
        "no_build_was_clamped": True,
        "emulator_gate": {
            "context": str(config["emulator_gate"]["context"]),
            "all_budget_contrasts_change": True,
            "all_level_contrasts_change": True,
            "rows": emulator_rows,
        },
        "artifacts": artifacts,
        "commands": commands,
    }
    manifest_path = root / "m10_stage_a_compile_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[M10 compile] manifest written: {manifest_path}", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hailo-dfc", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    run(
        _resolve(args.config),
        hailo_dfc=args.hailo_dfc.resolve(),
        output_root=_resolve(args.output_root) if args.output_root else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
