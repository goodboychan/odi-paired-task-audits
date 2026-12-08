#!/usr/bin/env python3
"""Off-host full-cohort compile audit; no device or task execution authority."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import importlib.util
from pathlib import Path

import numpy as np

import run_fresh_policy_stage_b as b
from verify_fresh_policy_stage_b import verify as verify_panels

BASE = b.ROOT / "data/iclr27/fresh_policy_decision_v1"
DOCS = b.ROOT / "docs/iclr27/fresh_policy_decision_v1"


def inside(root, name):
    path = root / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"evidence path escapes root: {name}")
    return path


def verify(bundle, output, authorization=DOCS / "cohort_compile_authorization_v1.json"):
    plan_path = bundle / "plan.json"
    plan, auth = b.read(plan_path), b.read(authorization)
    launch = b.read(DOCS / "cohort_compile_launch_v1.json")
    if (b.sha(authorization) != launch["authorization_sha256"]
            or auth["plan_sha256"] != b.sha(plan_path)
            or auth["driver_sha256"] != plan["driver_sha256"]
            or not auth["cohort_compilation_authorized"] or auth["artifact_task_outcomes_authorized"]):
        raise ValueError("cohort authorization binding changed")
    for name, digest in auth["evidence_files_sha256"].items():
        if b.sha(inside(b.ROOT, name)) != digest:
            raise ValueError(f"authorization evidence changed: {name}")
    for name, digest in plan["bundle_files_sha256"].items():
        if b.sha(inside(bundle, name)) != digest:
            raise ValueError(f"bundle input changed: {name}")
    # Recompute capability, selections and calibration/fidelity independence too.
    verify_panels()
    if (b.sha(b.DEFAULT_PLAN) != plan["stage_b_execution_sha256"]
            or b.sha(DOCS / "stage_b_source_panel_lock_v1.json") != plan["source_panel_lock_sha256"]):
        raise ValueError("source/panel handoff changed")

    result, execution = b.read(output / "result.json"), b.read(output / "execution.json")
    for record in (result, execution):
        if (record["phase"] != "cohort" or record["plan_sha256"] != b.sha(plan_path)
                or record["driver_sha256"] != plan["driver_sha256"]):
            raise ValueError("compile execution binding changed")
    if (not result["complete"] or result["task_outcomes_accessed"]
            or execution["artifact_task_outcomes_accessed"] or execution != launch["execution"]):
        raise ValueError("not a completed compile-only execution")
    if (execution["environment"] != plan["compiler_environment"]
            or execution["environment_overrides"] != plan["environment_overrides"]):
        raise ValueError("compiler environment receipt changed")
    actual_files = {str(p.relative_to(output)) for p in output.rglob("*")
                    if p.is_file() and p != output / "result.json"}
    if actual_files != set(result["files"]):
        raise ValueError("manifest file inventory incomplete or unexpected")
    for name, digest in result["files"].items():
        if b.sha(inside(output, name)) != digest:
            raise ValueError(f"compile evidence changed: {name}")
    groups = {g["id"]: g for g in plan["cohort_groups"]}
    expected = {(g["id"], v, s) for g in plan["cohort_groups"]
                for v in g["calibrations"] for s in plan["build_specs"]}
    records = result["records"]
    keys = [(r["group"], r["variant"], r["spec"]) for r in records]
    if (len(keys) != len(set(keys)) or set(keys) != expected
            or len(keys) != auth["expected_artifacts"]):
        raise ValueError("incomplete, duplicate or unexpected cohort grid")
    cell_receipts = {str(Path(*key) / "result.json") for key in expected}
    if {str(p.relative_to(output)) for p in output.glob("*/*/*/result.json")} != cell_receipts:
        raise ValueError("cell receipt grid differs")

    # Load the bundle-pinned historical gate rather than a potentially drifting import.
    gate_path = bundle / "compile_mlforsystems_m10_calibration_budget.py"
    spec = importlib.util.spec_from_file_location("cohort_historical_gate", gate_path)
    historical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(historical)
    driver_name = next(name for name, digest in plan["bundle_files_sha256"].items()
                       if digest == plan["driver_sha256"])
    argv = launch["driver_processes"][0]["argv"]
    remote_bundle = Path(argv[argv.index("--plan") + 1]).parent
    remote_output = Path(auth["remote_output"])
    env = plan["compiler_environment"]
    cli, hw = env["hailo_cli"], plan["hw_arch"]
    infer = [env["executable"], str(remote_bundle / driver_name), "infer",
             "--plan", str(remote_bundle / "plan.json")]
    command_paths, seconds = set(), {}

    def command(directory, stage, expected_argv):
        process = b.read(directory / f"{stage}.process.json")
        status = b.read(directory / f"{stage}.exit.json")
        if process["argv"] != expected_argv:
            raise ValueError(f"command contract differs: {directory.name}/{stage}")
        if (status["status"] != "completed" or status["returncode"] != 0
                or not np.isfinite(status["elapsed_seconds"]) or status["elapsed_seconds"] < 0):
            raise ValueError("failed or invalid command in completed cohort")
        command_paths.add(str((directory / f"{stage}.exit.json").relative_to(output)))
        seconds[stage] = seconds.get(stage, 0) + status["elapsed_seconds"]

    def inference(directory, name, har, group, context, fp32):
        path = directory / name
        values = np.load(path, allow_pickle=False)
        if values.shape != fp32.shape or values.dtype != fp32.dtype or not np.isfinite(values).all():
            raise ValueError("SDK action shape/dtype/finiteness")
        error = float(np.max(np.abs(values - fp32)))
        metadata = {"context": context, "rows": len(values), "shape": list(values.shape),
                    "finite": True, "max_abs_vs_fp32": error, "har_sha256": b.sha(har),
                    "panel_sha256": b.sha(bundle / group["fidelity"]), "actions_sha256": b.sha(path)}
        if b.read(Path(str(path) + ".json")) != metadata:
            raise ValueError("SDK metadata differs from raw array or bound panel")
        return error

    native_errors = {}
    for identifier, group in groups.items():
        directory, remote = output / identifier, remote_output / identifier
        parsed = directory / "parsed.har"
        with np.load(bundle / group["fidelity"], allow_pickle=False) as panel:
            fp32 = panel["action"]
        error = inference(directory, "native_actions.npy", parsed, group, plan["native_context"], fp32)
        if error > plan["io_contract"]["native_max_abs_tolerance"]:
            raise ValueError("native action parity")
        native_errors[identifier] = error
        command(directory, "parse", [cli, "parser", "onnx", str(remote_bundle / group["onnx"]),
                "--net-name", identifier, "--har-path", str(remote / "parsed.har"), "--hw-arch", hw,
                "-y", "--tensor-shapes", plan["tensor_shapes"], "--parsing-report-path", str(remote / "parsing_report.json")])
        command(directory, "native", [*infer, "--har", str(remote / "parsed.har"), "--panel",
                str(remote_bundle / group["fidelity"]), "--context", plan["native_context"],
                "--output", str(remote / "native_actions.npy")])

    cells = []
    for r in records:
        group = groups[r["group"]]
        relative = Path(r["group"], r["variant"], r["spec"])
        cell, remote = output / relative, remote_output / relative
        if b.read(cell / "result.json") != r:
            raise ValueError("cell receipt differs from final manifest")
        if r["sdk_actions"] != str(relative / "sdk_actions.npy"):
            raise ValueError("SDK path differs from registered cell")
        hefs = list(cell.glob("*.hef"))
        if len(hefs) != 1 or r["hef"] != str(hefs[0].relative_to(output)) or not hefs[0].stat().st_size:
            raise ValueError("missing or ambiguous HEF")
        calibration = cell.parent / "calibration.npy"
        with np.load(bundle / group["calibrations"][r["variant"]], allow_pickle=False) as raw:
            original = raw["observation"]
        derived = np.load(calibration, allow_pickle=False)
        shape = (plan["calibration_rows"], 1, 1, plan["io_contract"]["obs_dim"])
        if (derived.shape != shape or derived.dtype != original.dtype
                or not np.array_equal(derived.reshape(original.shape), original)):
            raise ValueError("calibration transform changed rows or order")
        hashes = {output / r["group"] / "parsed.har": r["source_har_sha256"],
                  calibration: r["derived_calibration_sha256"], bundle / group["onnx"]: r["source_onnx_sha256"],
                  cell / "optimized.har": r["optimized_har_sha256"], hefs[0]: r["hef_sha256"],
                  bundle / group["calibrations"][r["variant"]]: r["input_calibration_sha256"]}
        if any(b.sha(p) != digest for p, digest in hashes.items()):
            raise ValueError("compile artifact identity mismatch")
        logs = "".join((cell / f"optimize.{stream}.log").read_text(errors="replace") for stream in ("stdout", "stderr"))
        gate = historical._log_gate(logs, {"compile_contract": {"build_specs": plan["build_specs"]}},
                                    str(relative), r["spec"])
        if gate["cpu_fallback"]:
            raise ValueError("unexpected compiler fallback")
        if gate != r["optimization_gate"] or gate != b.read(cell / "optimization_gate.json"):
            raise ValueError("optimization gate differs from raw logs")
        with np.load(bundle / group["fidelity"], allow_pickle=False) as panel:
            fp32 = panel["action"]
        inference(cell, "sdk_actions.npy", cell / "optimized.har", group, plan["quantized_context"], fp32)
        build = plan["build_specs"][r["spec"]]
        command(cell, "optimize", [cli, "optimize", str(remote_output / r["group"] / "parsed.har"),
                "--hw-arch", hw, "--calib-set-path", str(remote.parent / "calibration.npy"),
                "--model-script", str(remote_bundle / build["path"]), "--output-har-path", str(remote / "optimized.har")])
        command(cell, "quantized", [*infer, "--har", str(remote / "optimized.har"), "--panel",
                str(remote_bundle / group["fidelity"]), "--context", plan["quantized_context"],
                "--output", str(remote / "sdk_actions.npy")])
        command(cell, "compiler", [cli, "compiler", str(remote / "optimized.har"),
                "--hw-arch", hw, "--output-dir", str(remote)])
        cells.append({"group": r["group"], "variant": r["variant"], "spec": r["spec"],
                      "gate": gate, "sdk_shape": list(fp32.shape), "hef_sha256": r["hef_sha256"]})
    if {str(p.relative_to(output)) for p in output.rglob("*.exit.json")} != command_paths:
        raise ValueError("unexpected command or retry in cohort evidence")
    if {str(p.relative_to(output)).replace(".process.json", ".exit.json")
            for p in output.rglob("*.process.json")} != command_paths:
        raise ValueError("incomplete process/exit inventory")
    elapsed = (datetime.fromisoformat(result["finished_utc"]) - datetime.fromisoformat(execution["started_utc"])).total_seconds()
    if elapsed <= 0 or sum(seconds.values()) > elapsed:
        raise ValueError("invalid sequential campaign duration")
    return {"cohort_compile_passed": True, "policy_count": len(groups), "artifact_count": len(cells),
            "command_count": len(command_paths), "plan_sha256": b.sha(plan_path),
            "driver_sha256": plan["driver_sha256"], "authorization_sha256": b.sha(authorization),
            "manifest_sha256": b.sha(output / "result.json"), "started_utc": execution["started_utc"],
            "finished_utc": result["finished_utc"], "elapsed_seconds": elapsed,
            "command_seconds_by_stage": seconds, "native_max_abs_error_by_policy": native_errors,
            "native_max_abs_error": max(native_errors.values()), "cells": cells,
            "device_execution_started": False, "artifact_task_outcomes_authorized": False,
            "scope": "Raw-evidence compile verification, not an independent recompile. Recomputes source-panel validity, native parity, calibration transforms, pinned log gates and SDK metadata; checks every recorded command and artifact. Does not establish target-device fidelity, task qualification or decision utility. Stage C still requires a separately sealed runtime/fingerprint and task-runner contract."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BASE / "compile_bundle_v2")
    parser.add_argument("--data", type=Path, default=BASE / "cohort_compile_v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.bundle, args.data)
    report.update(created_utc=datetime.now(UTC).isoformat(), verifier_sha256=b.sha(__file__))
    b.write_new(args.out, report)
    print({k: v for k, v in report.items() if k != "cells"})


if __name__ == "__main__":
    main()
