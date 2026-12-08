#!/usr/bin/env python3
"""Off-host raw-log/array verification of disposable compiler preflight."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import importlib.util
from pathlib import Path

import numpy as np

import run_fresh_policy_stage_b as b


def verify(bundle, output):
    plan = b.read(bundle / "plan.json")
    result = b.read(output / "result.json")
    driver_path = next(bundle / p for p, h in plan["bundle_files_sha256"].items() if h == plan["driver_sha256"])
    spec = importlib.util.spec_from_file_location("compile_preflight_verifier_driver", driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    if b.sha(driver_path) != plan["driver_sha256"]:
        raise ValueError("driver changed")
    for path, digest in plan["bundle_files_sha256"].items():
        if b.sha(bundle / path) != digest:
            raise ValueError("bundle input changed")
    if (result["phase"] != "preflight" or not result["complete"] or result["task_outcomes_accessed"]
            or result["plan_sha256"] != b.sha(bundle / "plan.json") or result["driver_sha256"] != plan["driver_sha256"]):
        raise ValueError("not a completed preflight for this plan")
    for path, digest in result["files"].items():
        if b.sha(output / path) != digest:
            raise ValueError("preflight evidence changed")
    group = plan["disposable_group"]
    expected = {(group["id"], variant, spec_name) for variant in group["calibrations"] for spec_name in plan["build_specs"]}
    keys = [(r["group"], r["variant"], r["spec"]) for r in result["records"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("incomplete or duplicate preflight grid")
    group_dir = output / group["id"]
    with np.load(bundle / group["fidelity"], allow_pickle=False) as panel:
        fp32 = panel["action"]
    native = np.load(group_dir / "native_actions.npy", allow_pickle=False)
    if native.shape != fp32.shape or not np.isfinite(native).all():
        raise ValueError("native action shape/finiteness")
    native_error = float(np.max(np.abs(native - fp32)))
    if native_error > plan["io_contract"]["native_max_abs_tolerance"]:
        raise ValueError("native action parity")
    cells = []
    for r in result["records"]:
        cell = output / r["group"] / r["variant"] / r["spec"]
        calibration = cell.parent / "calibration.npy"
        with np.load(bundle / group["calibrations"][r["variant"]], allow_pickle=False) as raw:
            original = raw["observation"]
        derived = np.load(calibration, allow_pickle=False)
        if derived.shape != (plan["calibration_rows"], 1, 1, plan["io_contract"]["obs_dim"]) or not np.array_equal(derived.reshape(original.shape), original):
            raise ValueError("calibration transform changed rows")
        checks = {group_dir / "parsed.har": r["source_har_sha256"], calibration: r["derived_calibration_sha256"],
                  bundle / group["onnx"]: r["source_onnx_sha256"], cell / "optimized.har": r["optimized_har_sha256"],
                  bundle / group["calibrations"][r["variant"]]: r["input_calibration_sha256"],
                  output / r["hef"]: r["hef_sha256"]}
        if any(b.sha(p) != h for p, h in checks.items()) or not (output / r["hef"]).stat().st_size:
            raise ValueError("compile artifact identity mismatch")
        text = (cell / "optimize.stdout.log").read_text(errors="replace") + (cell / "optimize.stderr.log").read_text(errors="replace")
        gate = driver.log_gate(text, plan, r["spec"])
        if gate != r["optimization_gate"]:
            raise ValueError("optimization gate differs from raw log")
        for directory, stage in ((group_dir, "parse"), (group_dir, "native"),
                                 (cell, "optimize"), (cell, "quantized"), (cell, "compiler")):
            status = b.read(directory / f"{stage}.exit.json")
            if status["status"] != "completed" or status["returncode"] != 0:
                raise ValueError("failed command in completed preflight")
        actions = np.load(output / r["sdk_actions"], allow_pickle=False)
        if actions.shape != fp32.shape or not np.isfinite(actions).all():
            raise ValueError("quantized action shape/finiteness")
        cells.append({"spec": r["spec"], "gate": gate, "sdk_shape": list(actions.shape),
                      "hef_sha256": r["hef_sha256"],
                      "seconds": {s: b.read(cell / f"{s}.exit.json")["elapsed_seconds"] for s in ("optimize", "quantized", "compiler")}})
    return {"preflight_passed": True, "plan_sha256": b.sha(bundle / "plan.json"),
            "driver_sha256": plan["driver_sha256"], "preflight_manifest_sha256": b.sha(output / "result.json"),
            "native_max_abs_error": native_error, "native_states": len(native), "cells": cells,
            "cohort_compilation_started": False, "artifact_task_outcomes_authorized": False,
            "scope": "Disposable checkpoint, one calibration construction, both fixed full-budget levels on the inventoried CPU compiler. Not cohort validity, target-device validity or task utility. Every cohort cell still has to pass its own compile gates."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.bundle, args.data)
    report.update(created_utc=datetime.now(UTC).isoformat(), verifier_sha256=b.sha(__file__))
    b.write_new(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
