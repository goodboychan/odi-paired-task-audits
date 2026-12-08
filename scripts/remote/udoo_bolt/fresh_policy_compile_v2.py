#!/usr/bin/env python3
"""Pinned CPU compile driver shared by disposable preflight and cohort builds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def validate(plan_path):
    plan = read(plan_path)
    root = Path(plan_path).resolve().parent
    for name, digest in plan["bundle_files_sha256"].items():
        if sha(root / name) != digest:
            raise ValueError(f"bundle input changed: {name}")
    if sha(__file__) != plan["driver_sha256"]:
        raise ValueError("compiler driver changed")
    env = plan["compiler_environment"]
    if (platform.node() != env["hostname"] or sys.executable != env["executable"]
            or sha(Path(sys.executable).resolve()) != env["python_binary_sha256"]
            or sha(env["hailo_cli"]) != env["hailo_cli_sha256"]
            or sorted([d.metadata["Name"], d.version] for d in importlib.metadata.distributions()) != env["packages"]):
        raise ValueError("compiler environment changed")
    if plan["artifact_task_outcomes_authorized"]:
        raise ValueError("compile-only driver cannot authorize task outcomes")
    return plan, root


def run_logged(command, directory, name, timeout):
    started = time.monotonic()
    with (directory / f"{name}.stdout.log").open("x") as out, (directory / f"{name}.stderr.log").open("x") as err:
        child = subprocess.Popen(command, cwd=directory, stdout=out, stderr=err, start_new_session=True)
        write(directory / f"{name}.process.json", {"argv": command, "pid": child.pid,
              "started_utc": datetime.now(timezone.utc).isoformat()})
        try:
            code = child.wait(timeout=timeout)
        except BaseException:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            write(directory / f"{name}.exit.json", {"status": "interrupted_or_timeout", "returncode": child.returncode})
            raise
        record = {"status": "completed" if code == 0 else "failed", "returncode": code,
                  "elapsed_seconds": time.monotonic() - started}
        write(directory / f"{name}.exit.json", record)
        if code:
            raise RuntimeError(f"{name} failed; retained evidence, no retry")
        return record


def log_gate(text, plan, spec_name):
    # Reuse the historical audited gate, including completion/skip and clamp markers.
    import compile_mlforsystems_m10_calibration_budget as historical
    return historical._log_gate(text, {"compile_contract": {"build_specs": plan["build_specs"]}},
                                "fresh_policy", spec_name)


def inference(plan_path, har, panel_path, context_name, output):
    plan, _ = validate(plan_path)
    from hailo_sdk_client import ClientRunner, InferenceContext
    with np.load(panel_path, allow_pickle=False) as data:
        obs, expected = data["observation"], data["action"]
    io = plan["io_contract"]
    values = obs.reshape(len(obs), 1, 1, io["obs_dim"])
    runner = ClientRunner(har=str(har))
    with runner.infer_context(InferenceContext[context_name]) as context:
        actions = np.asarray(runner.infer(context, values), dtype=np.float32).reshape(len(obs), -1)
    if actions.shape != (len(obs), io["action_dim"]) or not np.isfinite(actions).all():
        raise ValueError("invalid SDK action field")
    error = float(np.max(np.abs(actions - expected)))
    if context_name == plan["native_context"] and error > io["native_max_abs_tolerance"]:
        raise ValueError("parsed native graph changed FP32 action semantics")
    with Path(output).open("xb") as handle:
        np.save(handle, actions, allow_pickle=False)
    write(str(output) + ".json", {"context": context_name, "rows": len(actions),
          "shape": list(actions.shape), "finite": True, "max_abs_vs_fp32": error,
          "har_sha256": sha(har), "panel_sha256": sha(panel_path), "actions_sha256": sha(output)})


def selected_groups(plan, phase, receipt=None):
    if phase == "preflight":
        return [plan["disposable_group"]]
    if receipt is None:
        raise ValueError("cohort requires a separately sealed preflight authorization")
    r = read(receipt)
    if not r["cohort_compilation_authorized"] or r["artifact_task_outcomes_authorized"]:
        raise ValueError("cohort compilation not authorized")
    if r["driver_sha256"] != plan["driver_sha256"]:
        raise ValueError("authorization names a different driver")
    manifest_path = Path(r["preflight_manifest"])
    if sha(manifest_path) != r["preflight_manifest_sha256"]:
        raise ValueError("preflight evidence changed")
    preflight = read(manifest_path)
    if (not preflight["complete"] or preflight["phase"] != "preflight"
            or preflight["plan_sha256"] != r["plan_sha256"]):
        raise ValueError("preflight not complete for this plan")
    for path, digest in preflight["files"].items():
        if sha(manifest_path.parent / path) != digest:
            raise ValueError("preflight source evidence changed")
    return plan["cohort_groups"]


def execute(plan_path, phase, output, receipt=None):
    plan, root = validate(plan_path)
    groups = selected_groups(plan, phase, receipt)
    if receipt is not None and read(receipt)["plan_sha256"] != sha(plan_path):
        raise ValueError("authorization names a different plan")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "execution.json", {"phase": phase, "plan_sha256": sha(plan_path),
          "driver_sha256": sha(__file__), "started_utc": datetime.now(timezone.utc).isoformat(),
          "environment": plan["compiler_environment"], "environment_overrides": plan["environment_overrides"],
          "artifact_task_outcomes_accessed": False})
    cli, hw = plan["compiler_environment"]["hailo_cli"], plan["hw_arch"]
    infer_command = [sys.executable, str(Path(__file__).resolve()), "infer", "--plan", str(plan_path)]
    records = []
    for group in groups:
        group_dir = output / group["id"]
        group_dir.mkdir()
        parsed = group_dir / "parsed.har"
        run_logged([cli, "parser", "onnx", str(root / group["onnx"]), "--net-name", group["id"],
                    "--har-path", str(parsed), "--hw-arch", hw, "-y", "--tensor-shapes", plan["tensor_shapes"],
                    "--parsing-report-path", str(group_dir / "parsing_report.json")],
                   group_dir, "parse", plan["timeouts"]["parse"])
        run_logged([*infer_command, "--har", str(parsed), "--panel", str(root / group["fidelity"]),
                    "--context", plan["native_context"], "--output", str(group_dir / "native_actions.npy")],
                   group_dir, "native", plan["timeouts"]["infer"])
        for variant, path in group["calibrations"].items():
            variant_dir = group_dir / variant
            variant_dir.mkdir()
            with np.load(root / path, allow_pickle=False) as archive:
                observation = archive["observation"]
            shape = (plan["calibration_rows"], plan["io_contract"]["obs_dim"])
            if observation.shape != shape or observation.dtype != np.float32 or not np.isfinite(observation).all():
                raise ValueError("calibration shape/dtype/finiteness mismatch")
            derived = observation.reshape(shape[0], 1, 1, shape[1])
            calibration = variant_dir / "calibration.npy"
            with calibration.open("xb") as handle:
                np.save(handle, derived, allow_pickle=False)
            if not np.array_equal(np.load(calibration, allow_pickle=False).reshape(shape), observation):
                raise ValueError("4D calibration transform changed values/order")
            for spec_name, spec in plan["build_specs"].items():
                cell = variant_dir / spec_name
                cell.mkdir()
                optimized = cell / "optimized.har"
                run_logged([cli, "optimize", str(parsed), "--hw-arch", hw, "--calib-set-path", str(calibration),
                            "--model-script", str(root / spec["path"]), "--output-har-path", str(optimized)],
                           cell, "optimize", plan["timeouts"]["optimize"])
                text = (cell / "optimize.stdout.log").read_text(errors="replace") + (cell / "optimize.stderr.log").read_text(errors="replace")
                gate = log_gate(text, plan, spec_name)
                write(cell / "optimization_gate.json", gate)
                run_logged([*infer_command, "--har", str(optimized), "--panel", str(root / group["fidelity"]),
                            "--context", plan["quantized_context"], "--output", str(cell / "sdk_actions.npy")],
                           cell, "quantized", plan["timeouts"]["infer"])
                run_logged([cli, "compiler", str(optimized), "--hw-arch", hw, "--output-dir", str(cell)],
                           cell, "compiler", plan["timeouts"]["compiler"])
                hefs = list(cell.glob("*.hef"))
                if len(hefs) != 1 or not hefs[0].stat().st_size:
                    raise ValueError("missing or ambiguous compiled HEF")
                record = {"group": group["id"], "variant": variant, "spec": spec_name,
                          "source_onnx_sha256": sha(root / group["onnx"]), "source_har_sha256": sha(parsed),
                          "input_calibration_sha256": sha(root / path), "derived_calibration_sha256": sha(calibration),
                          "optimized_har_sha256": sha(optimized), "hef_sha256": sha(hefs[0]),
                          "hef": str(hefs[0].relative_to(output)), "optimization_gate": gate,
                          "sdk_actions": str((cell / "sdk_actions.npy").relative_to(output))}
                records.append(record)
                write(cell / "result.json", record)
                print(json.dumps({"completed": len(records), "group": group["id"], "variant": variant, "spec": spec_name}), flush=True)
    expected = sum(len(g["calibrations"]) for g in groups) * len(plan["build_specs"])
    if len(records) != expected:
        raise ValueError("incomplete compile grid")
    write(output / "result.json", {"phase": phase, "plan_sha256": sha(plan_path), "driver_sha256": sha(__file__),
          "records": records, "complete": True, "task_outcomes_accessed": False,
          "files": {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
          "finished_utc": datetime.now(timezone.utc).isoformat()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "infer"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--phase", choices=("preflight", "cohort"), default="preflight")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--har", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--context")
    args = parser.parse_args()
    plan = read(args.plan)
    os.environ.update(plan["environment_overrides"])
    def stop_on_term(signum, frame):
        raise InterruptedError("compile supervisor received SIGTERM")
    signal.signal(signal.SIGTERM, stop_on_term)
    if args.mode == "infer":
        if args.context not in (plan["native_context"], plan["quantized_context"]):
            raise ValueError("unregistered inference context")
        inference(args.plan.resolve(), args.har, args.panel, args.context, args.output)
    else:
        execute(args.plan.resolve(), args.phase, args.output.resolve(), args.receipt)


if __name__ == "__main__":
    main()
