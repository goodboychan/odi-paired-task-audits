#!/usr/bin/env python3
"""Prepare, smoke, collect and independently audit target-panel fingerprints."""
from __future__ import annotations

import argparse
import base64
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import signal
import subprocess

import numpy as np

import run_fresh_policy_stage_b as b
import verify_fresh_policy_cohort_compile as compile_audit
from verify_fresh_policy_compile import verify as preflight_audit
from remote.udoo_bolt.fresh_policy_compile_v2 import run_logged

BASE, DOCS = compile_audit.BASE, compile_audit.DOCS
DRIVER = b.ROOT / "scripts/remote/raspberrypi_hailo/fresh_policy_fingerprint_v1.py"
HELPER = b.ROOT / "src/aep/gate0/runners.py"
HISTORICAL = b.ROOT / "configs/iclr27_e23_outcome_v1.json"
BUNDLE = BASE / "fingerprint_bundle_v1"
INVENTORY = DOCS / "stage_c_runtime_inventory_v1.json"


def module():
    spec = importlib.util.spec_from_file_location("fresh_device_collector", DRIVER)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def parse_record(text):
    marker = module().SENTINEL
    lines = [line[len(marker):] for line in text.splitlines() if line.startswith(marker)]
    if len(lines) != 1:
        raise ValueError("missing or duplicate device record")
    return json.loads(lines[0])


def inventory():
    if INVENTORY.exists():
        raise FileExistsError(INVENTORY)
    historical = next(x for x in b.read(HISTORICAL)["artifacts"] if x["backend"] == "hailo")
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", historical["host"],
               shlex.join([historical["remote_python"], "-B", "-c", DRIVER.read_text(), "inventory"])]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
    b.write_new(INVENTORY, {"observed_utc": datetime.now(UTC).isoformat(),
                          "probe_sha256": b.sha(DRIVER), "environment": parse_record(result.stdout),
                          "transport": {"host": historical["host"],
                                        "remote_root": str(Path(historical["remote_repo"]) / "runs/iclr27/fresh_policy_decision_v1/stage_c_v1")},
                          "source": str(HISTORICAL.relative_to(b.ROOT)), "source_sha256": b.sha(HISTORICAL),
                          "stderr": result.stderr, "no_inference_executed": True})


def prepare():
    report = compile_audit.verify(BASE / "compile_bundle_v2", BASE / "cohort_compile_v1")
    saved = b.read(DOCS / "cohort_compile_audit_v1.json")
    if report != {k: v for k, v in saved.items() if k not in ("created_utc", "verifier_sha256")}:
        raise ValueError("cohort compile audit differs")
    preflight_audit(BASE / "compile_bundle_v2", BASE / "compile_preflight_v2")
    config, stage_b = b.stage_a.protocol(), b.read(b.DEFAULT_PLAN)
    cp = b.read(BASE / "compile_bundle_v2/plan.json")
    inv = b.read(INVENTORY)
    BUNDLE.mkdir(parents=True, exist_ok=False)
    files = {}
    def copy(path, relative):
        target = BUNDLE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        files[relative] = b.sha(path)
        if b.sha(target) != files[relative]:
            raise ValueError("bundle copy mismatch")
        return relative
    copy(DRIVER, DRIVER.name)
    copy(HELPER, "gate0_runners.py")
    groups = {g["id"]: g for g in [cp["disposable_group"], *cp["cohort_groups"]]}
    cells = {}
    for phase, compile_dir in (("smoke", "compile_preflight_v2"), ("cohort", "cohort_compile_v1")):
        cells[phase] = []
        for r in b.read(BASE / compile_dir / "result.json")["records"]:
            group = groups[r["group"]]
            panel_source = BASE / "compile_bundle_v2" / group["fidelity"]
            panel_name = f"panels/{r['group']}.npy"
            if panel_name not in files:
                target = BUNDLE / panel_name
                target.parent.mkdir(exist_ok=True)
                with np.load(panel_source, allow_pickle=False) as raw, target.open("xb") as handle:
                    np.save(handle, raw["observation"], allow_pickle=False)
                files[panel_name] = b.sha(target)
            identifier = "__".join(r[k] for k in ("group", "variant", "spec"))
            hef_name = copy(BASE / compile_dir / r["hef"], f"hefs/{identifier}.hef")
            source = b.ROOT / stage_b["smoke_output"] if phase == "smoke" else b.ROOT / stage_b["output"] / r["group"]
            scale, normal = [b.read(source / "export" / name) for name in ("action_scale.json", "normalization.json")]
            io = {"obs_dim": cp["io_contract"]["obs_dim"], "action_dim": cp["io_contract"]["action_dim"],
                  "input_shape": [1, 1, cp["io_contract"]["obs_dim"]],
                  "output_shape": [1, 1, cp["io_contract"]["action_dim"]],
                  "normalization": normal, "action_scale": scale,
                  "observation_semantics": config["task"]["io_contract"],
                  "external_clip": True, "input_dtype": "float32", "output_dtype": "float32",
                  "row_batch_size": 1, "interface": "PCIe", "quantized_streams": False}
            cells[phase].append({"id": identifier, "group": r["group"], "variant": r["variant"], "spec": r["spec"],
                                 "hef": hef_name, "hef_sha256": files[hef_name], "panel": panel_name,
                                 "panel_sha256": files[panel_name], "io": io,
                                 "source_panel": str(panel_source.relative_to(b.ROOT)),
                                 "source_panel_sha256": b.sha(panel_source)})
    repeats, remainder = divmod(config["cost_ceilings_before_failures"]["artifact_fidelity_input_evaluations_two_repeats"],
                               config["compile"]["total_artifacts"] * config["panels"]["fidelity_rows"])
    if remainder or repeats < 2:
        raise ValueError("protocol repeat accounting inconsistent")
    pins = [b.stage_a.PROTOCOL, b.DEFAULT_PLAN, DOCS / "cohort_compile_audit_v1.json",
            BASE / "cohort_compile_v1/result.json", BASE / "compile_preflight_v2/result.json",
            BASE / "compile_bundle_v2/plan.json", INVENTORY, Path(__file__), DRIVER, HELPER,
            b.ROOT / "scripts/remote/udoo_bolt/fresh_policy_compile_v2.py",
            b.ROOT / "scripts/run_fresh_policy_stage_a.py", b.ROOT / "scripts/run_fresh_policy_stage_b.py"]
    plan = {"stage": "C_target_fingerprint_before_task", "created_utc": datetime.now(UTC).isoformat(),
            "driver": DRIVER.name, "driver_sha256": b.sha(DRIVER), "historical_helper": "gate0_runners.py",
            "files": files, "source_files": {str(p.relative_to(b.ROOT)): b.sha(p) for p in pins},
            "environment": inv["environment"], "transport": inv["transport"],
            "smoke_cells": cells["smoke"], "cohort_cells": cells["cohort"],
            "repeats": repeats, "panel_rows": config["panels"]["fidelity_rows"],
            "runtime_log_pattern": r"hailort(\.\d+)?\.log", "cohort_receipt_name": "cohort_permission.json",
            "task_outcomes_authorized": False, "artifact_task_outcomes_authorized": False,
            "execution": {"one_interpreter_per_cell_repeat": True, "configures_per_process": 1,
                          "activations_per_process": 1, "infer_calls_per_process": config["panels"]["fidelity_rows"],
                          "order": "stored_panel_row_order", "timeout_seconds": 300, "kill_after_seconds": 5,
                          "local_timeout_grace_seconds": 30, "automatic_retries": 0},
            "timeout_basis": "Administrative ceiling fixed before device outcomes; not a latency forecast.",
            "registered_predictions": [
                {"id": "F1", "prediction": "Disposable new path reproduces the historical single-row Hailo path exactly.",
                 "falsified_if": "Any raw-output byte differs on either full disposable panel or smoke fails."},
                {"id": "F2", "prediction": "All registered HEFs produce finite, correctly shaped target action fields.",
                 "falsified_if": "Any input/output contract violation, missing cell, timeout or failed process."},
                {"id": "F3", "prediction": "Two independent-process full-panel repeats are bit identical for each HEF.",
                 "falsified_if": "Any raw or clipped action byte differs. No averaging, dropping cells or replacement."}],
            "prohibitions": ["No task audit or holdout execution; no access to task returns on device.",
                             "No cohort fingerprints before separately verified disposable smoke and permission.",
                             "No output-based exclusion, panel replacement, batch change, retry, threshold change or averaging.",
                             "Do not equate finite-panel repeatability with determinism on unmeasured states or runtime conditions.",
                             "Do not substitute emulator outputs for target measurements or gate on quantized RMSE improvement."],
            "my_honest_expectation": "Historical Hailo repeats were stable, but this fresh full-budget cohort and exact single-row path are untested. Shape, runtime compatibility and repeatability remain real failure gates.",
            "isolation": "Input-only bundle and stdout collection, not account/process isolation. Only observations and HEFs are transferred; reference FP32/SDK outputs and task seeds remain local.",
            "failure": "Stop at first failed process or cell validation, retain partial evidence and record failure. No automatic retry. Later change requires an append-only amendment and a new bundle."}
    b.write_new(BUNDLE / "plan.json", plan)
    print({"plan_sha256": b.sha(BUNDLE / "plan.json"), "cohort_cells": len(cells["cohort"]), "repeats": repeats})


def validate_bundle(bundle):
    plan = b.read(bundle / "plan.json")
    for name, digest in plan["source_files"].items():
        if b.sha(b.ROOT / name) != digest:
            raise ValueError(f"pinned source changed: {name}")
    for name, digest in plan["files"].items():
        if b.sha(module().safe_path(bundle, name)) != digest:
            raise ValueError(f"bundle changed: {name}")
    if plan["artifact_task_outcomes_authorized"]:
        raise ValueError("task outcomes not authorized here")
    for phase in ("smoke", "cohort"):
        for cell in plan[phase + "_cells"]:
            source = b.ROOT / cell["source_panel"]
            if b.sha(source) != cell["source_panel_sha256"]:
                raise ValueError("source panel changed")
            with np.load(source, allow_pickle=False) as raw:
                if not np.array_equal(raw["observation"], np.load(bundle / cell["panel"], allow_pickle=False)):
                    raise ValueError("transferred panel differs from source observations")
    return plan


def verify_record(record, plan, cell, phase, repeat, historical, plan_sha):
    shape = (plan["panel_rows"], cell["io"]["action_dim"])
    contract = {"cell_id": cell["id"], "hef_sha256": cell["hef_sha256"], "panel_sha256": cell["panel_sha256"],
                "io": cell["io"], "order": plan["execution"]["order"], "shape": list(shape), "dtype": "<f4"}
    expected = {"phase": phase, "repeat": repeat, "historical": historical, "contract": contract,
                "plan_sha256": plan_sha, "driver_sha256": plan["driver_sha256"],
                "calls": plan["execution"]["infer_calls_per_process"],
                "configures": plan["execution"]["configures_per_process"],
                "activations": plan["execution"]["activations_per_process"], "task_outcomes_accessed": False}
    if any(record[k] != v for k, v in expected.items()):
        raise ValueError("device record identity or execution shape differs")
    arrays = {}
    for kind in ("raw", "applied"):
        raw = base64.b64decode(record[kind + "_b64"], validate=True)
        values = np.frombuffer(raw, dtype="<f4").reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite device output")
        digest = hashlib.sha256(module().canonical(contract) + raw).hexdigest()
        if digest != record[kind + "_fingerprint"]:
            raise ValueError("fingerprint differs from raw bytes")
        arrays[kind] = values
    bounds = np.asarray(cell["io"]["action_scale"]["bounds"], dtype=np.float32)
    applied = np.clip(arrays["raw"], bounds[:, 0], bounds[:, 1]).astype("<f4")
    if applied.tobytes() != arrays["applied"].tobytes():
        raise ValueError("applied action differs from external clipping")
    if not historical:
        streams = record["streams"]
        if (streams["input_shape"] != cell["io"]["input_shape"]
                or streams["output_shape"] != cell["io"]["output_shape"]
                or not streams["input_name"] or not streams["output_name"]):
            raise ValueError("stream contract differs")
    return arrays


def verify(bundle, output, phase):
    plan = validate_bundle(bundle)
    manifest = b.read(output / "result.json")
    plan_sha = b.sha(bundle / "plan.json")
    if (manifest["phase"] != phase or manifest["plan_sha256"] != plan_sha
            or not manifest["complete"] or manifest["task_outcomes_accessed"]):
        raise ValueError("incomplete fingerprint campaign")
    expected = {(c["id"], r, False) for c in plan[phase + "_cells"] for r in range(plan["repeats"])}
    if phase == "smoke":
        expected |= {(c["id"], 0, True) for c in plan["smoke_cells"]}
    records = manifest["records"]
    keys = [(r["cell_id"], r["repeat"], r["historical"]) for r in records]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("missing, duplicate or unexpected fingerprint grid")
    for name, digest in manifest["files"].items():
        if b.sha(module().safe_path(output, name)) != digest:
            raise ValueError("fingerprint evidence changed")
    actual = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file() and p != output / "result.json"}
    if actual != set(manifest["files"]):
        raise ValueError("fingerprint file inventory differs")
    raw_records = {}
    for i, r in enumerate(records):
        cell = next(c for c in plan[phase + "_cells"] if c["id"] == r["cell_id"])
        stdout, status = output / f"{i}.stdout.log", b.read(output / f"{i}.exit.json")
        if status["returncode"] != 0 or status["status"] != "completed":
            raise ValueError("failed fingerprint command")
        process = b.read(output / f"{i}.process.json")
        if process["argv"] != command(plan, bundle, cell["id"], phase, r["repeat"], r["historical"]):
            raise ValueError("fingerprint invocation differs")
        record = parse_record(stdout.read_text())
        verify_record(record, plan, cell, phase, r["repeat"], r["historical"], plan_sha)
        raw_records[(r["cell_id"], r["repeat"], r["historical"])] = record
    cells = []
    for cell in plan[phase + "_cells"]:
        reference = raw_records[(cell["id"], 0, False)]
        for key in expected:
            if key[0] != cell["id"]:
                continue
            other = raw_records[key]
            for field in ("raw_b64", "applied_b64"):
                if base64.b64decode(reference[field]) != base64.b64decode(other[field]):
                    raise ValueError("repeatability or historical differential mismatch")
            if not key[2] and other["streams"] != reference["streams"]:
                raise ValueError("stream identity changed across repeats")
        cells.append({"cell_id": cell["id"], "hef_sha256": cell["hef_sha256"],
                      "panel_sha256": cell["panel_sha256"], "streams": reference["streams"],
                      "raw_fingerprint": reference["raw_fingerprint"],
                      "applied_fingerprint": reference["applied_fingerprint"]})
    return {"phase": phase, "passed": True, "plan_sha256": plan_sha,
            "manifest_sha256": b.sha(output / "result.json"), "cells": cells,
            "record_count": len(records), "evaluated_inputs": len(records) * plan["panel_rows"],
            "artifact_task_outcomes_authorized": False,
            "scope": "Exact agreement on registered fixed panels and single-row runtime path only; not unmeasured-state determinism, task qualification, emulator equivalence or deployment safety."}


def command(plan, bundle, cell, phase, repeat, historical):
    remote = Path(plan["transport"]["remote_root"])
    execution = plan["execution"]
    argv = ["timeout", "--signal=TERM", f"--kill-after={execution['kill_after_seconds']}",
            str(execution["timeout_seconds"]), plan["environment"]["executable"], "-B",
            str(remote / plan["driver"]), "collect", "--plan", str(remote / "plan.json"),
            "--plan-sha256", b.sha(bundle / "plan.json"), "--phase", phase, "--cell", cell,
            "--repeat", str(repeat)]
    if historical:
        argv.append("--historical")
    if phase == "cohort":
        argv += ["--receipt", str(remote / plan["cohort_receipt_name"])]
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", plan["transport"]["host"],
            "cd " + shlex.quote(str(remote)) + " && " + shlex.join(argv)]


def run(bundle, output, phase):
    plan = validate_bundle(bundle)
    plan_sha = b.sha(bundle / "plan.json")
    if phase == "cohort":
        permission = b.read(bundle / plan["cohort_receipt_name"])
        smoke = BASE / permission["smoke_directory"]
        audited = verify(bundle, smoke, "smoke")
        if (permission["smoke_manifest_sha256"] != audited["manifest_sha256"]
                or permission["plan_sha256"] != plan_sha or not permission["cohort_fingerprint_authorized"]
                or permission["artifact_task_outcomes_authorized"]):
            raise ValueError("cohort smoke authorization differs")
    output.mkdir(parents=True, exist_ok=False)
    b.write_new(output / "execution.json", {"started_utc": datetime.now(UTC).isoformat(),
                "plan_sha256": plan_sha, "phase": phase, "supervisor_sha256": b.sha(__file__)})
    records = []
    try:
        for cell in plan[phase + "_cells"]:
            indices = [(r, False) for r in range(plan["repeats"])]
            if phase == "smoke":
                indices += [(0, True)]
            cell_records = []
            for repeat, historical in indices:
                i = len(records)
                argv = command(plan, bundle, cell["id"], phase, repeat, historical)
                # Existing bounded process-group supervisor preserves real PID/exit records.
                run_logged(argv, output, str(i), plan["execution"]["timeout_seconds"] + plan["execution"]["local_timeout_grace_seconds"])
                record = parse_record((output / f"{i}.stdout.log").read_text())
                verify_record(record, plan, cell, phase, repeat, historical, plan_sha)
                if cell_records and any(base64.b64decode(record[k]) != base64.b64decode(cell_records[0][k])
                                        for k in ("raw_b64", "applied_b64")):
                    raise ValueError("repeatability or historical differential mismatch")
                cell_records.append(record)
                records.append({"cell_id": cell["id"], "repeat": repeat, "historical": historical})
            print(json.dumps({"completed_cells": len(records) // len(indices), "phase": phase, "cell": cell["id"]}), flush=True)
    except BaseException as exc:
        b.write_new(output / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                    "completed_records": records, "complete": False, "plan_sha256": plan_sha})
        raise
    b.write_new(output / "result.json", {"phase": phase, "plan_sha256": plan_sha,
                "complete": True, "records": records, "task_outcomes_accessed": False,
                "finished_utc": datetime.now(UTC).isoformat(),
                "files": {str(p.relative_to(output)): b.sha(p) for p in sorted(output.rglob("*")) if p.is_file()}})
    print({k: v for k, v in verify(bundle, output, phase).items() if k != "cells"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "prepare", "run", "verify", "authorize"))
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--phase", choices=("smoke", "cohort"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve()
    if args.data is not None:
        args.data = args.data.resolve()
    if args.out is not None:
        args.out = args.out.resolve()
    def terminate(signum, frame):
        raise InterruptedError("fingerprint supervisor terminated")
    signal.signal(signal.SIGTERM, terminate)
    if args.mode == "inventory":
        inventory()
    elif args.mode == "prepare":
        prepare()
    elif args.mode == "run":
        run(args.bundle, args.data, args.phase)
    else:
        report = verify(args.bundle, args.data, args.phase)
        if args.mode == "authorize":
            if args.phase != "smoke":
                raise ValueError("only verified smoke can authorize cohort fingerprints")
            plan = validate_bundle(args.bundle)
            b.write_new(args.bundle / plan["cohort_receipt_name"], {
                "created_utc": datetime.now(UTC).isoformat(), "plan_sha256": report["plan_sha256"],
                "driver_sha256": plan["driver_sha256"], "smoke_manifest_sha256": report["manifest_sha256"],
                "smoke_directory": str(args.data.relative_to(BASE)),
                "cohort_fingerprint_authorized": True, "artifact_task_outcomes_authorized": False,
                "authorization_basis": "User instructed Stage C fingerprint work after full-cohort compile verification; smoke is a mandatory separate gate, not task outcome authorization."})
        else:
            report.update(created_utc=datetime.now(UTC).isoformat(), verifier_sha256=b.sha(__file__))
            b.write_new(args.out, report)
            print({k: v for k, v in report.items() if k != "cells"})


if __name__ == "__main__":
    main()
