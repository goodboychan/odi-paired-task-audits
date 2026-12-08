#!/usr/bin/env python3
"""Frozen single-row target-runtime path. Outputs only to collector stdout."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys

import numpy as np

SENTINEL = "FRESH_POLICY_DEVICE_RECORD:"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def environment():
    import hailo_platform
    directory = Path(hailo_platform.__file__).parent
    identify = subprocess.run(["hailortcli", "fw-control", "identify"], capture_output=True,
                              text=True, check=True, timeout=20).stdout
    return {"hostname": platform.node(), "platform": platform.platform(), "python": sys.version,
            "executable": sys.executable, "python_sha256": sha(Path(sys.executable).resolve()),
            "packages": sorted([d.metadata["Name"], d.version] for d in importlib.metadata.distributions()),
            "runtime_files": {str(p): sha(p) for p in sorted(directory.rglob("*"))
                              if p.is_file() and p.suffix in (".py", ".so")},
            "device_identify": identify}


def safe_path(root, name):
    p = root / name
    if Path(name).is_absolute() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError("input path escapes bundle")
    return p


def validate(plan_path, digest, phase, cell_id, repeat, historical, receipt=None):
    root = plan_path.resolve().parent
    if sha(plan_path) != digest:
        raise ValueError("plan hash mismatch")
    plan = read(plan_path)
    if sha(__file__) != plan["driver_sha256"] or Path(__file__).resolve() != root / plan["driver"]:
        raise ValueError("not the pinned driver path/hash")
    if plan["artifact_task_outcomes_authorized"]:
        raise ValueError("fingerprint collector cannot authorize task outcomes")
    permitted = set(plan["files"]) | {plan_path.name}
    if receipt is not None:
        if receipt.resolve() != root / plan["cohort_receipt_name"]:
            raise ValueError("wrong receipt path")
        permitted.add(receipt.name)
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
              and not re.fullmatch(plan["runtime_log_pattern"], str(p.relative_to(root)))}
    if actual != permitted:
        raise ValueError("input-only bundle contains unexpected or missing files")
    for name, expected in plan["files"].items():
        if sha(safe_path(root, name)) != expected:
            raise ValueError(f"input changed: {name}")
    if phase == "cohort":
        if receipt is None:
            raise ValueError("cohort requires a separate smoke authorization")
        permission = read(receipt)
        if (permission["plan_sha256"] != digest or not permission["cohort_fingerprint_authorized"]
                or permission["artifact_task_outcomes_authorized"]
                or permission["driver_sha256"] != plan["driver_sha256"]):
            raise ValueError("invalid cohort permission")
    cells = {c["id"]: c for c in plan[phase + "_cells"]}
    if cell_id not in cells or repeat not in range(plan["repeats"]):
        raise ValueError("unregistered cell or repeat")
    if historical and (phase != "smoke" or repeat != 0):
        raise ValueError("historical differential arm is smoke-only")
    if environment() != plan["environment"]:
        raise ValueError("target environment changed")
    return plan, cells[cell_id], root


class SingleRowDevice:
    """One HEF/configure/activation per session; reuse this path in later task code."""
    def __init__(self, hef_path, io):
        import hailo_platform as h
        self.stack = ExitStack()
        self.calls = 0
        self.configures = 0
        self.activations = 0
        self.io = io
        try:
            hef = h.HEF(str(hef_path))
            ins, outs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
            if len(ins) != 1 or len(outs) != 1:
                raise ValueError("ambiguous HEF streams")
            if list(ins[0].shape) != io["input_shape"] or list(outs[0].shape) != io["output_shape"]:
                raise ValueError("HEF stream shape differs from IO contract")
            self.streams = {"input_name": ins[0].name, "output_name": outs[0].name,
                            "input_shape": list(ins[0].shape), "output_shape": list(outs[0].shape)}
            device = self.stack.enter_context(h.VDevice())
            groups = device.configure(hef, h.ConfigureParams.create_from_hef(hef, interface=h.HailoStreamInterface.PCIe))
            self.configures += 1
            if len(groups) != 1:
                raise ValueError("ambiguous network group")
            group = groups[0]
            ip = h.InputVStreamParams.make(group, format_type=h.FormatType.FLOAT32)
            op = h.OutputVStreamParams.make(group, format_type=h.FormatType.FLOAT32)
            self.stack.enter_context(group.activate(group.create_params()))
            self.activations += 1
            self.pipeline = self.stack.enter_context(h.InferVStreams(group, ip, op))
        except BaseException:
            self.stack.close()
            raise

    def predict(self, observation):
        x = np.asarray(observation)
        if x.dtype != np.float32 or x.shape != (self.io["obs_dim"],) or not np.isfinite(x).all():
            raise ValueError("invalid single-row observation")
        result = self.pipeline.infer({self.streams["input_name"]: x.reshape(1, *self.io["input_shape"])})
        if set(result) != {self.streams["output_name"]}:
            raise ValueError("unexpected output stream")
        raw = np.asarray(result[self.streams["output_name"]], dtype=np.float32).reshape(-1)
        if raw.shape != (self.io["action_dim"],) or not np.isfinite(raw).all():
            raise ValueError("invalid raw action")
        self.calls += 1
        return raw

    def close(self):
        self.stack.close()


def collect(plan, cell, root, phase, repeat, historical, plan_sha):
    panel = np.load(root / cell["panel"], allow_pickle=False)
    io = cell["io"]
    if panel.shape != (plan["panel_rows"], io["obs_dim"]) or panel.dtype != np.float32 or not np.isfinite(panel).all():
        raise ValueError("invalid full panel")
    if historical:
        path = root / plan["historical_helper"]
        spec = importlib.util.spec_from_file_location("frozen_gate0_helper", path)
        helper = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = helper
        spec.loader.exec_module(helper)
        raw = helper._run_hailo_hef_with_hailort(panel.reshape(len(panel), *io["input_shape"]),
                                               root / cell["hef"], None, None, 1, "pcie")
        streams = None
        calls = len(panel)
        configures, activations = 1, 1  # Structural counts from the pinned historical helper.
    else:
        device = SingleRowDevice(root / cell["hef"], io)
        try:
            raw = np.stack([device.predict(row) for row in panel])
            streams, calls = device.streams, device.calls
            configures, activations = device.configures, device.activations
        finally:
            device.close()
    raw = np.ascontiguousarray(raw, dtype="<f4")
    if raw.shape != (len(panel), io["action_dim"]) or not np.isfinite(raw).all():
        raise ValueError("invalid full action field")
    bounds = np.asarray(io["action_scale"]["bounds"], dtype=np.float32)
    applied = np.ascontiguousarray(np.clip(raw, bounds[:, 0], bounds[:, 1]), dtype="<f4")
    contract = {"cell_id": cell["id"], "hef_sha256": cell["hef_sha256"],
                "panel_sha256": cell["panel_sha256"], "io": io,
                "order": "stored_panel_row_order", "shape": list(raw.shape), "dtype": raw.dtype.str}
    return {"phase": phase, "repeat": repeat, "historical": historical, "contract": contract,
            "plan_sha256": plan_sha, "driver_sha256": plan["driver_sha256"], "streams": streams,
            "calls": calls, "configures": configures, "activations": activations,
            "raw_b64": base64.b64encode(raw.tobytes()).decode(),
            "applied_b64": base64.b64encode(applied.tobytes()).decode(),
            "raw_fingerprint": hashlib.sha256(canonical(contract) + raw.tobytes()).hexdigest(),
            "applied_fingerprint": hashlib.sha256(canonical(contract) + applied.tobytes()).hexdigest(),
            "task_outcomes_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "collect"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--phase", choices=("smoke", "cohort"))
    parser.add_argument("--cell")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise InterruptedError("fingerprint worker terminated")
    signal.signal(signal.SIGTERM, terminate)
    if args.mode == "inventory":
        result = environment()
    else:
        plan, cell, root = validate(args.plan, args.plan_sha256, args.phase, args.cell,
                                    args.repeat, args.historical, args.receipt)
        result = collect(plan, cell, root, args.phase, args.repeat, args.historical, args.plan_sha256)
    print(SENTINEL + json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
