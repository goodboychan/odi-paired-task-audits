#!/usr/bin/env python3
"""Bounded JSON-stream adapter around the already fingerprinted single-row path."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import signal
import sys

import numpy as np

MARKER = "FRESH_TASK_RPC:"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(record):
    print(MARKER + json.dumps(record, allow_nan=False, sort_keys=True), flush=True)


def validate(root, digest, phase, cell_id):
    path = root / "server_plan.json"
    if sha(path) != digest:
        raise ValueError("server plan mismatch")
    p = json.loads(path.read_text())
    if sha(__file__) != p["server_sha256"] or Path(__file__).resolve() != root / p["server"]:
        raise ValueError("server path/hash mismatch")
    permitted = set(p["files"]) | {path.name}
    permission_name = p["permission_names"].get(phase)
    # Other stage receipts are inert; only the specifically requested phase is checked below.
    permitted |= {name for name in p["permission_names"].values() if (root / name).is_file()}
    actual = {str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()
              and not re.fullmatch(p["runtime_log_pattern"], str(f.relative_to(root)))}
    if actual != permitted:
        raise ValueError("unexpected/missing task input file")
    for name, expected in p["files"].items():
        f = root / name
        if not f.resolve().is_relative_to(root) or sha(f) != expected:
            raise ValueError("task input changed")
    cells = p["smoke_cells"] if phase == "smoke" else p["cohort_cells"]
    matches = [c for c in cells if c["id"] == cell_id]
    if len(matches) != 1:
        raise ValueError("unregistered task cell")
    if permission_name is not None:
        permission = json.loads((root / permission_name).read_text())
        if (permission["server_plan_sha256"] != digest or permission["phase"] != phase
                or permission["authorized"] is not True):
            raise ValueError("task phase not authorized")
    elif phase != "smoke":
        raise ValueError("task phase not registered")
    spec = importlib.util.spec_from_file_location("fingerprinted_device_path", root / p["helper"])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    if helper.environment() != p["environment"]:
        raise ValueError("target runtime environment changed")
    return p, matches[0], helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--phase", choices=("smoke", "audit", "holdout"), required=True)
    parser.add_argument("--cell", required=True)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise InterruptedError("task server terminated")
    signal.signal(signal.SIGTERM, terminate)
    root = Path(__file__).resolve().parent
    plan, cell, helper = validate(root, args.plan_sha256, args.phase, args.cell)
    device = helper.SingleRowDevice(root / cell["hef"], cell["io"])
    closed = False
    try:
        emit({"kind": "ready", "cell_id": cell["id"], "hef_sha256": cell["hef_sha256"],
              "server_plan_sha256": args.plan_sha256, "streams": device.streams})
        for line in sys.stdin:
            request = json.loads(line)
            if request["seq"] != device.calls:
                raise ValueError("RPC sequence changed")
            if request["kind"] == "close":
                if device.calls != plan["call_counts"][args.phase]:
                    raise ValueError("incomplete task/probe input count")
                closed = True
                break
            if request["kind"] != "predict" or device.calls >= plan["call_counts"][args.phase]:
                raise ValueError("unregistered request or input budget exceeded")
            observation = np.asarray(request["observation"], dtype=np.float32)
            raw = device.predict(observation)
            emit({"kind": "action", "seq": request["seq"], "raw": raw.tolist(),
                  "observation_sha256": hashlib.sha256(observation.astype("<f4").tobytes()).hexdigest()})
        if not closed:
            raise ValueError("EOF before complete close; no successful session")
    finally:
        device.close()
    emit({"kind": "closed", "calls": device.calls, "configures": device.configures,
          "activations": device.activations})


if __name__ == "__main__":
    main()
