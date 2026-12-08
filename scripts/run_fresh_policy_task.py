#!/usr/bin/env python3
"""Staged fresh-policy task collector; smoke, audit and holdout never auto-chain."""
from __future__ import annotations

import argparse
import base64
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import analyze_fresh_policy_task as analysis
import run_fresh_policy_fingerprint as f
from remote.udoo_bolt.fresh_policy_compile_v2 import run_logged

b, BASE, DOCS = f.b, f.BASE, f.DOCS
PLAN = DOCS / "stage_d_task_execution_v1.json"
BUNDLE = BASE / "task_bundle_v1"
SERVER = b.ROOT / "scripts/remote/raspberrypi_hailo/fresh_policy_task_server_v1.py"
ANALYZER = b.ROOT / "scripts/analyze_fresh_policy_task.py"


def server_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("task_server_protocol", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    b.stage_a.set_execution_environment()
    protocol = b.stage_a.protocol()
    numeric = analysis.numeric_contract(protocol)
    fingerprint_bundle = BASE / "fingerprint_bundle_v2"
    fp = f.validate_bundle(fingerprint_bundle)
    for phase in ("smoke", "cohort"):
        f.verify(fingerprint_bundle, BASE / f"fingerprint_{phase}_v2", phase)
    stage_b = b.read(b.DEFAULT_PLAN)
    cohort = b.cohort(b.ROOT / stage_b["campaign"])
    BUNDLE.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in [fp["driver"], *[n for n in fp["files"] if n.startswith(("hefs/", "panels/"))]]:
        target = BUNDLE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fingerprint_bundle / name, target)
        files[name] = b.sha(target)
    shutil.copy2(SERVER, BUNDLE / SERVER.name)
    files[SERVER.name] = b.sha(SERVER)
    smoke_seeds = [987658000, 987658001]
    counts = {"smoke": len(smoke_seeds), **{role: protocol["seed_blocks"][role]["count"] for role in ("audit", "holdout")}}
    remote = {"server": SERVER.name, "server_sha256": b.sha(SERVER), "helper": fp["driver"],
              "files": files, "environment": fp["environment"], "runtime_log_pattern": fp["runtime_log_pattern"],
              "smoke_cells": fp["smoke_cells"], "cohort_cells": fp["cohort_cells"],
              "permission_names": {"audit": "audit_permission.json", "holdout": "holdout_permission.json"},
              "call_counts": {role: protocol["task"]["episode_cap"] * n + fp["repeats"] * fp["panel_rows"] for role, n in counts.items()}}
    b.write_new(BUNDLE / "server_plan.json", remote)
    smoke = {"id": "disposable", "index": None, "checkpoint": stage_b["smoke_checkpoint"],
             "checkpoint_sha256": b.sha(b.ROOT / stage_b["smoke_checkpoint"]), "cells": fp["smoke_cells"]}
    policies = [{"id": f"seed{p['seed']}", "index": p["index"], "checkpoint": p["checkpoint"],
                 "checkpoint_sha256": p["checkpoint_sha256"],
                 "cells": [c for c in fp["cohort_cells"] if c["group"] == f"seed{p['seed']}"]} for p in cohort]
    historical = b.ROOT / "scripts/run_iclr27_e23_outcome.py"
    match = re.search(r'dense_reward_distance_residual.*> ([0-9.e-]+)', historical.read_text())
    if match is None:
        raise ValueError("historical numerical reward identity gate missing")
    sources = {**b.sources(), str(Path(__file__).relative_to(b.ROOT)): b.sha(__file__),
               str(SERVER.relative_to(b.ROOT)): b.sha(SERVER), str(ANALYZER.relative_to(b.ROOT)): b.sha(ANALYZER),
               str(f.DRIVER.relative_to(b.ROOT)): b.sha(f.DRIVER),
               str(Path(f.__file__).relative_to(b.ROOT)): b.sha(f.__file__),
               str(historical.relative_to(b.ROOT)): b.sha(historical)}
    for path in (b.stage_a.PROTOCOL, DOCS / "stage_c_fingerprint_audit_v2.json", fingerprint_bundle / "plan.json",
                 BASE / "fingerprint_cohort_v2/result.json", BASE / "fingerprint_smoke_v2/result.json",
                 BUNDLE / "server_plan.json", b.ROOT / "scripts/remote/udoo_bolt/fresh_policy_compile_v2.py"):
        sources[str(path.relative_to(b.ROOT))] = b.sha(path)
    plan = {"stage": "D_task_execution_pre_outcome", "created_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": b.sha(b.stage_a.PROTOCOL), "source_files": sources,
            "environment": json.loads(json.dumps(b.stage_a.environment())), "numeric_analysis": numeric,
            "bundle": str(BUNDLE.relative_to(b.ROOT)), "server_plan_sha256": b.sha(BUNDLE / "server_plan.json"),
            "transport": {"host": fp["transport"]["host"],
                          "remote_root": str(Path(fp["transport"]["remote_root"]).with_name("stage_d_task_v1"))},
            "fingerprint_bundle": str(fingerprint_bundle.relative_to(b.ROOT)),
            "smoke": smoke, "policies": policies, "smoke_seeds": smoke_seeds,
            "reward_identity_tolerance": float(match[1]), "fp32_panel_tolerance": b.read(BASE / "compile_bundle_v2/plan.json")["io_contract"]["native_max_abs_tolerance"],
            "timeouts": {"rpc_seconds": 30, "kill_after_seconds": 5, "local_grace_seconds": 30,
                         "worker_seconds": {"smoke": 600, "audit": 1800, "holdout": 7200}},
            "timeout_basis": "Administrative ceilings, not runtime forecasts. Remote timeout survives lost local SSH; no immediate remote cleanup claim.",
            "automatic_retries": 0, "audit_authorized": False, "holdout_authorized": False,
            "permission_paths": {role: str((DOCS / f"stage_d_{role}_permission_v1.json").relative_to(b.ROOT)) for role in ("audit", "holdout")},
            "differential": "Before/after every task arm, replay the full fidelity panel through the same persistent RPC session and compare raw bytes to the recorded target field; FP32 uses the frozen source panel. Smoke also recomputes FP32 returns with the historical capability collector on identical disposable seeds.",
            "analysis_supplement": {"matched_count_tie": "If an exact-threshold mean lies outside the allocated defer set, approve it only in the matched-count allocation diagnostic. Mean-cutoff and margin rules still defer equality.",
                                    "secondary_return_change": "Shared episode resampling, L3-minus-L0 paired return; Bonferroni alpha divided by the registered number of calibration rules, separately within each policy/block."},
            "registered_predictions": [
                {"id": "T1", "prediction": "Same-driver disposable task path passes IO, full-horizon and dense-reward identity checks.", "falsified_if": "Any invalid observation/action, short episode, reward-distance residual or FP32 differential mismatch."},
                {"id": "T2", "prediction": "Streaming and long-session pre/post fields reproduce registered target fingerprints exactly.", "falsified_if": "Any raw-byte difference, partial panel, failed RPC or wrong action count; no averaging or cell exclusion."},
                {"id": "T3", "prediction": "Audit/holdout gates enforce complete fixed support and sealed decisions.", "falsified_if": "Missing/duplicate/reordered episodes or artifacts accepted, or holdout opens without a complete recomputed audit-decision seal."}],
            "prohibitions": ["No automatic transition from smoke to audit, or audit to holdout.", "No historical seeds, new training, replacement policies, outcome-based filtering, automatic retry or mutable lock.",
                             "Do not stop at task success; retain all registered horizon steps.", "No holdout outcomes before full audit decisions and hashes are sealed.",
                             "Task returns and reference action arrays remain local; the device consumes observations and emits raw actions only."],
            "my_honest_expectation": "Fixed-panel repeats passed, but persistent RPC and longer task sessions are new conditions. Failure is possible before utility can be measured. Uncertainty-based decisions may not outperform fixed margins.",
            "isolation": "Application-level phase gates, immutable receipts and separate invocations; not OS account isolation. A malicious same-account caller is not prevented from writing different code.",
            "failure": "Stop, preserve partial trace/RPC/exit records, no retry and no partial-cohort success interpretation."}
    b.write_new(PLAN, plan)
    print({"plan_sha256": b.sha(PLAN), "audit_authorized": False, "holdout_authorized": False})


def verify_plan(path=PLAN, environment=False):
    plan = b.read(path)
    protocol = b.stage_a.protocol()
    for name, digest in plan["source_files"].items():
        if b.sha(b.ROOT / name) != digest:
            raise ValueError(f"task source changed: {name}")
    if plan["protocol_sha256"] != b.sha(b.stage_a.PROTOCOL) or plan["numeric_analysis"] != analysis.numeric_contract(protocol):
        raise ValueError("task protocol/statistical contract changed")
    for p in [plan["smoke"], *plan["policies"]]:
        if b.sha(b.ROOT / p["checkpoint"]) != p["checkpoint_sha256"]:
            raise ValueError("source checkpoint changed")
    if environment and plan["environment"] != json.loads(json.dumps(b.stage_a.environment())):
        raise ValueError("local task environment changed")
    return plan, protocol


def seeds(plan, protocol, policy, phase):
    if phase == "smoke":
        return plan["smoke_seeds"]
    block = protocol["seed_blocks"][phase]
    start = block["base"] + protocol["seed_blocks"]["policy_index_stride"] * policy["index"]
    return list(range(start, start + block["count"]))


def phase_gate(plan_path, phase):
    plan, _ = verify_plan(plan_path)
    if phase == "smoke":
        return
    permission = b.read(b.ROOT / plan["permission_paths"][phase])
    if (permission["plan_sha256"] != b.sha(plan_path) or permission["phase"] != phase
            or permission["authorized"] is not True or permission["server_plan_sha256"] != plan["server_plan_sha256"]):
        raise ValueError("task phase permission differs")
    smoke_path = b.ROOT / permission["smoke_manifest"]
    if b.sha(smoke_path) != permission["smoke_manifest_sha256"]:
        raise ValueError("smoke seal changed")
    verify_phase(plan_path, smoke_path.parent, "smoke")
    if phase == "holdout":
        verify_decision_seal(plan_path, b.ROOT / permission["audit_seal"], permission["audit_seal_sha256"])


class RPC:
    def __init__(self, plan, cell, phase, directory):
        self.plan, self.cell, self.phase = plan, cell, phase
        self.calls, self.buffer = 0, b""
        remote = Path(plan["transport"]["remote_root"])
        server = b.read(b.ROOT / plan["bundle"] / "server_plan.json")
        argv = ["timeout", "--signal=TERM", f"--kill-after={plan['timeouts']['kill_after_seconds']}",
                str(plan["timeouts"]["worker_seconds"][phase]), server["environment"]["executable"], "-B",
                str(remote / server["server"]), "--plan-sha256", plan["server_plan_sha256"], "--phase", phase, "--cell", cell["id"]]
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", plan["transport"]["host"],
                   "cd " + shlex.quote(str(remote)) + " && " + shlex.join(argv)]
        self.log = (directory / "rpc.stdout.log").open("xb")
        self.err = (directory / "rpc.stderr.log").open("xb")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, start_new_session=True)
        b.write_new(directory / "rpc.process.json", {"argv": command, "pid": self.process.pid})
        self.directory = directory
        try:
            header = self.receive()
            if (header["kind"] != "ready" or header["cell_id"] != cell["id"] or header["hef_sha256"] != cell["hef_sha256"]
                    or header["server_plan_sha256"] != plan["server_plan_sha256"]):
                raise ValueError("RPC artifact identity differs")
        except BaseException:
            self.abort()
            raise

    def receive(self):
        marker = server_module().MARKER.encode()
        deadline = time.monotonic() + self.plan["timeouts"]["rpc_seconds"]
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while True:
                if b"\n" in self.buffer:
                    line, self.buffer = self.buffer.split(b"\n", 1)
                    if line.startswith(marker):
                        return json.loads(line[len(marker):])
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("task RPC response timeout")
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("task RPC EOF before response")
                self.log.write(chunk)
                self.log.flush()
                self.buffer += chunk

    def request(self, message):
        self.process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
        self.process.stdin.flush()
        return self.receive()

    def predict(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        record = self.request({"kind": "predict", "seq": self.calls, "observation": observation.tolist()})
        if (record["kind"] != "action" or record["seq"] != self.calls
                or record["observation_sha256"] != hashlib.sha256(observation.astype("<f4").tobytes()).hexdigest()):
            raise ValueError("RPC input/order binding differs")
        raw = np.asarray(record["raw"], dtype=np.float32)
        if raw.shape != (self.cell["io"]["action_dim"],) or not np.isfinite(raw).all():
            raise ValueError("RPC invalid raw action")
        self.calls += 1
        return raw

    def close(self):
        record = self.request({"kind": "close", "seq": self.calls})
        if record != {"kind": "closed", "calls": self.calls, "configures": 1, "activations": 1}:
            raise ValueError("RPC close count differs")
        self.process.stdin.close()
        code = self.process.wait(timeout=self.plan["timeouts"]["local_grace_seconds"])
        b.write_new(self.directory / "rpc.exit.json", {"returncode": code, "calls": self.calls})
        self.log.close()
        self.err.close()
        if code != 0:
            raise ValueError("RPC failed on close")

    def abort(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=self.plan["timeouts"]["kill_after_seconds"])
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.log.close()
        self.err.close()


def panel_reference(plan, policy, cell):
    phase = "smoke" if policy["index"] is None else "cohort"
    source_cell = policy["cells"][0] if cell is None else cell
    with np.load(b.ROOT / source_cell["source_panel"], allow_pickle=False) as raw:
        observations, fp32 = raw["observation"], raw["action"]
    if cell is None:
        return observations, fp32
    output = BASE / f"fingerprint_{phase}_v2"
    records = b.read(output / "result.json")["records"]
    i = next(i for i, r in enumerate(records) if r["cell_id"] == cell["id"] and r["repeat"] == 0 and not r["historical"])
    record = f.parse_record((output / f"{i}.stdout.log").read_text())
    expected = np.frombuffer(base64.b64decode(record["raw_b64"]), dtype="<f4").reshape(record["contract"]["shape"])
    return observations, expected


def verify_probe(values, expected, tolerance):
    if values.shape != expected.shape or not np.isfinite(values).all():
        raise ValueError("invalid task-session fidelity probe")
    if tolerance is None:
        if values.astype("<f4").tobytes() != expected.astype("<f4").tobytes():
            raise ValueError("task-session target fingerprint changed")
    elif np.max(np.abs(values - expected)) > tolerance:
        raise ValueError("task-session FP32 fidelity changed")


def summarize_trace(path, expected_seeds, horizon, io, tolerance, success_distance):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [(seed, t) for seed in expected_seeds for t in range(horizon)]
    if [(r["episode_seed"], r["step"]) for r in records] != expected:
        raise ValueError("incomplete, duplicate or reordered task trace")
    bounds = np.asarray(io["action_scale"]["bounds"], dtype=np.float32)
    rows = []
    for offset, seed in enumerate(expected_seeds):
        block = records[offset * horizon:(offset + 1) * horizon]
        total, distance_sum = 0.0, 0.0
        ever = block[0]["initial_distance"] <= success_distance
        for step, r in enumerate(block):
            raw, applied, obs = [np.asarray(r[k], dtype=np.float32) for k in ("raw_action", "action", "observation")]
            if (raw.shape != (io["action_dim"],) or obs.shape != (io["obs_dim"],)
                    or not all(np.isfinite(v).all() for v in (raw, applied, obs))
                    or not np.array_equal(applied, np.clip(raw, bounds[:, 0], bounds[:, 1]))):
                raise ValueError("task trace IO/clipping mismatch")
            distance = float(np.linalg.norm(np.asarray(r["achieved_goal"]) - r["desired_goal"]))
            if (not np.isfinite(distance) or not np.isfinite(r["reward"])
                    or abs(r["distance"] - distance) > tolerance or abs(r["reward"] + distance) > tolerance):
                raise ValueError("task dense reward identity differs")
            if (r["terminated"] or r["truncated"]) and step + 1 != horizon:
                raise ValueError("task episode terminated early")
            total += r["reward"]
            distance_sum += distance
            ever |= distance <= success_distance
        if abs(total + distance_sum) > tolerance:
            raise ValueError("task return-distance identity differs")
        rows.append({"episode_seed": seed, "return": total, "length": horizon,
                     "terminal_success": distance <= success_distance, "ever_success": bool(ever),
                     "initial_state": block[0]["initial_state"], "dense_reward_residual": total + distance_sum})
    return rows


def worker(plan_path, phase, policy_index, arm, output):
    b.stage_a.set_execution_environment()
    plan, protocol = verify_plan(plan_path, environment=True)
    phase_gate(plan_path, phase)
    policy = plan["smoke"] if phase == "smoke" else plan["policies"][policy_index]
    cell = None if arm == "fp32" else next(c for c in policy["cells"] if c["id"] == arm)
    io = policy["cells"][0]["io"] if cell is None else cell["io"]
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from stable_baselines3 import SAC
    from aep.robotics import make_fetch_goal_env, fetch_goal_distance
    from aep.robotics.fetchpush import flatten_fetch_observation, snapshot_fetch_state
    torch.set_num_threads(plan["environment"]["torch_threads"])
    rpc, env = None, None
    try:
        if cell is None:
            model = SAC.load(b.ROOT / policy["checkpoint"], device="cpu")
            predict = lambda obs: np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32)
        else:
            rpc = RPC(plan, cell, phase, output)
            predict = rpc.predict
        observations, reference = panel_reference(plan, policy, cell)
        def probe(name):
            values = np.stack([predict(obs) for obs in observations])
            with (output / f"{name}.npy").open("xb") as handle:
                np.save(handle, values, allow_pickle=False)
            verify_probe(values, reference, plan["fp32_panel_tolerance"] if cell is None else None)
        probe("before")
        env = make_fetch_goal_env(protocol["training"]["environment"])
        bounds = np.asarray(io["action_scale"]["bounds"], dtype=np.float32)
        if not np.array_equal(bounds[:, 0], env.action_space.low) or not np.array_equal(bounds[:, 1], env.action_space.high):
            raise ValueError("environment action bounds changed")
        episode_seeds = seeds(plan, protocol, policy, phase)
        with (output / "trace.jsonl").open("x") as trace:
            for seed in episode_seeds:
                obs, _ = env.reset(seed=seed)
                initial = {k: v.tolist() for k, v in snapshot_fetch_state(env).items()}
                initial_distance = fetch_goal_distance(env.unwrapped._get_obs())
                for step in range(protocol["task"]["episode_cap"]):
                    if not np.array_equal(obs, flatten_fetch_observation(env.unwrapped._get_obs())):
                        raise ValueError("live observation ordering differs")
                    raw = predict(obs)
                    action = np.clip(raw, bounds[:, 0], bounds[:, 1])
                    before = obs.copy()
                    obs, reward, terminated, truncated, _ = env.step(action)
                    current = env.unwrapped._get_obs()
                    distance = fetch_goal_distance(current)
                    row = {"episode_seed": seed, "step": step, "observation": before.tolist(),
                           "raw_action": raw.tolist(), "action": action.tolist(), "reward": float(reward),
                           "distance": distance, "achieved_goal": current["achieved_goal"].tolist(),
                           "desired_goal": current["desired_goal"].tolist(), "terminated": bool(terminated),
                           "truncated": bool(truncated), "initial_state": initial if step == 0 else None,
                           "initial_distance": initial_distance}
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                    trace.flush()
                    if (terminated or truncated) and step + 1 != protocol["task"]["episode_cap"]:
                        raise ValueError("short task episode; no replacement")
        probe("after")
        if rpc is not None:
            rpc.close()
        rows = summarize_trace(output / "trace.jsonl", episode_seeds, protocol["task"]["episode_cap"],
                               io, plan["reward_identity_tolerance"], protocol["capability"]["success_distance_m"])
        differential = None
        if phase == "smoke" and cell is None:
            historical = b.stage_a.capability(protocol, model, episode_seeds)
            b.write_new(output / "historical_capability.json", historical)
            differential = max(abs(a["return"] - h["return"]) for a, h in zip(rows, historical["rows"], strict=True))
            if differential > plan["reward_identity_tolerance"]:
                raise ValueError("historical FP32 return differential failed")
        b.write_new(output / "result.json", {"phase": phase, "policy": policy["id"], "arm": arm,
                    "plan_sha256": b.sha(plan_path), "rows": rows, "complete": True,
                    "historical_fp32_max_abs_return_difference": differential,
                    "files": {str(p.relative_to(output)): b.sha(p) for p in output.iterdir() if p.is_file()}})
    except BaseException as exc:
        b.write_new(output / "failure.json", {"type": type(exc).__name__, "message": str(exc), "complete": False})
        raise
    finally:
        if rpc is not None:
            rpc.abort()
        if env is not None:
            env.close()


def verify_phase(plan_path, output, phase):
    plan, protocol = verify_plan(plan_path)
    manifest = b.read(output / "result.json")
    policies = [plan["smoke"]] if phase == "smoke" else plan["policies"]
    expected = [(p["id"], arm) for p in policies for arm in ["fp32", *[c["id"] for c in p["cells"]]]]
    if (manifest["phase"] != phase or manifest["plan_sha256"] != b.sha(plan_path)
            or manifest["keys"] != [list(k) for k in expected] or not manifest["complete"]):
        raise ValueError("incomplete task phase grid")
    if set(manifest["results"]) != {str(Path(pid, arm, "result.json")) for pid, arm in expected}:
        raise ValueError("task result manifest support differs")
    results = {}
    for i, (pid, arm) in enumerate(expected):
        directory = output / pid / arm
        r = b.read(directory / "result.json")
        if (b.sha(directory / "result.json") != manifest["results"][str(Path(pid, arm, "result.json"))]
                or r["phase"] != phase or r["policy"] != pid or r["arm"] != arm or not r["complete"]
                or r["plan_sha256"] != b.sha(plan_path)):
            raise ValueError("task arm binding differs")
        for name, digest in r["files"].items():
            if b.sha(directory / name) != digest:
                raise ValueError("task raw evidence changed")
        if {p.name for p in directory.iterdir() if p.is_file() and p.name != "result.json"} != set(r["files"]):
            raise ValueError("task arm file inventory differs")
        status = b.read(output / f"{i}.exit.json")
        if status["status"] != "completed" or status["returncode"] != 0:
            raise ValueError("task worker failed")
        policy = next(p for p in policies if p["id"] == pid)
        cell = None if arm == "fp32" else next(c for c in policy["cells"] if c["id"] == arm)
        io = policy["cells"][0]["io"] if cell is None else cell["io"]
        rows = summarize_trace(directory / "trace.jsonl", seeds(plan, protocol, policy, phase), protocol["task"]["episode_cap"],
                               io, plan["reward_identity_tolerance"], protocol["capability"]["success_distance_m"])
        if rows != r["rows"]:
            raise ValueError("task summary differs from raw trace")
        observations, reference = panel_reference(plan, policy, cell)
        for name in ("before", "after"):
            verify_probe(np.load(directory / f"{name}.npy", allow_pickle=False), reference,
                         plan["fp32_panel_tolerance"] if cell is None else None)
        if cell is not None:
            exit_record = b.read(directory / "rpc.exit.json")
            count = b.read(b.ROOT / plan["bundle"] / "server_plan.json")["call_counts"][phase]
            if exit_record != {"returncode": 0, "calls": count}:
                raise ValueError("RPC completion differs")
            marker = server_module().MARKER
            messages = [json.loads(line[len(marker):]) for line in (directory / "rpc.stdout.log").read_text().splitlines() if line.startswith(marker)]
            if (len(messages) != count + 2 or messages[0]["kind"] != "ready"
                    or messages[0]["hef_sha256"] != cell["hef_sha256"]
                    or messages[0]["server_plan_sha256"] != plan["server_plan_sha256"]
                    or messages[-1] != {"kind": "closed", "calls": count, "configures": 1, "activations": 1}):
                raise ValueError("RPC transcript incomplete or wrong session")
            trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
            obs = np.concatenate([observations, np.asarray([r["observation"] for r in trace], dtype=np.float32), observations])
            raw = np.concatenate([np.load(directory / "before.npy", allow_pickle=False),
                                  np.asarray([r["raw_action"] for r in trace], dtype=np.float32),
                                  np.load(directory / "after.npy", allow_pickle=False)])
            for j, message in enumerate(messages[1:-1]):
                if (message["kind"] != "action" or message["seq"] != j
                        or message["observation_sha256"] != hashlib.sha256(obs[j].astype("<f4").tobytes()).hexdigest()
                        or np.asarray(message["raw"], dtype="<f4").tobytes() != raw[j].astype("<f4").tobytes()):
                    raise ValueError("task trace/probe differs from raw RPC transcript")
        elif phase == "smoke":
            historical = b.read(directory / "historical_capability.json")["rows"]
            if [r["episode_seed"] for r in historical] != [r["episode_seed"] for r in rows]:
                raise ValueError("historical smoke episode pairing differs")
            error = max(abs(a["return"] - h["return"]) for a, h in zip(rows, historical, strict=True))
            if error > plan["reward_identity_tolerance"] or error != r["historical_fp32_max_abs_return_difference"]:
                raise ValueError("historical FP32 return differential differs")
        if arm != "fp32" and [r["initial_state"] for r in rows] != [r["initial_state"] for r in results[(pid, "fp32")]]:
            raise ValueError("paired initial simulator states differ")
        results[(pid, arm)] = rows
    return results


def phase_decisions(plan_path, output, phase):
    plan, protocol = verify_plan(plan_path)
    records = verify_phase(plan_path, output, phase)
    results = []
    for policy in plan["policies"]:
        reference = np.array([r["return"] for r in records[(policy["id"], "fp32")]])
        matrix = np.stack([reference - [r["return"] for r in records[(policy["id"], c["id"])]] for c in policy["cells"]], axis=1)
        decision = analysis.decide(matrix, protocol, policy["index"], phase)
        _, fp32 = panel_reference(plan, policy, None)
        rmses = []
        for cell in policy["cells"]:
            _, raw = panel_reference(plan, policy, cell)
            bounds = np.asarray(cell["io"]["action_scale"]["bounds"], dtype=np.float32)
            applied = np.clip(raw, bounds[:, 0], bounds[:, 1])
            rmses.append(float(np.sqrt(np.mean((applied.astype(np.float64) - fp32) ** 2))))
        decision["fidelity_secondary"] = {"applied_action_rmse": rmses,
                    "level3_minus_level0_rmse": (np.asarray(rmses)[1::2] - rmses[::2]).tolist(),
                    "panel": "Registered calibration-unused FP32 fidelity trajectories; measured target-runtime actions."}
        results.append(decision)
    return results


def verify_decision_seal(plan_path, seal_path, digest):
    if b.sha(seal_path) != digest:
        raise ValueError("audit decision seal changed")
    seal = b.read(seal_path)
    if seal["phase"] != "audit" or seal["plan_sha256"] != b.sha(plan_path):
        raise ValueError("not an audit seal for this plan")
    output = b.ROOT / seal["data"]
    if b.sha(output / "result.json") != seal["manifest_sha256"] or phase_decisions(plan_path, output, "audit") != seal["decisions"]:
        raise ValueError("audit decisions no longer reproduce")
    return seal


def run(plan_path, output, phase):
    b.stage_a.set_execution_environment()
    plan, _ = verify_plan(plan_path, environment=True)
    phase_gate(plan_path, phase)
    output.mkdir(parents=True, exist_ok=False)
    keys, results = [], {}
    policies = [plan["smoke"]] if phase == "smoke" else plan["policies"]
    try:
        for policy in policies:
            for arm in ["fp32", *[c["id"] for c in policy["cells"]]]:
                i = len(keys)
                directory = output / policy["id"] / arm
                directory.parent.mkdir(exist_ok=True)
                argv = [sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                        "--data", str(directory), "--phase", phase, "--policy-index", str(0 if phase == "smoke" else policy["index"]), "--arm", arm]
                run_logged(argv, output, str(i), plan["timeouts"]["worker_seconds"][phase] + plan["timeouts"]["local_grace_seconds"])
                keys.append([policy["id"], arm])
                results[str(directory.relative_to(output) / "result.json")] = b.sha(directory / "result.json")
                print(json.dumps({"completed_arms": len(keys), "policy": policy["id"], "arm": arm}), flush=True)
    except BaseException as exc:
        b.write_new(output / "failure.json", {"type": type(exc).__name__, "message": str(exc), "completed_arms": keys})
        raise
    b.write_new(output / "result.json", {"phase": phase, "plan_sha256": b.sha(plan_path), "complete": True,
                "keys": keys, "results": results, "finished_utc": datetime.now(UTC).isoformat()})
    verify_phase(plan_path, output, phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "worker", "verify", "seal_audit"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--phase", choices=("smoke", "audit", "holdout"))
    parser.add_argument("--policy-index", type=int)
    parser.add_argument("--arm")
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    if args.data is not None:
        args.data = args.data.resolve()
    def terminate(signum, frame):
        raise InterruptedError("task supervisor/worker terminated")
    signal.signal(signal.SIGTERM, terminate)
    if args.mode == "prepare":
        prepare()
    elif args.mode == "run":
        run(args.plan, args.data, args.phase)
    elif args.mode == "worker":
        worker(args.plan, args.phase, args.policy_index, args.arm, args.data)
    elif args.mode == "verify":
        records = verify_phase(args.plan, args.data, args.phase)
        b.write_new(args.out, {"phase": args.phase, "verified_arms": len(records),
                    "episodes": sum(len(r) for r in records.values()), "plan_sha256": b.sha(args.plan),
                    "manifest_sha256": b.sha(args.data / "result.json"), "verifier_sha256": b.sha(__file__),
                    "created_utc": datetime.now(UTC).isoformat(), "audit_authorized": False, "holdout_authorized": False})
    else:
        if args.phase != "audit":
            raise ValueError("only audit decisions can be sealed")
        decisions = phase_decisions(args.plan, args.data, "audit")
        b.write_new(args.out, {"phase": "audit", "plan_sha256": b.sha(args.plan),
                    "manifest_sha256": b.sha(args.data / "result.json"), "data": str(args.data.relative_to(b.ROOT)),
                    "created_utc": datetime.now(UTC).isoformat(), "decisions": decisions, "holdout_authorized": False})


if __name__ == "__main__":
    main()
