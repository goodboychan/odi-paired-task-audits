#!/usr/bin/env python3
"""Prepare and verify disposable hybrid-action smoke; no cohort launch command."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import run_fresh_policy_task as old

ROOT = old.b.ROOT
CONFIG = ROOT / "configs/iclr27_action_timing_intervention_v1.json"
DOCS = ROOT / "docs/iclr27/action_timing_intervention_v1"
BASE = ROOT / "data/iclr27/action_timing_intervention_v1"
PLAN = DOCS / "smoke_execution_v1.json"
RUNNER = Path(__file__).resolve()


def schedules(config, horizon):
    schedule = config["schedule"]
    size, remainder = divmod(horizon * schedule["fraction_numerator"], schedule["fraction_denominator"])
    if remainder or not 0 < size < horizon:
        raise ValueError("invalid fixed window")
    middle = (horizon - size) // 2
    rng = np.random.Generator(np.random.PCG64(schedule["dispersed_seed"]))
    return {"early": list(range(size)), "middle": list(range(middle, middle + size)),
            "dispersed": sorted(rng.choice(horizon, size=size, replace=False).tolist())}


def action_source(arm, step, schedule):
    if arm == "artifact":
        return "device"
    if arm == "fp32":
        return "fp32"
    if arm == "early_injection":
        return "device" if step in schedule["early"] else "fp32"
    mapping = {"early_rescue": "early", "middle_rescue": "middle", "dispersed_rescue": "dispersed"}
    if arm not in mapping:
        raise ValueError("unregistered intervention arm")
    return "fp32" if step in schedule[mapping[arm]] else "device"


def state_snapshot(env):
    import mujoco
    unwrapped = env.unwrapped
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(unwrapped.model, spec))
    mujoco.mj_getState(unwrapped.model, unwrapped.data, state, spec)
    return {"mujoco_state_spec": int(spec), "integration": state.tolist(),
            "goal": unwrapped.goal.tolist(), "reset_rng": unwrapped.np_random.bit_generator.state}


def load_plan(environment=False):
    config = old.b.read(CONFIG)
    source, protocol = old.verify_plan(ROOT / config["source_execution"], environment=environment)
    plan = old.b.read(PLAN)
    for name, digest in plan["source_sha256"].items():
        if old.b.sha(ROOT / name) != digest:
            raise ValueError(f"hybrid source pin changed: {name}")
    if plan["cohort_authorized"] or plan["schedule"] != schedules(config, protocol["task"]["episode_cap"]):
        raise ValueError("smoke gate or schedule changed")
    remote = old.b.read(ROOT / plan["bundle"] / "server_plan.json")
    if old.b.sha(ROOT / plan["bundle"] / "server_plan.json") != plan["server_plan_sha256"]:
        raise ValueError("hybrid server plan changed")
    for name, digest in remote["files"].items():
        if old.b.sha(ROOT / plan["bundle"] / name) != digest:
            raise ValueError(f"hybrid input changed: {name}")
    return plan, config, source, protocol


def prepare():
    old.b.stage_a.set_execution_environment()
    config = old.b.read(CONFIG)
    source, protocol = old.verify_plan(ROOT / config["source_execution"], environment=True)
    permission = old.b.read(ROOT / source["permission_paths"]["audit"])
    historical = ROOT / permission["smoke_manifest"]
    if old.b.sha(historical) != permission["smoke_manifest_sha256"]:
        raise ValueError("historical smoke manifest changed")
    old.verify_phase(ROOT / config["source_execution"], historical.parent, "smoke")
    new_seeds = config["new_task_seeds"]
    task_seeds = {new_seeds["base"] + p["index"] * protocol["seed_blocks"]["policy_index_stride"] + j
                  for p in source["policies"] for j in range(new_seeds["count"])}
    if len(task_seeds) != len(source["policies"]) * new_seeds["count"]:
        raise ValueError("new task seed blocks overlap")
    previous = set(source["smoke_seeds"])
    for role, block in protocol["seed_blocks"].items():
        if isinstance(block, dict):
            previous.update(block["base"] + p["index"] * protocol["seed_blocks"]["policy_index_stride"] + j
                            for p in source["policies"] for j in range(block["count"]))
    if task_seeds & previous:
        raise ValueError("new task seeds overlap prior benchmark roles")
    candidate_cells = [c for p in source["policies"] for c in p["cells"]
                       if c["variant"] in (config["base_variant"], config["reference_variant"])]
    for policy in source["policies"]:
        candidates = [c for c in candidate_cells if c["group"] == policy["id"]]
        if len(candidates) != len(protocol["compile"]["levels"]) * len({config["base_variant"], config["reference_variant"]}):
            raise ValueError("incomplete intervention artifact family")
    bundle = BASE / "smoke_bundle_v1"
    bundle.mkdir(parents=True, exist_ok=False)
    remote = old.b.read(ROOT / source["bundle"] / "server_plan.json")
    files = {remote["server"], remote["helper"]}
    files.update(c["hef"] for c in source["smoke"]["cells"])
    digests = {}
    for name in sorted(files):
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / source["bundle"] / name, target)
        digests[name] = old.b.sha(target)
    remote.update({"files": digests, "smoke_cells": source["smoke"]["cells"],
                   "cohort_cells": [], "permission_names": {},
                   "call_counts": {"smoke": len(old.panel_reference(source, source["smoke"], None)[0]) * 2
                                    + len(source["smoke_seeds"]) * protocol["task"]["episode_cap"]}})
    old.b.write_new(bundle / "server_plan.json", remote)
    remote_root = str(Path(source["transport"]["remote_root"]).parent / config["experiment_id"])
    pins = {**source["source_files"], str(CONFIG.relative_to(ROOT)): old.b.sha(CONFIG),
            config["source_execution"]: old.b.sha(ROOT / config["source_execution"]),
            config["selection_analysis"]: old.b.sha(ROOT / config["selection_analysis"]),
            str(RUNNER.relative_to(ROOT)): old.b.sha(RUNNER),
            str(historical.relative_to(ROOT)): old.b.sha(historical)}
    plan = {"created_utc": datetime.now(UTC).isoformat(), "source_sha256": pins,
            "bundle": str(bundle.relative_to(ROOT)), "server_plan_sha256": old.b.sha(bundle / "server_plan.json"),
            "transport": {"host": source["transport"]["host"], "remote_root": remote_root},
            "timeouts": source["timeouts"], "schedule": schedules(config, protocol["task"]["episode_cap"]),
            "historical_smoke": str(historical.parent.relative_to(ROOT)),
            "candidate_cells": [{"id": c["id"], "hef_sha256": c["hef_sha256"], "spec": c["spec"], "variant": c["variant"]} for c in candidate_cells],
            "cohort_authorized": False, "smoke_authorized": True,
            "differential": "Historical disposable raw traces and pre/post fingerprints, not merely file hashes",
            "smoke_arms": [[c["id"], arm] for c in source["smoke"]["cells"] for arm in config["arms"]]}
    old.b.write_new(PLAN, plan)
    print(json.dumps({"plan": str(PLAN.relative_to(ROOT)), "schedule": plan["schedule"], "smoke_arms": len(plan["smoke_arms"]), "cohort_authorized": False}), flush=True)


def deploy():
    plan, _, _, _ = load_plan()
    host, remote = plan["transport"]["host"], plan["transport"]["remote_root"]
    command = "test ! -e " + shlex.quote(remote) + " && mkdir -p " + shlex.quote(remote)
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, command], check=True,
                   timeout=plan["timeouts"]["local_grace_seconds"])
    subprocess.run(["rsync", "-az", str(ROOT / plan["bundle"]) + "/", f"{host}:{remote}/"], check=True,
                   timeout=plan["timeouts"]["worker_seconds"]["smoke"])
    old.b.write_new(DOCS / "smoke_deployment_v1.json", {"plan_sha256": old.b.sha(PLAN),
                    "host": host, "remote_root": remote, "cohort_authorized": False})


def worker(cell_id, arm, output):
    old.b.stage_a.set_execution_environment()
    plan, config, source, protocol = load_plan(environment=True)
    if [cell_id, arm] not in plan["smoke_arms"]:
        raise ValueError("unregistered disposable arm")
    policy = source["smoke"]
    cell = next(c for c in policy["cells"] if c["id"] == cell_id)
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from stable_baselines3 import SAC
    from aep.robotics import make_fetch_goal_env, fetch_goal_distance
    from aep.robotics.fetchpush import flatten_fetch_observation, snapshot_fetch_state
    torch.set_num_threads(source["environment"]["torch_threads"])
    rpc, env = None, None
    started = time.monotonic()
    try:
        model = SAC.load(ROOT / policy["checkpoint"], device="cpu")
        predict = lambda obs: np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32)
        rpc = old.RPC(plan, cell, "smoke", output)
        observations, target_reference = old.panel_reference(source, policy, cell)
        _, fp32_reference = old.panel_reference(source, policy, None)
        def probe(when):
            for label, fn, reference, tolerance in (("device", rpc.predict, target_reference, None),
                                                    ("fp32", predict, fp32_reference, source["fp32_panel_tolerance"])):
                values = np.stack([fn(obs) for obs in observations])
                with (output / f"{label}_{when}.npy").open("xb") as stream:
                    np.save(stream, values, allow_pickle=False)
                old.verify_probe(values, reference, tolerance)
        probe("before")
        env = make_fetch_goal_env(protocol["training"]["environment"])
        bounds = np.asarray(cell["io"]["action_scale"]["bounds"], dtype=np.float32)
        if not np.array_equal(bounds[:, 0], env.action_space.low) or not np.array_equal(bounds[:, 1], env.action_space.high):
            raise ValueError("hybrid action bounds changed")
        with (output / "trace.jsonl").open("x") as stream:
            for seed in source["smoke_seeds"]:
                obs, _ = env.reset(seed=seed)
                initial = {k: v.tolist() for k, v in snapshot_fetch_state(env).items()}
                complete_initial = state_snapshot(env)
                initial_distance = fetch_goal_distance(env.unwrapped._get_obs())
                for step in range(protocol["task"]["episode_cap"]):
                    if not np.array_equal(obs, flatten_fetch_observation(env.unwrapped._get_obs())):
                        raise ValueError("hybrid observation contract differs")
                    device_raw, fp32_raw = rpc.predict(obs), predict(obs)
                    chosen = action_source(arm, step, plan["schedule"])
                    raw = device_raw if chosen == "device" else fp32_raw
                    applied = np.clip(raw, bounds[:, 0], bounds[:, 1])
                    before = obs.copy()
                    obs, reward, terminated, truncated, _ = env.step(applied)
                    current = env.unwrapped._get_obs()
                    row = {"episode_seed": seed, "step": step, "observation": before.tolist(),
                           "raw_action": raw.tolist(), "action": applied.tolist(), "device_raw": device_raw.tolist(),
                           "fp32_raw": fp32_raw.tolist(), "action_source": chosen, "reward": float(reward),
                           "distance": fetch_goal_distance(current), "achieved_goal": current["achieved_goal"].tolist(),
                           "desired_goal": current["desired_goal"].tolist(), "terminated": bool(terminated), "truncated": bool(truncated),
                           "initial_state": initial if step == 0 else None, "initial_simulator_state": complete_initial if step == 0 else None,
                           "initial_distance": initial_distance}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    if (terminated or truncated) and step + 1 != protocol["task"]["episode_cap"]:
                        raise ValueError("short hybrid episode")
        probe("after")
        rpc.close()
        rows = old.summarize_trace(output / "trace.jsonl", source["smoke_seeds"], protocol["task"]["episode_cap"], cell["io"],
                                   source["reward_identity_tolerance"], protocol["capability"]["success_distance_m"])
        old.b.write_new(output / "result.json", {"plan_sha256": old.b.sha(PLAN), "cell": cell_id, "arm": arm,
                        "complete": True, "rows": rows, "elapsed_seconds": time.monotonic()-started,
                        "files": {p.name: old.b.sha(p) for p in output.iterdir() if p.is_file()}})
    except BaseException as exc:
        old.b.write_new(output / "failure.json", {"type": type(exc).__name__, "message": str(exc), "complete": False})
        raise
    finally:
        if rpc is not None:
            rpc.abort()
        if env is not None:
            env.close()


def validate_sources(trace, arm, schedule):
    for row in trace:
        label = action_source(arm, row["step"], schedule)
        if row["action_source"] != label or row["raw_action"] != row[f"{label}_raw"]:
            raise ValueError("wrong action source or schedule")


def verify_smoke(output):
    old.b.stage_a.set_execution_environment()
    plan, config, source, protocol = load_plan(environment=True)
    manifest = old.b.read(output / "result.json")
    if (manifest["keys"] != plan["smoke_arms"] or not manifest["complete"]
            or manifest["plan_sha256"] != old.b.sha(PLAN)):
        raise ValueError("incomplete hybrid smoke support")
    import torch
    from stable_baselines3 import SAC
    from aep.robotics import make_fetch_goal_env
    from aep.robotics.fetchpush import flatten_fetch_observation
    torch.set_num_threads(source["environment"]["torch_threads"])
    policy = source["smoke"]
    model = SAC.load(ROOT / policy["checkpoint"], device="cpu")
    rows_out, times, shape = [], [], []
    horizon = protocol["task"]["episode_cap"]
    for index, (cell_id, arm) in enumerate(plan["smoke_arms"]):
        directory = output / str(index)
        result = old.b.read(directory / "result.json")
        if (old.b.sha(directory / "result.json") != manifest["results"][str(index)]
                or not result["complete"] or result["cell"] != cell_id or result["arm"] != arm
                or result["plan_sha256"] != old.b.sha(PLAN)):
            raise ValueError("hybrid result binding differs")
        for name, digest in result["files"].items():
            if old.b.sha(directory / name) != digest:
                raise ValueError("hybrid raw file changed")
        if {p.name for p in directory.iterdir() if p.is_file()} != {*result["files"], "result.json"}:
            raise ValueError("hybrid file inventory differs")
        status = old.b.read(output / f"{index}.exit.json")
        if status["status"] != "completed" or status["returncode"] != 0:
            raise ValueError("hybrid worker did not complete")
        cell = next(c for c in policy["cells"] if c["id"] == cell_id)
        trace = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
        validate_sources(trace, arm, plan["schedule"])
        rows = old.summarize_trace(directory / "trace.jsonl", source["smoke_seeds"], horizon, cell["io"],
                                   source["reward_identity_tolerance"], protocol["capability"]["success_distance_m"])
        if rows != result["rows"]:
            raise ValueError("hybrid reward differential differs")
        observations, reference = old.panel_reference(source, policy, cell)
        _, fp32_reference = old.panel_reference(source, policy, None)
        for when in ("before", "after"):
            old.verify_probe(np.load(directory / f"device_{when}.npy", allow_pickle=False), reference, None)
            old.verify_probe(np.load(directory / f"fp32_{when}.npy", allow_pickle=False), fp32_reference, source["fp32_panel_tolerance"])
        obs = np.concatenate([observations, np.asarray([r["observation"] for r in trace], dtype=np.float32), observations])
        raw = np.concatenate([np.load(directory / "device_before.npy", allow_pickle=False),
                              np.asarray([r["device_raw"] for r in trace], dtype=np.float32),
                              np.load(directory / "device_after.npy", allow_pickle=False)])
        marker = old.server_module().MARKER
        messages = [json.loads(line[len(marker):]) for line in (directory / "rpc.stdout.log").read_text().splitlines() if line.startswith(marker)]
        if (len(messages) != len(obs)+2 or messages[0]["kind"] != "ready"
                or messages[0]["cell_id"] != cell_id or messages[0]["hef_sha256"] != cell["hef_sha256"]
                or messages[0]["server_plan_sha256"] != plan["server_plan_sha256"]
                or messages[-1] != {"kind": "closed", "calls": len(obs), "configures": 1, "activations": 1}
                or old.b.read(directory / "rpc.exit.json") != {"returncode": 0, "calls": len(obs)}):
            raise ValueError("hybrid RPC support differs")
        for j, message in enumerate(messages[1:-1]):
            if (message["kind"] != "action" or message["seq"] != j
                    or message["observation_sha256"] != hashlib.sha256(obs[j].astype("<f4").tobytes()).hexdigest()
                    or not np.array_equal(np.asarray(message["raw"], dtype=np.float32), raw[j])):
                raise ValueError("hybrid device action not bound to current observation")
        env = make_fetch_goal_env(protocol["training"]["environment"])
        try:
            for j, row in enumerate(trace):
                if row["step"] == 0:
                    observation, _ = env.reset(seed=row["episode_seed"])
                    if state_snapshot(env) != row["initial_simulator_state"]:
                        raise ValueError("full simulator/reset RNG replay differs")
                if not np.array_equal(observation, np.asarray(row["observation"], dtype=np.float32)):
                    raise ValueError("hybrid current-state replay differs")
                fp32 = model.predict(observation, deterministic=True)[0]
                if not np.array_equal(fp32, np.asarray(row["fp32_raw"], dtype=np.float32)):
                    raise ValueError("hybrid FP32 action not from current state")
                observation, reward, terminated, truncated, _ = env.step(np.asarray(row["action"], dtype=np.float32))
                if (float(reward) != row["reward"] or bool(terminated) != row["terminated"] or bool(truncated) != row["truncated"]
                        or not np.array_equal(observation, flatten_fetch_observation(env.unwrapped._get_obs()))):
                    raise ValueError("hybrid simulator/reward replay differs")
        finally:
            env.close()
        if arm in ("artifact", "fp32"):
            old_arm = cell_id if arm == "artifact" else "fp32"
            previous = ROOT / plan["historical_smoke"] / policy["id"] / old_arm
            historic_trace = [json.loads(line) for line in (previous / "trace.jsonl").read_text().splitlines()]
            for a, b in zip(trace, historic_trace, strict=True):
                if any(a[key] != b[key] for key in b):
                    raise ValueError("unmodified historical trajectory differential failed")
            if rows != old.b.read(previous / "result.json")["rows"]:
                raise ValueError("unmodified historical return differential failed")
        counts = {label: sum(r["action_source"] == label for r in trace) for label in ("device", "fp32")}
        shape.append({"cell": cell_id, "arm": arm, "applied_source_counts": counts,
                      "device_calls_including_probes": len(obs), "configures": messages[-1]["configures"], "activations": messages[-1]["activations"]})
        rows_out.extend(rows)
        times.append(result["elapsed_seconds"])
    return {"plan_sha256": old.b.sha(PLAN), "manifest_sha256": old.b.sha(output / "result.json"),
            "verified_arms": len(shape), "verified_episodes": len(rows_out), "shapes": shape,
            "worker_seconds": {"mean": float(np.mean(times)), "max": max(times), "all": times},
            "verification": "Raw reward, current-state simulation and FP32 replay, full initial integration state/reset RNG, source schedule, device RPC binding, pre/post panel and unmodified historical trajectories pass.",
            "scientific_result": False, "cohort_authorized": False}


def run_smoke():
    plan, _, _, _ = load_plan()
    receipt = old.b.read(DOCS / "smoke_deployment_v1.json")
    if receipt["plan_sha256"] != old.b.sha(PLAN):
        raise ValueError("deployment receipt differs")
    output = BASE / "smoke_v1"
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    try:
        for i, (cell, arm) in enumerate(plan["smoke_arms"]):
            argv = [sys.executable, "-B", str(RUNNER), "worker", "--cell", cell, "--arm", arm, "--data", str(output / str(i))]
            old.run_logged(argv, output, str(i), plan["timeouts"]["worker_seconds"]["smoke"] + plan["timeouts"]["local_grace_seconds"])
            results[str(i)] = old.b.sha(output / str(i) / "result.json")
            print(json.dumps({"completed": i+1, "total": len(plan["smoke_arms"]), "arm": arm}), flush=True)
        old.b.write_new(output / "result.json", {"keys": plan["smoke_arms"], "results": results,
                        "complete": True, "plan_sha256": old.b.sha(PLAN)})
        audit = verify_smoke(output)
        old.b.write_new(DOCS / "smoke_audit_v1.json", audit)
        print(json.dumps(audit, indent=2), flush=True)
    except BaseException as exc:
        old.b.write_new(output / "failure.json", {"type": type(exc).__name__, "message": str(exc), "completed": list(results)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "deploy", "smoke", "worker", "verify"))
    parser.add_argument("--cell")
    parser.add_argument("--arm")
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise InterruptedError("hybrid process terminated")
    signal.signal(signal.SIGTERM, terminate)
    if args.mode == "prepare":
        prepare()
    elif args.mode == "deploy":
        deploy()
    elif args.mode == "smoke":
        run_smoke()
    elif args.mode == "worker":
        worker(args.cell, args.arm, args.data)
    else:
        print(json.dumps(verify_smoke(BASE / "smoke_v1"), indent=2))
