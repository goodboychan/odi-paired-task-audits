#!/usr/bin/env python3
"""Sealed CPU training and FP32 capability only; no compiled task outcomes.

The same train/checkpoint/capability functions serve disposable smoke and the
production worker. A completed checkpoint is sufficient for recovery even if
the external receipt was never written. Partial training is never called an
exact resume, and is never retried automatically.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
from datetime import UTC, datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
PROTOCOL = ROOT / "configs/iclr27_fresh_policy_decision_stage_a_v1.json"
PREPARATION = ROOT / "docs/iclr27/fresh_policy_decision_v1/stage_a_preparation.json"
PRODUCTION = ROOT / "runs/iclr27/fresh_policy_decision_v1/stage_a"
SOURCES = [Path(__file__).relative_to(ROOT).as_posix(),
           "src/aep/robotics/__init__.py", "src/aep/robotics/fetchpush.py",
           "scripts/export_mujoco_sac_actor_onnx.py", "src/aep/gate0/policy_artifacts.py",
           "scripts/train_fetch_goal_sac_controller.py"]


def set_execution_environment():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    """Publish a complete JSON file without replacing an existing record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)  # atomic no-clobber publication
    finally:
        os.unlink(temporary)  # only this call's validated temporary file


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def environment():
    return {"python": sys.version, "executable": sys.executable,
            "python_binary_sha256": sha(Path(sys.executable).resolve()),
            "hostname": platform.node(), "machine": platform.machine(),
            "packages": sorted((d.metadata["Name"].lower(), d.version) for d in importlib.metadata.distributions()),
            "device": "cpu", "torch_threads": 1,
            "environment_variables": {k: os.environ.get(k) for k in
                                      ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "MUJOCO_GL")}}


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def protocol():
    if sha(PROTOCOL) != read(PREPARATION)["config_sha256"]:
        raise ValueError("Stage-A protocol differs from its preparation seal")
    return read(PROTOCOL)


def contract(config, seed, steps):
    return {"protocol_sha256": sha(PROTOCOL), "driver_sha256": sha(__file__),
            "seed": seed, "steps": steps, "training": config["training"],
            "device": "cpu", "torch_threads": 1}


def train_or_load(config, seed, steps, directory, *, retry=False):
    import torch
    from stable_baselines3 import SAC
    from aep.robotics import make_fetch_goal_env

    torch.set_num_threads(1)
    binding = contract(config, seed, steps)
    checkpoint = directory / "checkpoint.zip"
    receipt = directory / "checkpoint_receipt.json"

    def load_verified():
        model = SAC.load(checkpoint, device="cpu")
        if getattr(model, "aep_training_contract", None) != binding or model.num_timesteps != steps:
            raise ValueError("saved checkpoint has wrong training contract or step count")
        digest = sha(checkpoint)
        if receipt.exists():
            if read(receipt) != {"binding": binding, "checkpoint_sha256": digest}:
                raise ValueError("checkpoint receipt/hash mismatch")
        else:
            write_new(receipt, {"binding": binding, "checkpoint_sha256": digest})
        return model

    directory.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        return load_verified(), False
    if receipt.exists():
        raise ValueError("checkpoint disappeared; refusing automatic retraining")
    pending = sorted(directory.glob("checkpoint_attempt_*.zip"))
    if pending:
        if len(pending) != 1:
            raise ValueError("ambiguous unpublished checkpoint; preserve and inspect")
        saved = SAC.load(pending[0], device="cpu")
        if getattr(saved, "aep_training_contract", None) != binding or saved.num_timesteps != steps:
            raise ValueError("unpublished checkpoint is incomplete or has wrong binding")
        os.link(pending[0], checkpoint)
        return load_verified(), False
    attempts = sorted(directory.glob("training_attempt_*.json"))
    if attempts and (not retry or len(attempts) >= 2):
        raise ValueError("incomplete training retained; explicit retry permitted once only")
    write_new(directory / f"training_attempt_{len(attempts) + 1}.json",
              {"started_utc": datetime.now(UTC).isoformat(), "binding": binding})
    training = config["training"]
    env = make_fetch_goal_env(training["environment"])
    try:
        model = SAC("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                    policy_kwargs={"activation_fn": torch.nn.ReLU, "net_arch": training["hidden_dims"]},
                    **{key: training[key] for key in ("learning_rate", "buffer_size", "learning_starts", "batch_size", "gamma", "tau", "train_freq", "gradient_steps")})
        model.aep_training_contract = binding
        model.learn(total_timesteps=steps)
        if model.num_timesteps != steps:
            raise ValueError("training did not finish the exact registered schedule")
        temporary = directory / f"checkpoint_attempt_{len(attempts) + 1}.zip"
        model.save(temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, checkpoint)  # preserve attempt file, do not overwrite
        return load_verified(), True
    finally:
        env.close()


def capability(config, model, episode_seeds):
    import numpy as np
    from aep.robotics import make_fetch_goal_env, fetch_goal_distance

    gate = config["capability"]
    rows = []
    env = make_fetch_goal_env(config["training"]["environment"])
    try:
        for seed in episode_seeds:
            observation, _ = env.reset(seed=seed)
            initial = fetch_goal_distance(env.unwrapped._get_obs())
            distance = initial
            ever = initial <= gate["success_distance_m"]
            finite, total, length = True, 0.0, 0
            for step in range(gate["episode_cap"]):
                action, _ = model.predict(observation, deterministic=True)
                action = np.clip(action, env.action_space.low, env.action_space.high)
                observation, reward, terminated, truncated, _ = env.step(action)
                distance = fetch_goal_distance(env.unwrapped._get_obs())
                finite &= bool(np.isfinite(reward) and np.isfinite(observation).all() and np.isfinite(action).all() and np.isfinite(distance))
                total += float(reward)
                length = step + 1
                ever |= distance <= gate["success_distance_m"]
                if terminated or truncated:
                    break
            rows.append({"episode_seed": seed, "arm": "fp32", "length": length,
                         "finite": finite, "return": total if finite else None,
                         "terminal_success": bool(distance <= gate["success_distance_m"]),
                         "ever_success": bool(ever), "distance_improvement": float(initial - distance) if finite else None})
    finally:
        env.close()
    return {"rows": rows, "decision": capability_decision(config, rows, episode_seeds)}


def capability_decision(config, rows, expected_seeds):
    import math

    if [r["episode_seed"] for r in rows] != list(expected_seeds) or not rows:
        raise ValueError("missing, duplicate or reordered capability records")
    if any(r["arm"] != "fp32" for r in rows):
        raise ValueError("compiled outcomes are not capability inputs")
    gate = config["capability"]
    finite = all(r["finite"] is True and r["length"] == gate["episode_cap"]
                 and all(isinstance(r[key], (int, float)) and math.isfinite(r[key]) for key in ("return", "distance_improvement"))
                 and isinstance(r["terminal_success"], bool) and isinstance(r["ever_success"], bool)
                 for r in rows)
    return {"passes": bool(finite
                and sum(r["terminal_success"] for r in rows) / len(rows) >= gate["minimum_terminal_success_rate"]
                and sum(r["ever_success"] for r in rows) / len(rows) >= gate["minimum_ever_success_rate"]
                and sum(r["distance_improvement"] for r in rows) / len(rows) >= gate["minimum_mean_goal_distance_improvement_m"]),
            "full_finite_episodes": finite, "episodes": len(rows)}


def seed_block(config, index):
    b = config["seed_blocks"]["capability"]
    start = b["base"] + config["seed_blocks"]["policy_index_stride"] * index
    return list(range(start, start + b["count"]))


def verify_seal(path):
    seal = read(path)
    # JSON roundtrip normalizes version tuples to lists.
    actual = json.loads(json.dumps(environment()))
    if seal["environment"] != actual or seal["source_hashes"] != source_hashes():
        raise ValueError("execution environment or frozen source changed")
    if seal["protocol_sha256"] != sha(PROTOCOL) or seal["preparation_sha256"] != sha(PREPARATION):
        raise ValueError("protocol/preparation seal changed")
    if seal["scope"] != "training_and_fp32_capability_only" or seal["production_root"] != str(PRODUCTION):
        raise ValueError("wrong execution scope or directory")
    smoke = read(seal["smoke_path"])
    if sha(seal["smoke_path"]) != seal["smoke_sha256"] or not smoke["passes"]:
        raise ValueError("smoke evidence changed or failed")
    protocol()
    return seal


def worker(seal_path, index, retry):
    verify_seal(seal_path)
    config = protocol()
    if not 0 <= index < 8:
        raise ValueError("unregistered policy index")
    seed = config["cohort"]["policy_seeds"][index]
    directory = PRODUCTION / f"seed{seed}"
    with exclusive(directory / ".lock"):
        model, trained = train_or_load(config, seed, config["training"]["total_timesteps"], directory, retry=retry)
        output = directory / "capability.json"
        binding = {"checkpoint_sha256": sha(directory / "checkpoint.zip"), "seal_sha256": sha(seal_path), "policy_index": index, "seed": seed}
        if output.exists():
            result = read(output)
            if result["binding"] != binding or result["decision"] != capability_decision(config, result["rows"], seed_block(config, index)):
                raise ValueError("cached capability record has wrong binding or decision")
        else:
            result = {**capability(config, model, seed_block(config, index)), "binding": binding}
            write_new(output, result)
        print(json.dumps({"seed": seed, "trained_this_call": trained, **result["decision"]}), flush=True)


def run_campaign(seal_path, retry):
    seal = verify_seal(seal_path)
    PRODUCTION.mkdir(parents=True, exist_ok=True)
    with exclusive(PRODUCTION / ".campaign.lock"):
        attempt = Path(tempfile.mkdtemp(prefix="campaign-", dir=PRODUCTION))
        for index in range(8):
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--seal", str(seal_path.resolve()), "--index", str(index)]
            if retry:
                command.append("--retry-incomplete")
            with (attempt / f"{index}.stdout.log").open("x") as stdout, (attempt / f"{index}.stderr.log").open("x") as stderr:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
                write_new(attempt / f"{index}.process.json", {"pid": child.pid, "argv": command, "started_utc": datetime.now(UTC).isoformat()})
                try:
                    code = child.wait(timeout=seal["worker_timeout_seconds"])
                except BaseException as error:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    write_new(attempt / f"{index}.exit.json", {"status": "timeout" if isinstance(error, subprocess.TimeoutExpired) else "interrupted", "returncode": child.returncode})
                    raise RuntimeError("worker timed out or was interrupted; retained attempt, no automatic retry") from error
                write_new(attempt / f"{index}.exit.json", {"status": "completed" if code == 0 else "failed", "returncode": code})
                if code:
                    raise RuntimeError("worker failed; retained attempt, no automatic retry")
        config = protocol()
        rows = [read(PRODUCTION / f"seed{s}" / "capability.json") for s in config["cohort"]["policy_seeds"]]
        write_new(attempt / "result.json", {"all_eight_pass": all(r["decision"]["passes"] for r in rows),
                  "capability_files": {str(PRODUCTION / f"seed{s}" / "capability.json"): sha(PRODUCTION / f"seed{s}" / "capability.json") for s in config["cohort"]["policy_seeds"]},
                  "artifact_outcomes_allowed": False, "next_stage": "Stage B source/panel lock required"})


def main():
    set_execution_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "worker", "run"))
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--retry-incomplete", action="store_true")
    args = parser.parse_args()
    if args.mode == "check":
        verify_seal(args.seal)
        print("Stage-A training/capability seal verified; no training launched")
    elif args.mode == "worker":
        if args.index is None:
            parser.error("worker requires --index")
        worker(args.seal, args.index, args.retry_incomplete)
    else:
        def stop_on_term(signum, frame):
            raise InterruptedError("supervisor received SIGTERM")
        signal.signal(signal.SIGTERM, stop_on_term)
        run_campaign(args.seal, args.retry_incomplete)


if __name__ == "__main__":
    main()
