#!/usr/bin/env python3
"""Locally sealed FP32 panels and source exports; never compile or run task arms."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

import run_fresh_policy_stage_a as stage_a

ROOT = stage_a.ROOT
EXPORTER = ROOT / "scripts/export_mujoco_sac_actor_onnx.py"
SELECTOR = "src/aep/iclr27/e20.py"
DEFAULT_PLAN = ROOT / "docs/iclr27/fresh_policy_decision_v1/stage_b_execution_v1.json"
OUTPUT = ROOT / "data/iclr27/fresh_policy_decision_v1/stage_b"
SMOKE = ROOT / "data/iclr27/fresh_policy_decision_v1/stage_b_smoke_v1"
read, sha, write_new = stage_a.read, stage_a.sha, stage_a.write_new


def sources():
    return {**stage_a.source_hashes(), SELECTOR: sha(ROOT / SELECTOR),
            str(Path(__file__).relative_to(ROOT)): sha(__file__)}


def inventory():
    """Conservative SHA256-token exclusion, retaining the exact inspected scope."""
    token = re.compile(rb"(?<![A-Fa-f0-9])[a-fA-F0-9]{64}(?![A-Fa-f0-9])")
    found, records = set(), []
    objects = subprocess.run(["git", "rev-list", "--objects", "--all", "--", "configs", "docs", "data"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    for line in objects:
        oid, _, path = line.partition(" ")
        if not path.endswith(".json"):
            continue
        raw = subprocess.run(["git", "cat-file", "blob", oid], cwd=ROOT, capture_output=True, check=True).stdout
        found.update(x.decode().lower() for x in token.findall(raw))
        records.append({"git_blob": oid, "path": path})
    current = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z",
                              "configs", "docs", "data"], cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    for relative in sorted(set(current)):
        p = ROOT / relative
        # Fresh cohort evidence must not become its own development exclusion.
        if "fresh_policy_decision" in relative or p.suffix != ".json" or not p.is_file():
            continue
        raw = p.read_bytes()
        found.update(x.decode().lower() for x in token.findall(raw))
        records.append({"path": relative, "sha256": sha(p)})
    return {"sha256_tokens": sorted(found), "records": records,
            "scope": "All reachable local-git JSON blobs under configs/docs/data, plus current tracked/nonignored JSON there excluding this fresh cohort. All SHA256 tokens conservatively excluded, not just named source keys. No remote, unreachable git, ignored run, binary-only or unrecorded development inventory."}


def cohort(campaign):
    config = stage_a.protocol()
    result = read(campaign / "result.json")
    entries = []
    for index, seed in enumerate(config["cohort"]["policy_seeds"]):
        directory = stage_a.PRODUCTION / f"seed{seed}"
        cap_path, checkpoint = directory / "capability.json", directory / "checkpoint.zip"
        cap, receipt = read(cap_path), read(directory / "checkpoint_receipt.json")
        if result["capability_files"][str(cap_path)] != sha(cap_path):
            raise ValueError("capability digest changed")
        decision = stage_a.capability_decision(config, cap["rows"], stage_a.seed_block(config, index))
        if decision != cap["decision"] or not decision["passes"]:
            raise ValueError("cohort capability gate missed")
        binding = stage_a.contract(config, seed, config["training"]["total_timesteps"])
        if receipt != {"binding": binding, "checkpoint_sha256": sha(checkpoint)}:
            raise ValueError("checkpoint receipt mismatch")
        if read(campaign / f"{index}.exit.json") != {"status": "completed", "returncode": 0}:
            raise ValueError("worker was not completed")
        entries.append({"index": index, "seed": seed, "checkpoint": str(checkpoint.relative_to(ROOT)),
                        "checkpoint_sha256": sha(checkpoint), "capability_sha256": sha(cap_path)})
    if len({e["checkpoint_sha256"] for e in entries}) != len(entries):
        raise ValueError("duplicate cohort checkpoint")
    return entries


def prepare(path, campaign, stage_a_seal):
    stage_a.verify_seal(stage_a_seal)
    entries, history = cohort(campaign), inventory()
    if any(e["checkpoint_sha256"] in history["sha256_tokens"] for e in entries):
        raise ValueError("development checkpoint reused")
    smoke_a = Path(read(stage_a_seal)["smoke_path"])
    old_smoke = read(smoke_a)
    summary = read(smoke_a.parent / "export/sac_actor_onnx_export_summary.json")
    plan = {"stage": "B_local_source_panel_preparation", "created_utc": datetime.now(UTC).isoformat(),
            "protocol_sha256": sha(stage_a.PROTOCOL), "stage_a_seal": str(stage_a_seal.relative_to(ROOT)),
            "stage_a_seal_sha256": sha(stage_a_seal), "campaign": str(campaign.relative_to(ROOT)),
            "campaign_result_sha256": sha(campaign / "result.json"), "cohort": entries,
            "source_hashes": sources(), "environment": stage_a.environment(), "development_inventory": history,
            "output": str(OUTPUT.relative_to(ROOT)), "smoke_output": str(SMOKE.relative_to(ROOT)),
            "smoke_checkpoint": str((smoke_a.parent / "policy/checkpoint.zip").relative_to(ROOT)),
            "smoke_checkpoint_sha256": old_smoke["checkpoint_sha256"],
            "smoke_role_seed_bases": {"calibration": 987656000, "fidelity": 987657000},
            "export": {"opset": summary["opset"], "onnx_ir_version": summary["onnx_ir_version"],
                       "action_scale_mode": summary["action_scale_mode"], "obs_dim": summary["obs_dim"],
                       "action_dim": summary["action_dim"], "max_abs_tolerance": 1e-5},
            "worker_timeout_seconds": 600, "export_timeout_seconds": 180, "automatic_retries": 0,
            "timeout_basis": "Administrative ceilings, not measured runtime estimates.",
            "registered_predictions": [{"id": "B1", "prediction": "Disjoint roles yield no exact float32 observation overlap.",
                "falsified_if": "Any calibration-source row equals any fidelity row; stop without replacing rows."},
                {"id": "B2", "prediction": "All saved actors export with the fixed action contract and full-panel parity tolerance.",
                 "falsified_if": "Any export fails, contract changes, nonfinite value appears or max absolute parity exceeds the fixed tolerance."}],
            "prohibitions": ["No training, seed replacement, row deletion, shortened episodes, artifact actions, audit/holdout collection, compilation or automatic retry.",
                             "No stage-B completion claim before actual compiler environment and compile preflight are separately pinned."],
            "my_honest_expectation": "Local disjointness/parity likely pass given the disposable export smoke; this says nothing about DFC compatibility, full-budget AdaRound or task utility.",
            "compiler_environment_status": "pending_read_only_host_audit_and_separate_compile_preflight",
            "compilation_authorized": False, "artifact_task_outcomes_authorized": False}
    write_new(path, plan)


def verify_plan(path):
    plan = read(path)
    if plan["source_hashes"] != sources() or plan["environment"] != json.loads(json.dumps(stage_a.environment())):
        raise ValueError("Stage-B execution source/environment changed")
    if plan["protocol_sha256"] != sha(stage_a.PROTOCOL):
        raise ValueError("protocol changed")
    a = ROOT / plan["stage_a_seal"]
    if sha(a) != plan["stage_a_seal_sha256"]:
        raise ValueError("Stage-A seal changed")
    stage_a.verify_seal(a)
    if sha(ROOT / plan["campaign"] / "result.json") != plan["campaign_result_sha256"]:
        raise ValueError("campaign changed")
    if cohort(ROOT / plan["campaign"]) != plan["cohort"]:
        raise ValueError("source cohort changed")
    if plan["compilation_authorized"] or plan["artifact_task_outcomes_authorized"]:
        raise ValueError("wrong Stage-B scope")
    return plan


def collect_panel(config, model, seeds):
    import numpy as np
    from aep.robotics import make_fetch_goal_env
    from aep.robotics.fetchpush import flatten_fetch_observation, snapshot_fetch_state
    env = make_fetch_goal_env(config["training"]["environment"])
    rows = {k: [] for k in ("observation", "action", "episode_id", "episode_seed", "timestep", "qpos", "qvel", "goal")}
    horizon = config["panels"]["states_per_episode"]
    try:
        for episode, seed in enumerate(seeds):
            obs, _ = env.reset(seed=seed)
            for step in range(horizon):
                if not np.array_equal(obs, flatten_fetch_observation(env.unwrapped._get_obs())):
                    raise ValueError("observation contract changed")
                action, _ = model.predict(obs, deterministic=True)
                action = np.clip(action, env.action_space.low, env.action_space.high)
                if not np.isfinite(obs).all() or not np.isfinite(action).all():
                    raise ValueError("nonfinite panel")
                values = {"observation": obs.copy(), "action": action.copy(), "episode_id": episode,
                          "episode_seed": seed, "timestep": step, **snapshot_fetch_state(env)}
                for key in rows:
                    rows[key].append(values[key])
                obs, reward, terminated, truncated, _ = env.step(action)
                if not np.isfinite(obs).all() or not np.isfinite(reward):
                    raise ValueError("nonfinite panel transition")
                if (terminated or truncated) and step + 1 != horizon:
                    raise ValueError("short panel episode; no replacement")
    finally:
        env.close()
    return {key: np.asarray(value) for key, value in rows.items()}


def validate_panels(config, panels, index):
    import numpy as np
    from aep.iclr27.e20 import calibration_indices
    cal, fid = panels["calibration"], panels["fidelity"]
    if len(cal["observation"]) != config["panels"]["calibration_source_rows"] or len(fid["observation"]) != config["panels"]["fidelity_rows"]:
        raise ValueError("wrong panel count")
    def ids(p):
        return set(zip(p["episode_seed"].tolist(), p["timestep"].tolist()))
    for panel in panels.values():
        size = len(panel["observation"])
        if any(len(v) != size for v in panel.values()) or len(ids(panel)) != size:
            raise ValueError("misaligned rows or duplicate state IDs")
    if ids(cal) & ids(fid):
        raise ValueError("overlapping state IDs")
    # Numeric equality includes signed zero. Canonicalize zero before byte keys.
    def row_keys(p):
        a = np.asarray(p["observation"], dtype="<f4").copy()
        if not np.isfinite(a).all():
            raise ValueError("nonfinite observation")
        a[a == 0] = 0
        return {row.tobytes() for row in a}
    if row_keys(cal) & row_keys(fid):
        raise ValueError("exact calibration/fidelity observation overlap")
    return {variant: calibration_indices(cal["episode_id"], cal["timestep"], variant_id=variant,
                count=config["panels"]["calibration_rows_per_rule"],
                random_seed=config["panels"]["random_rule_seed_base"] + index)
            for variant in config["panels"]["variant_ids"]}


def npz_new(path, **arrays):
    import numpy as np
    with path.open("xb") as handle:
        np.savez(handle, **arrays)


def prepare_policy(plan_path, index, smoke=False):
    import numpy as np
    import torch
    from stable_baselines3 import SAC
    plan, config = verify_plan(plan_path), stage_a.protocol()
    if not 0 <= index < len(plan["cohort"]):
        raise ValueError("unregistered policy index")
    entry = plan["cohort"][index]
    directory = ROOT / plan["smoke_output"] if smoke else ROOT / plan["output"] / f"seed{entry['seed']}"
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = ROOT / (plan["smoke_checkpoint"] if smoke else entry["checkpoint"])
    digest = plan["smoke_checkpoint_sha256"] if smoke else entry["checkpoint_sha256"]
    if sha(checkpoint) != digest:
        raise ValueError("source checkpoint changed")
    torch.set_num_threads(plan["environment"]["torch_threads"])
    model = SAC.load(checkpoint, device="cpu")
    if not smoke and (model.num_timesteps != config["training"]["total_timesteps"]
                     or model.aep_training_contract != stage_a.contract(config, entry["seed"], model.num_timesteps)):
        raise ValueError("embedded training binding mismatch")
    panels = {}
    for role in ("calibration", "fidelity"):
        b = config["seed_blocks"][role]
        start = plan["smoke_role_seed_bases"][role] if smoke else b["base"] + config["seed_blocks"]["policy_index_stride"] * index
        panels[role] = collect_panel(config, model, range(start, start + b["count"]))
        npz_new(directory / f"{role}.npz", **panels[role])
    selections = validate_panels(config, panels, index)
    for variant, rows in selections.items():
        npz_new(directory / f"calibration_{variant}.npz", row_index=rows,
                **{k: v[rows] for k, v in panels["calibration"].items()})
    all_obs = np.concatenate([panels[role]["observation"] for role in ("calibration", "fidelity")])
    npz_new(directory / "export_panel.npz", observation=all_obs)
    export = plan["export"]
    command = [sys.executable, str(EXPORTER), "--model-path", str(checkpoint),
               "--states-path", str(directory / "export_panel.npz"), "--output-dir", str(directory / "export"),
               "--parity-count", str(len(all_obs)), "--opset", str(export["opset"]),
               "--onnx-ir-version", str(export["onnx_ir_version"]), "--action-scale-mode", export["action_scale_mode"]]
    with (directory / "export.stdout.log").open("x") as stdout, (directory / "export.stderr.log").open("x") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True, timeout=plan["export_timeout_seconds"])
    summary = read(directory / "export/sac_actor_onnx_export_summary.json")
    parity = summary["onnxruntime_vs_expected"]
    error = parity["abs_error"]["max"]
    if (parity["status"] != "ok" or parity["sample_count"] != len(all_obs) or not np.isfinite(error)
            or error > export["max_abs_tolerance"] or summary["obs_dim"] != export["obs_dim"]
            or summary["action_dim"] != export["action_dim"] or summary["action_scale_mode"] != export["action_scale_mode"]
            or summary["onnx"]["op_counts"].get("Tanh") != 1 or sha(checkpoint) != digest):
        raise ValueError("export parity or IO contract failed")
    onnx = directory / "export/sac_actor_tanh.onnx"
    if not smoke and sha(onnx) in plan["development_inventory"]["sha256_tokens"]:
        raise ValueError("development ONNX reused")
    result = {"passes": True, "smoke": smoke, "policy_index": index, "source_checkpoint_sha256": digest,
              "plan_sha256": sha(plan_path), "source_hashes": sources(), "onnx_sha256": sha(onnx),
              "onnx_max_abs_error": error, "parity_states": len(all_obs),
              "calibration_rows": len(panels["calibration"]["observation"]),
              "fidelity_rows": len(panels["fidelity"]["observation"]),
              "exact_observation_overlap": 0, "state_id_overlap": 0,
              "variant_rows": {v: len(rows) for v, rows in selections.items()},
              "files": {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()},
              "training_called": False, "artifact_task_outcomes_allowed": False}
    write_new(directory / "result.json", result)
    return result


def run_child(plan_path, command, directory):
    plan = read(plan_path)
    with (directory / "stdout.log").open("x") as stdout, (directory / "stderr.log").open("x") as stderr:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
        write_new(directory / "process.json", {"pid": child.pid, "argv": command, "started_utc": datetime.now(UTC).isoformat()})
        try:
            code = child.wait(timeout=plan["worker_timeout_seconds"])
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
            write_new(directory / "exit.json", {"status": "interrupted_or_timeout", "returncode": child.returncode})
            raise
        write_new(directory / "exit.json", {"status": "completed" if code == 0 else "failed", "returncode": code})
        if code:
            raise RuntimeError("Stage-B worker failed; evidence retained, no automatic retry")


def run(plan_path, smoke=False):
    plan = verify_plan(plan_path)
    root = ROOT / plan["output"]
    root.mkdir(parents=True, exist_ok=True)
    with stage_a.exclusive(root / ".lock"):
        if not smoke:
            s = read(ROOT / plan["smoke_output"] / "result.json")
            if not s["passes"] or not s["smoke"] or s["plan_sha256"] != sha(plan_path) or s["source_hashes"] != sources():
                raise ValueError("same-driver smoke missing or stale")
            for path, digest in s["files"].items():
                if sha(ROOT / plan["smoke_output"] / path) != digest:
                    raise ValueError("smoke evidence changed")
        campaign = Path(tempfile.mkdtemp(prefix="smoke-" if smoke else "campaign-", dir=root))
        write_new(campaign / "execution_receipt.json", {"plan_sha256": sha(plan_path),
                  "smoke_sha256": None if smoke else sha(ROOT / plan["smoke_output"] / "result.json"),
                  "source_hashes": sources(), "created_utc": datetime.now(UTC).isoformat()})
        for index in ([0] if smoke else range(len(plan["cohort"]))):
            d = campaign / str(index)
            d.mkdir()
            command = [sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path), "--index", str(index)]
            run_child(plan_path, command + (["--smoke"] if smoke else []), d)
        if not smoke:
            results = [read(root / f"seed{e['seed']}" / "result.json") for e in plan["cohort"]]
            if len({r["onnx_sha256"] for r in results}) != len(results):
                raise ValueError("duplicate cohort ONNX")
            write_new(root / "source_panel_manifest.json", {"local_source_panel_gate_passed": True,
                "plan_sha256": sha(plan_path), "policy_results": {
                    f"seed{e['seed']}/result.json": sha(root / f"seed{e['seed']}" / "result.json") for e in plan["cohort"]},
                "compiler_environment_and_preflight": "pending_separate_gate", "stage_b_complete": False,
                "compilation_authorized": False, "artifact_task_outcomes_authorized": False})


def main():
    stage_a.set_execution_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "run", "worker"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--stage-a-seal", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.campaign is None or args.stage_a_seal is None:
            parser.error("prepare requires --campaign and --stage-a-seal")
        prepare(args.plan.resolve(), args.campaign.resolve(), args.stage_a_seal.resolve())
    elif args.mode == "worker":
        if args.index is None:
            parser.error("worker requires --index")
        prepare_policy(args.plan.resolve(), args.index, args.smoke)
    else:
        def stop_on_term(signum, frame):
            raise InterruptedError("Stage-B supervisor received SIGTERM")
        signal.signal(signal.SIGTERM, stop_on_term)
        run(args.plan.resolve(), args.mode == "smoke")


if __name__ == "__main__":
    main()
