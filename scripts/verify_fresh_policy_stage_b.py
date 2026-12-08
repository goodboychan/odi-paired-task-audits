#!/usr/bin/env python3
"""Recompute complete Stage-B source/panel evidence without new trajectories."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import run_fresh_policy_stage_b as b


def arrays(path):
    with np.load(path, allow_pickle=False) as loaded:
        return {k: loaded[k] for k in loaded.files}


def verify(plan_path=b.DEFAULT_PLAN, root=None, runtime_parity=False):
    plan, config = b.read(plan_path), b.stage_a.protocol()
    root = Path(root) if root is not None else b.ROOT / plan["output"]
    if plan["source_hashes"] != b.sources() or plan["protocol_sha256"] != b.sha(b.stage_a.PROTOCOL):
        raise ValueError("source or protocol changed")
    cohort = b.cohort(b.ROOT / plan["campaign"])
    if cohort != plan["cohort"]:
        raise ValueError("cohort changed")
    manifest = b.read(root / "source_panel_manifest.json")
    expected = {f"seed{e['seed']}/result.json" for e in cohort}
    if set(manifest["policy_results"]) != expected or manifest["plan_sha256"] != b.sha(plan_path):
        raise ValueError("incomplete or changed source manifest")
    policies = []
    for entry in cohort:
        name = f"seed{entry['seed']}/result.json"
        result_path = root / name
        if b.sha(result_path) != manifest["policy_results"][name]:
            raise ValueError("policy result digest changed")
        r, directory = b.read(result_path), result_path.parent
        if (not r["passes"] or r["smoke"] or r["policy_index"] != entry["index"]
                or r["plan_sha256"] != b.sha(plan_path) or r["source_hashes"] != b.sources()
                or r["source_checkpoint_sha256"] != entry["checkpoint_sha256"]):
            raise ValueError("policy result identity mismatch")
        for path, digest in r["files"].items():
            if b.sha(directory / path) != digest:
                raise ValueError("panel/export evidence changed")
        panels = {role: arrays(directory / f"{role}.npz") for role in ("calibration", "fidelity")}
        for role, panel in panels.items():
            block = config["seed_blocks"][role]
            horizon = config["panels"]["states_per_episode"]
            episode = np.repeat(np.arange(block["count"]), horizon)
            seeds = block["base"] + config["seed_blocks"]["policy_index_stride"] * entry["index"] + episode
            for field, value in (("episode_seed", seeds), ("episode_id", episode),
                                 ("timestep", np.tile(np.arange(horizon), block["count"]))):
                if not np.array_equal(panel[field], value):
                    raise ValueError("registered episode/state order mismatch")
            if (panel["observation"].shape != (len(seeds), plan["export"]["obs_dim"])
                    or panel["action"].shape != (len(seeds), plan["export"]["action_dim"])
                    or panel["observation"].dtype != np.float32 or panel["action"].dtype != np.float32
                    or any(not np.isfinite(v).all() for v in panel.values())):
                raise ValueError("invalid panel arrays")
        selections = b.validate_panels(config, panels, entry["index"])
        for variant, indices in selections.items():
            selected = arrays(directory / f"calibration_{variant}.npz")
            if set(selected) != set(panels["calibration"]) | {"row_index"}:
                raise ValueError("variant schema differs")
            if not np.array_equal(selected["row_index"], indices) or any(
                    not np.array_equal(selected[k], v[indices]) for k, v in panels["calibration"].items()):
                raise ValueError("variant rows differ from fixed selector")
        obs = np.concatenate([p["observation"] for p in panels.values()])
        actions = np.concatenate([p["action"] for p in panels.values()])
        summary = b.read(directory / "export/sac_actor_onnx_export_summary.json")
        ref = arrays(directory / "export/sac_actor_reference_outputs.npz")
        if (not np.array_equal(arrays(directory / "export_panel.npz")["observation"], obs)
                or not np.array_equal(ref["observation"], obs)
                or not np.array_equal(ref["pi_sb3"], actions)
                or not np.array_equal(ref["pi_expected_onnx"], actions)
                or summary["source_model_hash"] != entry["checkpoint_sha256"]
                or summary["states_hash"] != b.sha(directory / "export_panel.npz")
                or summary["onnx_hash"] != r["onnx_sha256"]):
            raise ValueError("export reference/source contract differs")
        normal = b.read(directory / "export/normalization.json")
        scale = b.read(directory / "export/action_scale.json")
        if (normal["mode"] != "identity" or normal["input_dim"] != plan["export"]["obs_dim"]
                or not scale["tanh_in_graph"] or not scale["action_scaling_in_graph"] or scale["clip_in_graph"]):
            raise ValueError("normalization/action contract differs")
        onnx = directory / "export/sac_actor_tanh.onnx"
        if b.sha(onnx) != r["onnx_sha256"] or r["onnx_sha256"] in plan["development_inventory"]["sha256_tokens"]:
            raise ValueError("ONNX changed or reused development source")
        error = summary["onnxruntime_vs_expected"]["abs_error"]["max"]
        if runtime_parity:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = plan["environment"]["torch_threads"]
            session = ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])
            actual = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None]})[0] for row in obs])
            if actual.shape != actions.shape or not np.isfinite(actual).all():
                raise ValueError("invalid re-executed ONNX outputs")
            error = float(np.max(np.abs(actual - actions)))
        if not np.isfinite(error) or error > plan["export"]["max_abs_tolerance"]:
            raise ValueError("ONNX parity failed")
        policies.append({"seed": entry["seed"], "parity_states": len(obs), "onnx_max_abs_error": error,
                         "calibration_rows": len(panels["calibration"]["observation"]),
                         "fidelity_rows": len(panels["fidelity"]["observation"]),
                         "variant_count": len(selections), "variant_rows": {v: len(i) for v, i in selections.items()},
                         "observation_overlap": 0, "state_id_overlap": 0})
    if len({b.read(root / name)["onnx_sha256"] for name in expected}) != len(expected):
        raise ValueError("duplicate ONNX")
    return {"local_source_panel_gate_passed": True, "policies": policies,
            "source_panel_manifest_sha256": b.sha(root / "source_panel_manifest.json"),
            "onnx_runtime_reexecuted": runtime_parity,
            "calibration_collection_episodes": len(cohort) * config["seed_blocks"]["calibration"]["count"],
            "fidelity_collection_episodes": len(cohort) * config["seed_blocks"]["fidelity"]["count"],
            "stage_b_complete": False, "compilation_authorized": False,
            "next_gate": "Pin a disposable compile/optimization preflight and prospective compiler driver before compilation; no task outcomes authorized."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=b.DEFAULT_PLAN)
    parser.add_argument("--runtime-parity", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.plan, runtime_parity=args.runtime_parity)
    report.update(created_utc=datetime.now(UTC).isoformat(), verifier_sha256=b.sha(__file__))
    b.write_new(args.out, report)
    print({k: v for k, v in report.items() if k != "policies"})


if __name__ == "__main__":
    main()
