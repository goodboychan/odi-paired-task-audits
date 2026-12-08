#!/usr/bin/env python3
"""Export a deterministic SB3 SAC actor to ONNX for tanh-contract preflight."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from aep.gate0.policy_artifacts import (  # noqa: E402
    PolicyArtifactManifest,
    _write_json,
    sha256_file,
    sha256_json,
    validate_policy_bundle,
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _load_observations(path: Path, key: str, limit: int | None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as loaded:
        observations = np.asarray(loaded[key], dtype=np.float32)
    if observations.ndim != 2:
        raise ValueError(f"{path}:{key} must have shape [N, obs_dim]")
    if limit is not None:
        observations = observations[:limit]
    if observations.shape[0] <= 0:
        raise ValueError("selected observations are empty")
    return observations


def _summarize_abs_error(diff: np.ndarray) -> dict[str, float]:
    arr = np.abs(np.asarray(diff, dtype=np.float64)).reshape(-1)
    return {
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p99": float(np.quantile(arr, 0.99)),
    }


def _onnx_op_types(path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    ops: dict[str, int] = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    return {
        "op_types": sorted(ops),
        "op_counts": dict(sorted(ops.items())),
        "onnx_ir_version": int(model.ir_version),
        "opset_imports": {item.domain or "": int(item.version) for item in model.opset_import},
    }


def _run_onnxruntime_parity(
    *,
    onnx_path: Path,
    input_name: str,
    output_name: str,
    observations: np.ndarray,
    expected: np.ndarray,
) -> dict[str, Any]:
    if importlib.util.find_spec("onnxruntime") is None:
        return {"status": "skipped_missing_onnxruntime"}

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = []
    for obs in observations:
        result = session.run([output_name], {input_name: obs.reshape(1, -1).astype(np.float32)})
        outputs.append(np.asarray(result[0], dtype=np.float32).reshape(-1))
    actual = np.stack(outputs, axis=0)
    diff = actual - expected
    return {
        "status": "ok",
        "provider": session.get_providers(),
        "sample_count": int(observations.shape[0]),
        "abs_error": _summarize_abs_error(diff),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Saved SB3 SAC model zip.")
    parser.add_argument("--states-path", type=Path, required=True, help="NPZ observation panel.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy-id", default="mujoco_sac_tanh_actor")
    parser.add_argument("--input-key", default="observation")
    parser.add_argument("--input-name", default="observation")
    parser.add_argument("--output-name", default="action")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--onnx-ir-version", type=int, default=10)
    parser.add_argument("--parity-count", type=int, default=256)
    parser.add_argument(
        "--action-scale-mode",
        choices=("in_graph", "external"),
        default="in_graph",
        help="Whether ONNX output is env action or tanh-squashed [-1, 1] action.",
    )
    args = parser.parse_args()

    import torch
    from stable_baselines3 import SAC

    model = SAC.load(args.model_path, env=None)
    actor = model.policy.actor
    actor.eval()
    action_low = np.asarray(model.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(model.action_space.high, dtype=np.float32).reshape(-1)
    obs_dim = int(model.observation_space.shape[0])
    action_dim = int(action_low.shape[0])

    class DeterministicSACActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.latent_pi = actor.latent_pi
            self.mu = actor.mu
            self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32))
            self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32))

        def forward(self, observation: torch.Tensor) -> torch.Tensor:
            latent = self.latent_pi(observation)
            squashed = torch.tanh(self.mu(latent))
            if args.action_scale_mode == "external":
                return squashed
            return self.action_low + 0.5 * (squashed + 1.0) * (self.action_high - self.action_low)

    module = DeterministicSACActor().eval()
    observations = _load_observations(args.states_path, args.input_key, args.parity_count)
    if observations.shape[1] != obs_dim:
        raise ValueError(f"states obs_dim={observations.shape[1]} does not match model obs_dim={obs_dim}")

    sb3_actions = []
    torch_actions = []
    with torch.no_grad():
        for obs in observations:
            sb3_action, _state = model.predict(obs, deterministic=True)
            sb3_actions.append(np.asarray(sb3_action, dtype=np.float32).reshape(-1))
            tensor = torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32)
            torch_actions.append(module(tensor).cpu().numpy().reshape(-1))
    sb3_actions_arr = np.stack(sb3_actions, axis=0)
    torch_actions_arr = np.stack(torch_actions, axis=0).astype(np.float32)

    if args.action_scale_mode == "external":
        low = action_low.reshape(1, -1)
        high = action_high.reshape(1, -1)
        expected_for_onnx = 2.0 * ((sb3_actions_arr - low) / (high - low)) - 1.0
    else:
        expected_for_onnx = sb3_actions_arr
    torch_diff = torch_actions_arr - expected_for_onnx

    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / "sac_actor_tanh.onnx"
    dummy = torch.as_tensor(observations[0:1], dtype=torch.float32)
    torch.onnx.export(
        module,
        dummy,
        onnx_path,
        input_names=[args.input_name],
        output_names=[args.output_name],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )

    # Keep the IR version aligned with Hailo-friendly probe exports when possible.
    import onnx

    onnx_model = onnx.load(onnx_path)
    onnx_model.ir_version = int(args.onnx_ir_version)
    onnx.save(onnx_model, onnx_path)

    onnx_info = _onnx_op_types(onnx_path)
    ort_parity = _run_onnxruntime_parity(
        onnx_path=onnx_path,
        input_name=args.input_name,
        output_name=args.output_name,
        observations=observations,
        expected=expected_for_onnx.astype(np.float32),
    )

    normalization = {
        "type": "external",
        "mode": "identity",
        "input_key": args.input_name,
        "raw_input_key": "sim_state",
        "actor_input_key": args.input_name,
        "input_dim": obs_dim,
        "in_graph": False,
    }
    if args.action_scale_mode == "in_graph":
        action_scale = {
            "type": "sac_tanh_scaled_in_graph",
            "output_mode": "tanh_in_graph_action_scaled",
            "action_dim": action_dim,
            "bounds": [[float(lo), float(hi)] for lo, hi in zip(action_low, action_high)],
            "tanh_in_graph": True,
            "action_scaling_in_graph": True,
            "clip_in_graph": False,
            "measurement_output": "deterministic_env_action",
        }
    else:
        action_scale = {
            "type": "sac_tanh_external_scale",
            "output_mode": "tanh_squashed_external_action_scale",
            "action_dim": action_dim,
            "bounds": [[float(lo), float(hi)] for lo, hi in zip(action_low, action_high)],
            "tanh_in_graph": True,
            "action_scaling_in_graph": False,
            "clip_in_graph": False,
            "measurement_output": "deterministic_squashed_action_minus1_to_1",
        }
    normalization_path = args.output_dir / "normalization.json"
    action_scale_path = args.output_dir / "action_scale.json"
    _write_json(normalization_path, normalization)
    _write_json(action_scale_path, action_scale)

    manifest = PolicyArtifactManifest(
        schema_version=1,
        policy_id=args.policy_id,
        artifact_format="onnx_sac_tanh",
        artifact_path=onnx_path.name,
        artifact_hash=sha256_file(onnx_path),
        input_key=args.input_name,
        input_dim=obs_dim,
        action_dim=action_dim,
        normalization_path=normalization_path.name,
        normalization_hash=sha256_json(normalization),
        action_scale_path=action_scale_path.name,
        action_scale_hash=sha256_json(action_scale),
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    manifest_path = args.output_dir / "policy_manifest.json"
    _write_json(manifest_path, manifest.to_json_dict())
    validation = validate_policy_bundle(manifest_path)

    reference_path = args.output_dir / "sac_actor_reference_outputs.npz"
    np.savez(
        reference_path,
        observation=observations.astype(np.float32),
        pi_sb3=sb3_actions_arr.astype(np.float32),
        pi_torch_export_module=torch_actions_arr.astype(np.float32),
        pi_expected_onnx=expected_for_onnx.astype(np.float32),
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "policy_id": args.policy_id,
        "source_model_path": str(args.model_path),
        "source_model_hash": sha256_file(args.model_path),
        "states_path": str(args.states_path),
        "states_hash": sha256_file(args.states_path),
        "onnx_path": str(onnx_path),
        "onnx_hash": sha256_file(onnx_path),
        "policy_manifest_path": str(manifest_path),
        "normalization_path": str(normalization_path),
        "action_scale_path": str(action_scale_path),
        "reference_outputs_path": str(reference_path),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "action_scale_mode": args.action_scale_mode,
        "action_low": action_low.astype(float).tolist(),
        "action_high": action_high.astype(float).tolist(),
        "batch_size": 1,
        "opset": int(args.opset),
        "onnx_ir_version": int(args.onnx_ir_version),
        "onnx": onnx_info,
        "torch_wrapper_vs_expected": {
            "sample_count": int(observations.shape[0]),
            "abs_error": _summarize_abs_error(torch_diff),
        },
        "onnxruntime_vs_expected": ort_parity,
        "validation": validation,
        "compiler_preflight_status": "not_run",
        "compiler_preflight_note": (
            "Next step is backend-specific compiler/runtime preflight for the "
            "Tanh-containing ONNX contract."
        ),
    }
    summary_path = args.output_dir / "sac_actor_onnx_export_summary.json"
    _write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
