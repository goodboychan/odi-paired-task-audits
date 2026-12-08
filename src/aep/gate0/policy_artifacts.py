"""Policy artifact bundle and FP32 reference-output helpers for Gate 0."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aep.gate0.runners import (
    NumpyLinearPolicy,
    load_numpy_linear_policy,
    save_numpy_linear_policy,
    write_numpy_backend_action_dump,
)


@dataclass(frozen=True)
class PolicyArtifactManifest:
    """Portable policy artifact descriptor shared by reference and backend runs."""

    schema_version: int
    policy_id: str
    artifact_format: str
    artifact_path: str
    artifact_hash: str
    input_key: str
    input_dim: int
    action_dim: int
    normalization_path: str
    normalization_hash: str
    action_scale_path: str
    action_scale_hash: str
    created_utc: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyArtifactManifest":
        return cls(
            schema_version=int(data["schema_version"]),
            policy_id=str(data["policy_id"]),
            artifact_format=str(data["artifact_format"]),
            artifact_path=str(data["artifact_path"]),
            artifact_hash=str(data["artifact_hash"]),
            input_key=str(data["input_key"]),
            input_dim=int(data["input_dim"]),
            action_dim=int(data["action_dim"]),
            normalization_path=str(data["normalization_path"]),
            normalization_hash=str(data["normalization_hash"]),
            action_scale_path=str(data["action_scale_path"]),
            action_scale_hash=str(data["action_scale_hash"]),
            created_utc=str(data["created_utc"]),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_json_or_default(path: str | Path | None, default: dict[str, Any]) -> dict[str, Any]:
    if path is None:
        return dict(default)
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return loaded


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _resolve_manifest_path(manifest_path: str | Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(manifest_path).parent / path


def write_numpy_policy_bundle(
    policy_path: str | Path,
    output_dir: str | Path,
    *,
    normalization_path: str | Path | None = None,
    action_scale_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write a relocatable policy bundle manifest for a NumPy linear actor."""

    policy = load_numpy_linear_policy(policy_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    bundle_policy_path = output / "policy.numpy_linear.json"
    save_numpy_linear_policy(policy, bundle_policy_path)

    normalization = _load_json_or_default(
        normalization_path,
        {
            "type": "identity",
            "input_key": policy.input_key,
            "input_dim": policy.input_dim,
        },
    )
    action_scale = _load_json_or_default(
        action_scale_path,
        {
            "type": "identity",
            "action_dim": policy.action_dim,
        },
    )
    normalization_output = output / "normalization.json"
    action_scale_output = output / "action_scale.json"
    _write_json(normalization_output, normalization)
    _write_json(action_scale_output, action_scale)

    manifest = PolicyArtifactManifest(
        schema_version=1,
        policy_id=policy.policy_id,
        artifact_format="numpy_linear_json",
        artifact_path=bundle_policy_path.name,
        artifact_hash=sha256_file(bundle_policy_path),
        input_key=policy.input_key,
        input_dim=policy.input_dim,
        action_dim=policy.action_dim,
        normalization_path=normalization_output.name,
        normalization_hash=sha256_json(normalization),
        action_scale_path=action_scale_output.name,
        action_scale_hash=sha256_json(action_scale),
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    manifest_path = output / "policy_manifest.json"
    _write_json(manifest_path, manifest.to_json_dict())
    return {
        "manifest_path": str(manifest_path),
        "policy_path": str(bundle_policy_path),
        "normalization_path": str(normalization_output),
        "action_scale_path": str(action_scale_output),
        "manifest": manifest.to_json_dict(),
    }


def load_policy_manifest(path: str | Path) -> PolicyArtifactManifest:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected policy manifest object in {path}")
    manifest = PolicyArtifactManifest.from_dict(loaded)
    if manifest.schema_version != 1:
        raise ValueError(f"Unsupported policy manifest schema_version: {manifest.schema_version}")
    return manifest


def validate_policy_bundle(manifest_path: str | Path) -> dict[str, Any]:
    """Validate manifest-referenced files and hashes."""

    manifest = load_policy_manifest(manifest_path)
    policy_path = _resolve_manifest_path(manifest_path, manifest.artifact_path)
    normalization_path = _resolve_manifest_path(manifest_path, manifest.normalization_path)
    action_scale_path = _resolve_manifest_path(manifest_path, manifest.action_scale_path)
    if not policy_path.exists():
        raise FileNotFoundError(f"Missing policy artifact: {policy_path}")
    if not normalization_path.exists():
        raise FileNotFoundError(f"Missing normalization artifact: {normalization_path}")
    if not action_scale_path.exists():
        raise FileNotFoundError(f"Missing action-scale artifact: {action_scale_path}")
    if sha256_file(policy_path) != manifest.artifact_hash:
        raise ValueError("Policy artifact hash mismatch")
    with normalization_path.open("r", encoding="utf-8") as handle:
        normalization = json.load(handle)
    with action_scale_path.open("r", encoding="utf-8") as handle:
        action_scale = json.load(handle)
    if sha256_json(normalization) != manifest.normalization_hash:
        raise ValueError("Normalization hash mismatch")
    if sha256_json(action_scale) != manifest.action_scale_hash:
        raise ValueError("Action-scale hash mismatch")
    return {
        "manifest_path": str(manifest_path),
        "policy_path": str(policy_path),
        "normalization_path": str(normalization_path),
        "action_scale_path": str(action_scale_path),
        "policy_id": manifest.policy_id,
        "artifact_hash": manifest.artifact_hash,
        "normalization_hash": manifest.normalization_hash,
        "action_scale_hash": manifest.action_scale_hash,
    }


def _load_npz_arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def write_reference_outputs_from_bundle(
    states_path: str | Path,
    manifest_path: str | Path,
    raw_output_path: str | Path,
    *,
    reference_states_path: str | Path | None = None,
    repeat_id: int = 0,
    output_format: str | None = None,
) -> dict[str, Any]:
    """Compute FP32 reference actions and write raw dump plus states with pi_fp32."""

    validation = validate_policy_bundle(manifest_path)
    manifest = load_policy_manifest(manifest_path)
    if manifest.artifact_format != "numpy_linear_json":
        raise ValueError(f"Unsupported reference artifact format: {manifest.artifact_format}")
    policy_path = _resolve_manifest_path(manifest_path, manifest.artifact_path)
    policy = load_numpy_linear_policy(policy_path)

    raw_info = write_numpy_backend_action_dump(
        states_path,
        policy_path,
        raw_output_path,
        repeat_id=repeat_id,
        output_format=output_format,
    )
    states = _load_npz_arrays(states_path)
    if "state_id" not in states:
        raise ValueError("states.npz missing state_id")
    if manifest.input_key not in states:
        raise ValueError(f"states.npz missing input key {manifest.input_key!r}")
    state_count = len(states["state_id"])
    observations = np.asarray(states[manifest.input_key], dtype=float)
    pi_fp32 = policy.predict(observations)

    reference_states = dict(states)
    reference_states["episode_id"] = reference_states.get(
        "episode_id",
        np.zeros(state_count, dtype=np.int64),
    )
    reference_states["t"] = reference_states.get(
        "t",
        np.arange(state_count, dtype=np.int64),
    )
    reference_states["sim_state"] = reference_states.get(
        "sim_state",
        observations.astype(float),
    )
    reference_states["observation"] = reference_states.get(
        "observation",
        observations.astype(float),
    )
    reference_states["pi_fp32"] = pi_fp32.astype(float)
    reference_states["reward_fp32"] = reference_states.get(
        "reward_fp32",
        np.zeros(state_count, dtype=float),
    )
    reference_states["done_fp32"] = reference_states.get(
        "done_fp32",
        np.zeros(state_count, dtype=bool),
    )
    reference_states["initial_state_id"] = reference_states.get(
        "initial_state_id",
        np.asarray(states["state_id"]),
    )
    output_states = (
        Path(reference_states_path)
        if reference_states_path is not None
        else Path(raw_output_path).with_name("states_with_reference.npz")
    )
    output_states.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_states, **reference_states)

    return {
        "policy_id": manifest.policy_id,
        "policy_manifest_path": str(manifest_path),
        "policy_artifact_hash": manifest.artifact_hash,
        "normalization_hash": manifest.normalization_hash,
        "action_scale_hash": manifest.action_scale_hash,
        "raw_output": raw_info,
        "reference_states_path": str(output_states),
        "state_count": int(state_count),
        "action_dim": int(pi_fp32.shape[1]),
        "validation": validation,
    }


def create_synthetic_policy_reference_fixture(
    output_dir: str | Path,
    *,
    state_count: int = 16,
    input_dim: int = 5,
    action_dim: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Create a synthetic policy bundle and FP32 reference outputs."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    policy = NumpyLinearPolicy(
        policy_id="synthetic_reference_actor",
        weight=rng.normal(scale=0.05, size=(action_dim, input_dim)),
        bias=rng.normal(scale=0.02, size=action_dim),
    )
    source_policy_path = output / "source_policy.json"
    save_numpy_linear_policy(policy, source_policy_path)
    state_ids = np.arange(state_count, dtype=np.int64)
    observations = rng.normal(size=(state_count, input_dim)).astype(float)
    source_states_path = output / "source_states.npz"
    np.savez(
        source_states_path,
        state_id=state_ids,
        episode_id=np.zeros(state_count, dtype=np.int64),
        t=np.arange(state_count, dtype=np.int64),
        sim_state=observations,
        observation=observations,
        reward_fp32=np.zeros(state_count, dtype=float),
        done_fp32=np.zeros(state_count, dtype=bool),
        initial_state_id=state_ids,
    )
    bundle = write_numpy_policy_bundle(source_policy_path, output / "policy_bundle")
    reference = write_reference_outputs_from_bundle(
        source_states_path,
        bundle["manifest_path"],
        output / "fp32_reference.jsonl",
        reference_states_path=output / "states_with_reference.npz",
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_policy_path": str(source_policy_path),
        "source_states_path": str(source_states_path),
        "bundle": bundle,
        "reference": reference,
    }
    _write_json(output / "policy_reference_summary.json", summary)
    shutil.copyfile(bundle["manifest_path"], output / "policy_manifest.json")
    return summary
