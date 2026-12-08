"""Build Gate 0 artifacts from backend action-output dumps."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aep.gate0.probe import (
    Gate0Config,
    _json_default,
    _parse_vector,
    validate_gate0_artifacts,
)


@dataclass(frozen=True)
class BackendOutputSpec:
    """Description of one backend action-output dump."""

    path: str
    backend_id: str
    precision: str
    compiler_version: str = "unknown"
    runtime_version: str = "unknown"
    model_hash: str = "unknown"
    repeat_id: int = 0
    valid_default: bool = True

    def validate(self) -> None:
        if not self.path:
            raise ValueError("BackendOutputSpec.path must not be empty")
        if not self.backend_id:
            raise ValueError("BackendOutputSpec.backend_id must not be empty")
        if not self.precision:
            raise ValueError("BackendOutputSpec.precision must not be empty")


@dataclass(frozen=True)
class Gate0BuildConfig:
    """Manifest and output configuration for Gate 0 artifact building."""

    output_dir: str = "runs/gate0_artifact_build"
    reference_backend_id: str = "fp32_onnx"
    env_id: str = "unknown_env"
    task: str = "unknown_task"
    policy_id: str = "unknown_policy"
    policy_hash: str = "unknown_policy_hash"
    normalization_hash: str = "unknown_normalization_hash"
    action_scale_hash: str = "unknown_action_scale_hash"
    seed_set: tuple[int, ...] = (0,)
    horizon_set: tuple[int, ...] = (1,)

    def validate(self) -> None:
        if not self.output_dir:
            raise ValueError("output_dir must not be empty")
        if not self.reference_backend_id:
            raise ValueError("reference_backend_id must not be empty")
        if not self.seed_set:
            raise ValueError("seed_set must not be empty")
        if not self.horizon_set:
            raise ValueError("horizon_set must not be empty")


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return proc.stdout.strip()


def _load_states_for_build(states_path: str | Path) -> dict[str, np.ndarray]:
    path = Path(states_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing states file: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        states = {key: loaded[key] for key in loaded.files}
    required = {
        "state_id",
        "episode_id",
        "t",
        "sim_state",
        "observation",
        "pi_fp32",
        "reward_fp32",
        "done_fp32",
        "initial_state_id",
    }
    missing = sorted(required.difference(states))
    if missing:
        raise ValueError(f"states.npz missing arrays: {missing}")
    if states["pi_fp32"].ndim != 2:
        raise ValueError("states.npz pi_fp32 must have shape (state_count, action_dim)")
    state_count = len(states["state_id"])
    for key in required:
        if len(states[key]) != state_count:
            raise ValueError(f"states.npz array {key} has inconsistent length")
    return states


def _vector_from_action_columns(row: pd.Series) -> list[float] | None:
    patterns = (
        re.compile(r"^action_?(\d+)$"),
        re.compile(r"^pi_backend_?(\d+)$"),
    )
    for pattern in patterns:
        columns = [
            column
            for column in row.index
            if isinstance(column, str)
            and pattern.match(column)
        ]
        if columns:
            columns = sorted(columns, key=lambda value: int(pattern.match(value).group(1)))
            return [float(row[column]) for column in columns]
    return None


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes"}:
            return True
        if lowered in {"0", "false", "no"}:
            return False
    return bool(value)


def _normalize_action_frame(frame: pd.DataFrame, spec: BackendOutputSpec) -> pd.DataFrame:
    if "state_id" not in frame.columns:
        raise ValueError(f"{spec.path} missing state_id column")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        if "pi_backend" in frame.columns:
            vector = _parse_vector(row["pi_backend"])
        else:
            action_values = _vector_from_action_columns(row)
            if action_values is None:
                raise ValueError(f"{spec.path} must include pi_backend or action_* columns")
            vector = np.asarray(action_values, dtype=float)
        rows.append(
            {
                "state_id": row["state_id"],
                "pi_backend": vector.tolist(),
                "valid": _parse_bool(row["valid"]) if "valid" in frame.columns else spec.valid_default,
                "repeat_id": int(row["repeat_id"]) if "repeat_id" in frame.columns else spec.repeat_id,
            }
        )
    return pd.DataFrame(rows)


def load_backend_action_dump(spec: BackendOutputSpec) -> pd.DataFrame:
    """Load one backend action dump as columns state_id/pi_backend/valid/repeat_id."""

    spec.validate()
    path = Path(spec.path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as loaded:
            if "state_id" not in loaded.files:
                raise ValueError(f"{path} missing state_id array")
            action_key = "pi_backend" if "pi_backend" in loaded.files else "actions"
            if action_key not in loaded.files:
                raise ValueError(f"{path} missing pi_backend or actions array")
            frame = pd.DataFrame(
                {
                    "state_id": loaded["state_id"],
                    "pi_backend": [row.tolist() for row in np.asarray(loaded[action_key], dtype=float)],
                    "valid": loaded["valid"] if "valid" in loaded.files else spec.valid_default,
                    "repeat_id": loaded["repeat_id"] if "repeat_id" in loaded.files else spec.repeat_id,
                }
            )
    elif suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        frame = pd.DataFrame(records)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        frame = pd.DataFrame(loaded["records"] if isinstance(loaded, dict) and "records" in loaded else loaded)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported backend action dump format: {path}")
    normalized = _normalize_action_frame(frame, spec)
    if normalized.empty:
        raise ValueError(f"{path} did not contain any backend actions")
    return normalized


def build_backend_errors_table(
    states: dict[str, np.ndarray],
    backend_specs: list[BackendOutputSpec],
) -> pd.DataFrame:
    """Build the schema-normalized backend_errors table."""

    if not backend_specs:
        raise ValueError("At least one backend output spec is required")
    state_ids = np.asarray(states["state_id"]).tolist()
    pi_fp32 = np.asarray(states["pi_fp32"], dtype=float)
    action_dim = pi_fp32.shape[1]
    fp32_by_state = {state_id: pi_fp32[idx] for idx, state_id in enumerate(state_ids)}

    rows: list[dict[str, Any]] = []
    seen_backends: set[str] = set()
    for spec in backend_specs:
        spec.validate()
        seen_backends.add(spec.backend_id)
        frame = load_backend_action_dump(spec)
        for _, row in frame.iterrows():
            state_id = row["state_id"]
            if state_id not in fp32_by_state:
                raise ValueError(f"{spec.path} contains unknown state_id {state_id!r}")
            pi_backend = _parse_vector(row["pi_backend"])
            if pi_backend.shape != (action_dim,):
                raise ValueError(
                    f"{spec.path} state_id {state_id!r} action shape {pi_backend.shape} "
                    f"does not match FP32 shape {(action_dim,)}"
                )
            e_backend = pi_backend - fp32_by_state[state_id]
            rows.append(
                {
                    "state_id": state_id,
                    "backend_id": spec.backend_id,
                    "precision": spec.precision,
                    "pi_backend": pi_backend.tolist(),
                    "e_backend": e_backend.tolist(),
                    "valid": bool(row["valid"]),
                    "repeat_id": int(row["repeat_id"]),
                    "compiler_version": spec.compiler_version,
                    "runtime_version": spec.runtime_version,
                    "model_hash": spec.model_hash,
                }
            )
    if len(seen_backends) < 2:
        raise ValueError("At least two distinct backend_id values are required")
    return pd.DataFrame(rows)


def write_gate0_artifacts(
    states_path: str | Path,
    backend_specs: list[BackendOutputSpec],
    build_config: Gate0BuildConfig | None = None,
) -> dict[str, Any]:
    """Write manifest.json, states.npz, and backend_errors.parquet for Gate 0."""

    cfg = build_config or Gate0BuildConfig()
    cfg.validate()
    states = _load_states_for_build(states_path)
    backend_errors = build_backend_errors_table(states, backend_specs)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(states_path, output_dir / "states.npz")
    backend_errors.to_parquet(output_dir / "backend_errors.parquet", index=False)

    backend_ids = [cfg.reference_backend_id] + sorted(
        {spec.backend_id for spec in backend_specs}
    )
    manifest = {
        "run_id": output_dir.name,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "env_id": cfg.env_id,
        "task": cfg.task,
        "policy_id": cfg.policy_id,
        "policy_hash": cfg.policy_hash,
        "normalization_hash": cfg.normalization_hash,
        "action_scale_hash": cfg.action_scale_hash,
        "backend_ids": backend_ids,
        "seed_set": list(cfg.seed_set),
        "horizon_set": list(cfg.horizon_set),
    }
    output_dir.joinpath("manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    metadata = validate_gate0_artifacts(output_dir)
    metadata.update(
        {
            "output_dir": str(output_dir),
            "manifest": manifest,
            "backend_error_rows": int(len(backend_errors)),
            "config": asdict(cfg),
        }
    )
    return metadata


def create_synthetic_backend_action_dumps(
    output_dir: str | Path,
    gate_config: Gate0Config | None = None,
) -> dict[str, Any]:
    """Create raw backend action dumps that require builder conversion."""

    cfg = gate_config or Gate0Config()
    cfg.validate()
    output = Path(output_dir)
    raw_dir = output / "raw_backend_outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.synthetic_seed)
    state_count = cfg.synthetic_state_count
    action_dim = cfg.synthetic_action_dim
    state_ids = np.arange(state_count, dtype=np.int64)
    pi_fp32 = rng.normal(scale=0.2, size=(state_count, action_dim)).astype(float)
    observations = rng.normal(size=(state_count, 5)).astype(float)
    sim_state = rng.normal(size=(state_count, 6)).astype(float)
    scales = rng.uniform(0.002, 0.01, size=state_count)
    phase = np.linspace(0.0, 2.0 * np.pi, state_count, endpoint=False)
    basis = np.eye(action_dim, dtype=float)
    directions = [
        np.broadcast_to(basis[0], (state_count, action_dim)),
        np.cos(phase)[:, None] * basis[1][None, :]
        + 0.2 * np.sin(phase)[:, None] * basis[0][None, :],
        np.broadcast_to(-0.8 * basis[0] + 0.6 * basis[2 % action_dim], (state_count, action_dim)),
    ]
    for idx in range(3, len(cfg.candidate_backend_ids)):
        direction = np.roll(basis[idx % action_dim], idx)
        directions.append(np.broadcast_to(direction, (state_count, action_dim)))

    states_path = output / "states.npz"
    np.savez(
        states_path,
        state_id=state_ids,
        episode_id=np.zeros(state_count, dtype=np.int64),
        t=np.arange(state_count, dtype=np.int64),
        sim_state=sim_state,
        observation=observations,
        pi_fp32=pi_fp32,
        reward_fp32=np.zeros(state_count, dtype=float),
        done_fp32=np.zeros(state_count, dtype=bool),
        initial_state_id=state_ids,
    )

    specs: list[BackendOutputSpec] = []
    for backend_idx, backend_id in enumerate(cfg.candidate_backend_ids):
        raw_path = raw_dir / f"{backend_id}.jsonl"
        direction = directions[backend_idx]
        with raw_path.open("w", encoding="utf-8") as handle:
            for repeat_id in range(cfg.synthetic_repeat_count):
                jitter = rng.normal(scale=1.0e-7, size=(state_count, action_dim))
                pi_backend = pi_fp32 + scales[:, None] * direction + jitter
                for row_idx, state_id in enumerate(state_ids):
                    record = {
                        "state_id": int(state_id),
                        "pi_backend": pi_backend[row_idx].tolist(),
                        "valid": True,
                        "repeat_id": int(repeat_id),
                    }
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
        specs.append(
            BackendOutputSpec(
                path=str(raw_path),
                backend_id=backend_id,
                precision="int8",
                compiler_version="synthetic",
                runtime_version="synthetic",
                model_hash=f"synthetic-{backend_id}",
            )
        )
    return {
        "states_path": str(states_path),
        "backend_specs": specs,
        "raw_dir": str(raw_dir),
    }
