"""Gate 0 backend error-field schema validation and cosine summaries."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_MANIFEST_FIELDS = {
    "run_id",
    "git_commit",
    "created_utc",
    "env_id",
    "task",
    "policy_id",
    "policy_hash",
    "normalization_hash",
    "action_scale_hash",
    "backend_ids",
    "seed_set",
    "horizon_set",
}

REQUIRED_STATE_FIELDS = {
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

REQUIRED_BACKEND_COLUMNS = {
    "state_id",
    "backend_id",
    "precision",
    "pi_backend",
    "e_backend",
    "valid",
    "repeat_id",
    "compiler_version",
    "runtime_version",
    "model_hash",
}


@dataclass(frozen=True)
class Gate0Config:
    """Configuration for backend error-field cosine gate analysis."""

    output_dir: str = "runs/gate0_error_field_probe"
    reference_backend_id: str = "fp32_onnx"
    candidate_backend_ids: tuple[str, ...] = (
        "tensorrt_int8",
        "edgetpu_int8",
        "hailo_int8",
    )
    max_excluded_fraction: float = 0.5
    go_median_cosine_lt: float = 0.7
    go_fraction_cosine_lt_0p3: float = 0.25
    strong_go_median_cosine_lt: float = 0.4
    norm_floor: float = 0.0
    repeatability_quantile: float = 0.95
    quantization_lsb_norm_floor: dict[str, float] = field(default_factory=dict)
    synthetic_state_count: int = 96
    synthetic_action_dim: int = 3
    synthetic_seed: int = 0
    synthetic_repeat_count: int = 2

    def validate(self) -> None:
        if len(self.candidate_backend_ids) < 2:
            raise ValueError("candidate_backend_ids must contain at least two backends")
        if len(set(self.candidate_backend_ids)) != len(self.candidate_backend_ids):
            raise ValueError("candidate_backend_ids must be unique")
        if not (0.0 <= self.max_excluded_fraction <= 1.0):
            raise ValueError("max_excluded_fraction must be in [0, 1]")
        if not (0.0 <= self.go_fraction_cosine_lt_0p3 <= 1.0):
            raise ValueError("go_fraction_cosine_lt_0p3 must be in [0, 1]")
        if self.norm_floor < 0.0:
            raise ValueError("norm_floor must be non-negative")
        for backend_id, floor in self.quantization_lsb_norm_floor.items():
            if floor < 0.0:
                raise ValueError(
                    f"quantization_lsb_norm_floor[{backend_id!r}] must be non-negative"
                )
        if not (0.0 < self.repeatability_quantile <= 1.0):
            raise ValueError("repeatability_quantile must be in (0, 1]")
        if self.synthetic_state_count <= 0:
            raise ValueError("synthetic_state_count must be positive")
        if self.synthetic_action_dim <= 1:
            raise ValueError("synthetic_action_dim must be at least 2")
        if self.synthetic_repeat_count <= 0:
            raise ValueError("synthetic_repeat_count must be positive")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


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


def _parse_vector(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(float)
    if isinstance(value, list) or isinstance(value, tuple):
        return np.asarray(value, dtype=float)
    if isinstance(value, str):
        return np.asarray(json.loads(value), dtype=float)
    raise TypeError(f"Cannot parse vector value of type {type(value).__name__}")


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    missing = sorted(REQUIRED_MANIFEST_FIELDS.difference(manifest))
    if missing:
        raise ValueError(f"manifest.json missing fields: {missing}")
    return manifest


def _load_states(run_dir: Path) -> dict[str, np.ndarray]:
    states_path = run_dir / "states.npz"
    if not states_path.exists():
        raise FileNotFoundError(f"Missing {states_path}")
    with np.load(states_path, allow_pickle=False) as loaded:
        states = {key: loaded[key] for key in loaded.files}
    missing = sorted(REQUIRED_STATE_FIELDS.difference(states))
    if missing:
        raise ValueError(f"states.npz missing arrays: {missing}")
    state_count = len(states["state_id"])
    for key in REQUIRED_STATE_FIELDS:
        if len(states[key]) != state_count:
            raise ValueError(f"states.npz array {key} has inconsistent length")
    return states


def _load_backend_errors(run_dir: Path) -> pd.DataFrame:
    errors_path = run_dir / "backend_errors.parquet"
    if not errors_path.exists():
        raise FileNotFoundError(f"Missing {errors_path}")
    frame = pd.read_parquet(errors_path)
    missing = sorted(REQUIRED_BACKEND_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"backend_errors.parquet missing columns: {missing}")
    if frame.empty:
        raise ValueError("backend_errors.parquet must not be empty")
    return frame


def _validate_vectors(frame: pd.DataFrame) -> int:
    dims = set()
    for column in ["pi_backend", "e_backend"]:
        for value in frame[column]:
            vector = _parse_vector(value)
            if vector.ndim != 1:
                raise ValueError(f"{column} values must be 1D vectors")
            dims.add(int(vector.shape[0]))
    if len(dims) != 1:
        raise ValueError(f"backend vectors have inconsistent dimensions: {sorted(dims)}")
    return dims.pop()


def validate_gate0_artifacts(run_dir: str | Path) -> dict[str, Any]:
    """Validate Gate 0 artifacts and return basic metadata."""

    path = Path(run_dir)
    manifest = _load_manifest(path)
    states = _load_states(path)
    errors = _load_backend_errors(path)
    action_dim = _validate_vectors(errors)

    state_ids = set(np.asarray(states["state_id"]).tolist())
    error_state_ids = set(errors["state_id"].tolist())
    unknown_ids = sorted(error_state_ids.difference(state_ids))
    if unknown_ids:
        raise ValueError(f"backend_errors.parquet contains unknown state_id values: {unknown_ids[:5]}")

    backend_ids = set(str(backend_id) for backend_id in manifest["backend_ids"])
    observed_backend_ids = set(str(backend_id) for backend_id in errors["backend_id"].unique())
    unknown_backend_ids = sorted(observed_backend_ids.difference(backend_ids))
    if unknown_backend_ids:
        raise ValueError(f"backend_errors.parquet contains backend_ids not in manifest: {unknown_backend_ids}")

    if errors["valid"].isna().any():
        raise ValueError("backend_errors.parquet valid column contains null values")

    return {
        "run_dir": str(path),
        "run_id": manifest["run_id"],
        "state_count": len(state_ids),
        "backend_ids": sorted(observed_backend_ids),
        "action_dim": action_dim,
        "row_count": int(len(errors)),
    }


def _estimate_repeatability_floors(frame: pd.DataFrame, config: Gate0Config) -> dict[str, float]:
    floors: dict[str, float] = {}
    valid = frame[frame["valid"].astype(bool)].copy()
    for backend_id, backend_frame in valid.groupby("backend_id"):
        deviations: list[float] = []
        for _, state_frame in backend_frame.groupby("state_id"):
            if len(state_frame) <= 1:
                continue
            vectors = np.stack([_parse_vector(value) for value in state_frame["e_backend"]])
            reference = vectors[0]
            deviations.extend(float(np.linalg.norm(vector - reference)) for vector in vectors[1:])
        if deviations:
            floor = float(np.quantile(np.asarray(deviations, dtype=float), config.repeatability_quantile))
        else:
            floor = config.norm_floor
        floors[str(backend_id)] = max(float(floor), config.norm_floor)
    return floors


def _effective_norm_floors(
    repeatability_floors: dict[str, float],
    config: Gate0Config,
) -> dict[str, float]:
    backend_ids = set(repeatability_floors).union(config.quantization_lsb_norm_floor)
    return {
        backend_id: max(
            float(config.norm_floor),
            float(repeatability_floors.get(backend_id, config.norm_floor)),
            float(config.quantization_lsb_norm_floor.get(backend_id, 0.0)),
        )
        for backend_id in sorted(backend_ids)
    }


def _collapse_backend_errors(frame: pd.DataFrame) -> dict[str, dict[Any, np.ndarray]]:
    valid = frame[frame["valid"].astype(bool)].copy()
    collapsed: dict[str, dict[Any, np.ndarray]] = {}
    for backend_id, backend_frame in valid.groupby("backend_id"):
        backend_values: dict[Any, np.ndarray] = {}
        for state_id, state_frame in backend_frame.groupby("state_id"):
            vectors = np.stack([_parse_vector(value) for value in state_frame["e_backend"]])
            backend_values[state_id] = np.mean(vectors, axis=0)
        collapsed[str(backend_id)] = backend_values
    return collapsed


def _pair_decision(
    median_cosine: float | None,
    q25: float | None,
    q75: float | None,
    frac_cos_lt_0_3: float | None,
    excluded_fraction: float,
    config: Gate0Config,
) -> str:
    if median_cosine is None or frac_cos_lt_0_3 is None or q25 is None or q75 is None:
        return "insufficient_filtered"
    if excluded_fraction > config.max_excluded_fraction:
        return "insufficient_filtered"
    if median_cosine < config.strong_go_median_cosine_lt or (q25 <= 0.0 <= q75):
        return "strong_go"
    if (
        median_cosine < config.go_median_cosine_lt
        or frac_cos_lt_0_3 >= config.go_fraction_cosine_lt_0p3
    ):
        return "go"
    return "no_go"


def _summarize_pair(
    backend_a: str,
    backend_b: str,
    errors_by_backend: dict[str, dict[Any, np.ndarray]],
    repeatability_floors: dict[str, float],
    effective_floors: dict[str, float],
    state_ids: list[Any],
    config: Gate0Config,
) -> dict[str, Any]:
    cosines: list[float] = []
    norm_ratios: list[float] = []
    excluded = 0
    compared = 0
    common_state_ids = [
        state_id
        for state_id in state_ids
        if state_id in errors_by_backend.get(backend_a, {})
        and state_id in errors_by_backend.get(backend_b, {})
    ]
    for state_id in common_state_ids:
        err_a = errors_by_backend[backend_a][state_id]
        err_b = errors_by_backend[backend_b][state_id]
        norm_a = float(np.linalg.norm(err_a))
        norm_b = float(np.linalg.norm(err_b))
        compared += 1
        if (
            norm_a <= effective_floors.get(backend_a, 0.0)
            and norm_b <= effective_floors.get(backend_b, 0.0)
        ):
            excluded += 1
            continue
        if norm_a == 0.0 or norm_b == 0.0:
            excluded += 1
            continue
        cosines.append(float(np.dot(err_a, err_b) / (norm_a * norm_b)))
        norm_ratios.append(float(norm_a / norm_b))

    filtered_n = len(cosines)
    excluded_fraction = float(excluded / compared) if compared else 1.0
    if filtered_n:
        cosine_arr = np.asarray(cosines, dtype=float)
        ratio_arr = np.asarray(norm_ratios, dtype=float)
        median_cosine = float(np.median(cosine_arr))
        q25 = float(np.quantile(cosine_arr, 0.25))
        q75 = float(np.quantile(cosine_arr, 0.75))
        frac_cos_lt_0_3 = float(np.mean(cosine_arr < 0.3))
        median_norm_ratio = float(np.median(ratio_arr))
    else:
        median_cosine = None
        q25 = None
        q75 = None
        frac_cos_lt_0_3 = None
        median_norm_ratio = None

    decision = _pair_decision(
        median_cosine,
        q25,
        q75,
        frac_cos_lt_0_3,
        excluded_fraction,
        config,
    )
    return {
        "backend_pair": [backend_a, backend_b],
        "common_state_n": compared,
        "filtered_n": filtered_n,
        "excluded_fraction": excluded_fraction,
        "repeatability_floor": {
            backend_a: repeatability_floors.get(backend_a, 0.0),
            backend_b: repeatability_floors.get(backend_b, 0.0),
        },
        "quantization_lsb_norm_floor": {
            backend_a: config.quantization_lsb_norm_floor.get(backend_a, 0.0),
            backend_b: config.quantization_lsb_norm_floor.get(backend_b, 0.0),
        },
        "effective_floor": {
            backend_a: effective_floors.get(backend_a, 0.0),
            backend_b: effective_floors.get(backend_b, 0.0),
        },
        "median_cosine": median_cosine,
        "iqr_cosine": [q25, q75],
        "frac_cos_lt_0_3": frac_cos_lt_0_3,
        "median_norm_ratio": median_norm_ratio,
        "decision": decision,
    }


def _overall_decision(pair_summaries: list[dict[str, Any]]) -> str:
    decisions = [summary["decision"] for summary in pair_summaries]
    if "strong_go" in decisions:
        return "strong_go"
    if "go" in decisions:
        return "go"
    if decisions and all(decision == "insufficient_filtered" for decision in decisions):
        return "insufficient_filtered"
    return "no_go"


def _write_analysis_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Gate 0 Error-Field Probe",
        "",
        f"- run_id: `{summary['run_id']}`",
        f"- state_count: {summary['state_count']}",
        f"- action_dim: {summary['action_dim']}",
        f"- overall_decision: {summary['overall_decision']}",
        f"- schema_only: {summary['schema_only']}",
        "",
        "## Backend Pairs",
        "",
    ]
    for pair in summary["pairs"]:
        q25, q75 = pair["iqr_cosine"]
        lines.extend(
            [
                f"### {pair['backend_pair'][0]} vs {pair['backend_pair'][1]}",
                "",
                f"- decision: {pair['decision']}",
                f"- filtered_n: {pair['filtered_n']}",
                f"- excluded_fraction: {pair['excluded_fraction']:.6f}",
                f"- effective_floor: {pair['effective_floor']}",
                f"- median_cosine: {pair['median_cosine']}",
                f"- iqr_cosine: [{q25}, {q75}]",
                f"- frac_cos_lt_0_3: {pair['frac_cos_lt_0_3']}",
                f"- median_norm_ratio: {pair['median_norm_ratio']}",
                "",
            ]
        )
    output_dir.joinpath("analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_gate0_probe(
    input_dir: str | Path,
    config: Gate0Config | None = None,
    *,
    schema_only: bool = False,
) -> dict[str, Any]:
    """Validate Gate 0 artifacts, compute pairwise cosine summaries, and write outputs."""

    cfg = config or Gate0Config()
    cfg.validate()
    run_dir = Path(input_dir)
    metadata = validate_gate0_artifacts(run_dir)
    manifest = _load_manifest(run_dir)
    states = _load_states(run_dir)
    backend_errors = _load_backend_errors(run_dir)
    repeatability_floors = _estimate_repeatability_floors(backend_errors, cfg)
    effective_floors = _effective_norm_floors(repeatability_floors, cfg)
    collapsed = _collapse_backend_errors(backend_errors)
    state_ids = list(np.asarray(states["state_id"]).tolist())

    missing_candidates = [
        backend_id
        for backend_id in cfg.candidate_backend_ids
        if backend_id not in collapsed
    ]
    if missing_candidates:
        raise ValueError(f"Missing candidate backend outputs: {missing_candidates}")

    pair_summaries = [
        _summarize_pair(
            backend_a,
            backend_b,
            collapsed,
            repeatability_floors,
            effective_floors,
            state_ids,
            cfg,
        )
        for backend_a, backend_b in combinations(cfg.candidate_backend_ids, 2)
    ]
    summary = {
        "run_id": manifest["run_id"],
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(run_dir),
        "schema_only": schema_only,
        "state_count": metadata["state_count"],
        "row_count": metadata["row_count"],
        "backend_ids": metadata["backend_ids"],
        "candidate_backend_ids": list(cfg.candidate_backend_ids),
        "reference_backend_id": cfg.reference_backend_id,
        "action_dim": metadata["action_dim"],
        "repeatability_floor": repeatability_floors,
        "quantization_lsb_norm_floor": {
            backend_id: float(floor)
            for backend_id, floor in cfg.quantization_lsb_norm_floor.items()
        },
        "effective_floor": effective_floors,
        "pairs": pair_summaries,
        "overall_decision": _overall_decision(pair_summaries),
        "config": asdict(cfg),
    }
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.joinpath("gate0_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _write_analysis_summary(output_dir, summary)
    return {
        "summary": summary,
        "output_dir": str(output_dir),
    }


def create_synthetic_gate0_fixture(
    output_dir: str | Path,
    config: Gate0Config | None = None,
) -> dict[str, Any]:
    """Create a deterministic schema-valid Gate 0 fixture with directional diversity."""

    cfg = config or Gate0Config()
    cfg.validate()
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.synthetic_seed)
    state_count = cfg.synthetic_state_count
    action_dim = cfg.synthetic_action_dim
    state_ids = np.arange(state_count, dtype=np.int64)
    observations = rng.normal(size=(state_count, 5)).astype(float)
    pi_fp32 = rng.normal(scale=0.2, size=(state_count, action_dim)).astype(float)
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
    error_fields = {
        backend_id: scales[:, None] * directions[idx]
        for idx, backend_id in enumerate(cfg.candidate_backend_ids)
    }

    np.savez(
        path / "states.npz",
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

    manifest = {
        "run_id": path.name,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "env_id": "synthetic_gate0",
        "task": "schema_smoke",
        "policy_id": "synthetic_linear_actor",
        "policy_hash": "synthetic-policy",
        "normalization_hash": "synthetic-normalization",
        "action_scale_hash": "synthetic-action-scale",
        "backend_ids": [cfg.reference_backend_id, *cfg.candidate_backend_ids],
        "seed_set": [cfg.synthetic_seed],
        "horizon_set": [1],
    }
    path.joinpath("manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    for backend_id in cfg.candidate_backend_ids:
        errors = error_fields[backend_id]
        for repeat_id in range(cfg.synthetic_repeat_count):
            jitter = rng.normal(scale=1.0e-7, size=errors.shape)
            repeated_errors = errors + jitter
            pi_backend = pi_fp32 + repeated_errors
            for idx, state_id in enumerate(state_ids):
                rows.append(
                    {
                        "state_id": int(state_id),
                        "backend_id": backend_id,
                        "precision": "int8",
                        "pi_backend": pi_backend[idx].tolist(),
                        "e_backend": repeated_errors[idx].tolist(),
                        "valid": True,
                        "repeat_id": int(repeat_id),
                        "compiler_version": "synthetic",
                        "runtime_version": "synthetic",
                        "model_hash": f"synthetic-{backend_id}",
                    }
                )
    pd.DataFrame(rows).to_parquet(path / "backend_errors.parquet", index=False)
    return {
        "run_dir": str(path),
        "manifest": manifest,
        "row_count": len(rows),
        "state_count": state_count,
    }
