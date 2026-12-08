"""Validation helpers for the E14 unforced Ant return audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


BACKEND_IDS = ("edgetpu_int8", "hailo_int8")
CONDITIONS = ("fp32", *BACKEND_IDS)
REWARD_COMPONENTS = (
    "reward_forward",
    "reward_survive",
    "reward_ctrl",
    "reward_contact",
)


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str, checks: list[dict[str, Any]]) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def _seed_range(start: int, count: int) -> set[int]:
    return set(range(int(start), int(start) + int(count)))


def seed_block(spec: Mapping[str, int]) -> list[int]:
    """Return the exact contiguous seed block in a lock specification."""

    start = int(spec["seed_start"])
    count = int(spec["seed_count"])
    return list(range(start, start + count))


def validate_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate choices that must remain fixed before E14 outcome access."""

    checks: list[dict[str, Any]] = []
    _require(
        config["status"] == "locked_before_unforced_outcome",
        "status is locked before unforced outcome access",
        checks,
    )
    _require(
        config["experiment_id"] == "iclr27_e14_ant73102_unforced_return_v1",
        "experiment identifier is fixed",
        checks,
    )
    scope = config["scope"]
    _require(
        scope["primary_estimand"]
        == "the paired total effect of each fixed online compiled artifact on unforced 1000-step Ant task return relative to FP32",
        "primary estimand is unforced total-artifact return degradation",
        checks,
    )
    _require(
        bool(scope["no_extension_after_outcome_access"]),
        "no-extension rule is enabled",
        checks,
    )

    environment = config["environment"]
    _require(environment["id"] == "Ant-v5", "environment is Ant-v5", checks)
    _require(
        int(environment["observation_dim"]) == 27
        and int(environment["action_dim"]) == 8,
        "Ant observation/action dimensions are fixed",
        checks,
    )
    _require(
        int(environment["episode_limit_steps"]) == 1000,
        "unforced horizon is fixed at 1000 steps",
        checks,
    )

    artifacts = config["artifacts"]
    _require(tuple(artifacts) == BACKEND_IDS, "both fixed artifacts are present", checks)
    for backend_id in BACKEND_IDS:
        _require(
            len(str(artifacts[backend_id]["model_sha256"])) == 64,
            f"{backend_id} artifact hash is fixed",
            checks,
        )
        _require(
            len(str(artifacts[backend_id]["remote_runner_sha256"])) == 64,
            f"{backend_id} remote runner hash is fixed",
            checks,
        )

    evaluation = config["evaluation"]
    seeds = _seed_range(evaluation["seed_start"], evaluation["seed_count"])
    _require(len(seeds) == 320, "fresh evaluation block contains 320 seeds", checks)
    _require(
        int(evaluation["episode_cap"]) == 1000 and bool(evaluation["unforced"]),
        "evaluation is unforced and capped at 1000 steps",
        checks,
    )
    _require(
        bool(evaluation["no_seed_replacement"]),
        "failed or terminated seeds are retained without replacement",
        checks,
    )
    for record in config["protected_seed_ranges"]:
        protected = _seed_range(record["seed_start"], record["seed_count"])
        _require(
            not seeds.intersection(protected),
            f"E14 seed block excludes {record['label']}",
            checks,
        )

    inference = config["primary_inference"]
    _require(
        tuple(inference["backend_family"]) == BACKEND_IDS,
        "primary family contains both backend rows",
        checks,
    )
    _require(
        inference["endpoint"] == "undiscounted Ant-v5 episode return accumulated until native termination or the fixed 1000-step cap",
        "primary endpoint is fixed full-episode task return",
        checks,
    )
    _require(
        inference["contrast"] == "return_FP32_minus_return_online_backend",
        "positive primary contrast means backend return degradation",
        checks,
    )
    _require(
        int(inference["bootstrap_replicates"]) == 5000
        and int(inference["sign_flip_draws"]) == 200000,
        "primary resampling counts are fixed",
        checks,
    )
    _require(
        float(inference["practical_threshold_return"]) == 250.0,
        "practical return threshold is fixed at 250",
        checks,
    )
    _require(
        float(inference["holm_alpha"]) == 0.05,
        "two-row family alpha is fixed at 0.05",
        checks,
    )
    _require(
        tuple(config["secondary_endpoints"]["reward_components"]) == REWARD_COMPONENTS,
        "reward decomposition fields are fixed",
        checks,
    )
    _require(
        bool(config["pilot_disclosure"]["outcomes_inspected_before_e14_lock"]),
        "E13 pilot outcome inspection is disclosed",
        checks,
    )
    return checks


def validate_runtime_hashes(config: Mapping[str, Any], *, repo_root: Path) -> None:
    """Reject execution if a locally locked E14 runtime file changed."""

    records = list(config.get("locked_runtime_files", []))
    if not records:
        raise ValueError("E14 lock has no runtime-file hashes")
    for record in records:
        path = repo_root / str(record["path"])
        if not path.is_file():
            raise ValueError(f"missing locked runtime file: {path}")
        if sha256_file(path) != str(record["sha256"]):
            raise ValueError(f"locked runtime file changed: {path}")


def condition_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize one E14 condition without performing between-arm inference."""

    if not rows:
        raise ValueError("condition rows must not be empty")
    returns = np.asarray([float(row["return"]) for row in rows], dtype=np.float64)
    progress = np.asarray(
        [float(row["forward_progress_m"]) for row in rows], dtype=np.float64
    )
    lengths = np.asarray([float(row["length"]) for row in rows], dtype=np.float64)
    terminated = np.asarray(
        [bool(row["native_health_termination"]) for row in rows], dtype=np.float64
    )
    nonfinite = np.asarray([bool(row["nonfinite"]) for row in rows], dtype=np.float64)
    arrays = (returns, progress, lengths, terminated, nonfinite)
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("condition rows contain non-finite summary fields")
    saturated = float(sum(int(row["saturated_action_components"]) for row in rows))
    components = float(sum(int(row["action_components"]) for row in rows))
    summary = {
        "episode_count": float(len(rows)),
        "mean_return": float(np.mean(returns)),
        "mean_forward_progress_m": float(np.mean(progress)),
        "median_forward_progress_m": float(np.median(progress)),
        "mean_episode_length": float(np.mean(lengths)),
        "median_episode_length": float(np.median(lengths)),
        "native_health_termination_rate": float(np.mean(terminated)),
        "nonfinite_episode_rate": float(np.mean(nonfinite)),
        "saturated_action_component_fraction": (
            saturated / components if components > 0.0 else 0.0
        ),
    }
    for component in REWARD_COMPONENTS:
        values = np.asarray(
            [float(row[f"{component}_total"]) for row in rows], dtype=np.float64
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"condition rows contain non-finite {component}")
        summary[f"mean_{component}_total"] = float(np.mean(values))
    return summary


def primary_interpretation(
    *,
    ci_low: float,
    ci_high: float,
    holm_p: float,
    alpha: float,
    practical_threshold: float,
) -> str:
    """Classify one row using the prospectively fixed detection and size rules."""

    low = float(ci_low)
    high = float(ci_high)
    adjusted = float(holm_p)
    threshold = float(practical_threshold)
    if low > threshold and adjusted <= float(alpha):
        return "detected_practically_large_degradation"
    if low > 0.0 and adjusted <= float(alpha):
        return "detected_positive_below_practical_threshold"
    if low > -threshold and high < threshold:
        return "bounded_within_250_return"
    return "inconclusive"
