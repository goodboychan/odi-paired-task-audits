"""Validation helpers for the E18 FetchReach task audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


BACKEND_IDS = ("edgetpu_int8", "hailo_int8")
CONDITIONS = ("fp32", *BACKEND_IDS)


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest for a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_block(spec: dict[str, Any]) -> list[int]:
    """Expand a contiguous seed-block specification."""

    start = int(spec["seed_start"])
    count = int(spec["seed_count"])
    if start < 0 or count <= 0:
        raise ValueError("seed_start must be nonnegative and seed_count positive")
    return list(range(start, start + count))


def summarize_capability(
    rows: list[dict[str, Any]],
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Summarize paired FP32/zero-action episodes and apply fixed gates."""

    if not rows:
        raise ValueError("capability rows are empty")
    by_arm: dict[str, dict[int, dict[str, Any]]] = {"fp32": {}, "zero_action": {}}
    for row in rows:
        arm = str(row["arm"])
        if arm not in by_arm:
            raise ValueError(f"unexpected capability arm: {arm}")
        seed = int(row["episode_seed"])
        if seed in by_arm[arm]:
            raise ValueError(f"duplicate capability row: {arm}/{seed}")
        by_arm[arm][seed] = row
    if sorted(by_arm["fp32"]) != sorted(by_arm["zero_action"]):
        raise ValueError("FP32 and zero-action seed support differ")

    def arm_summary(arm: str) -> dict[str, float | int]:
        values = list(by_arm[arm].values())
        return {
            "episode_count": len(values),
            "return_mean": float(np.mean([float(row["episode_return"]) for row in values])),
            "initial_goal_distance_mean": float(
                np.mean([float(row["initial_goal_distance"]) for row in values])
            ),
            "final_goal_distance_mean": float(
                np.mean([float(row["final_goal_distance"]) for row in values])
            ),
            "minimum_goal_distance_mean": float(
                np.mean([float(row["minimum_goal_distance"]) for row in values])
            ),
            "goal_distance_improvement_mean": float(
                np.mean([float(row["goal_distance_improvement"]) for row in values])
            ),
            "terminal_success_rate": float(
                np.mean([bool(row["terminal_success"]) for row in values])
            ),
            "ever_success_rate": float(np.mean([bool(row["ever_success"]) for row in values])),
            "nonfinite_episode_count": int(
                np.sum([not bool(row["finite_episode"]) for row in values])
            ),
            "action_saturation_fraction_mean": float(
                np.mean([float(row["action_saturation_fraction"]) for row in values])
            ),
        }

    fp32 = arm_summary("fp32")
    zero = arm_summary("zero_action")
    initial_mismatch = max(
        abs(
            float(by_arm["fp32"][seed]["initial_goal_distance"])
            - float(by_arm["zero_action"][seed]["initial_goal_distance"])
        )
        for seed in by_arm["fp32"]
    )
    contrasts = {
        "terminal_success_rate_advantage": float(
            fp32["terminal_success_rate"] - zero["terminal_success_rate"]
        ),
        "ever_success_rate_advantage": float(
            fp32["ever_success_rate"] - zero["ever_success_rate"]
        ),
        "final_goal_distance_advantage_m": float(
            zero["final_goal_distance_mean"] - fp32["final_goal_distance_mean"]
        ),
        "maximum_initial_goal_distance_mismatch": float(initial_mismatch),
    }
    checks = {
        "minimum_fp32_terminal_success_rate": float(fp32["terminal_success_rate"])
        >= float(gates["minimum_fp32_terminal_success_rate"]),
        "minimum_fp32_ever_success_rate": float(fp32["ever_success_rate"])
        >= float(gates["minimum_fp32_ever_success_rate"]),
        "minimum_terminal_success_advantage": contrasts["terminal_success_rate_advantage"]
        >= float(gates["minimum_terminal_success_advantage"]),
        "minimum_fp32_goal_distance_improvement_m": float(
            fp32["goal_distance_improvement_mean"]
        )
        >= float(gates["minimum_fp32_goal_distance_improvement_m"]),
        "minimum_final_goal_distance_advantage_m": contrasts[
            "final_goal_distance_advantage_m"
        ]
        >= float(gates["minimum_final_goal_distance_advantage_m"]),
        "maximum_fp32_nonfinite_episode_count": int(fp32["nonfinite_episode_count"])
        <= int(gates["maximum_fp32_nonfinite_episode_count"]),
        "maximum_initial_goal_distance_mismatch": initial_mismatch
        <= float(gates["maximum_initial_goal_distance_mismatch"]),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "fp32": fp32,
        "zero_action": zero,
        "contrasts": contrasts,
    }


def _require(condition: bool, message: str, checks: list[dict[str, Any]]) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def validate_outcome_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate choices fixed before fresh E18 backend outcomes are opened."""

    checks: list[dict[str, Any]] = []
    _require(
        config["status"] == "locked_before_fresh_backend_task_outcomes",
        "status is locked before fresh backend task outcomes",
        checks,
    )
    _require(
        config["experiment_id"] == "iclr27_e18_fetchreach_full_episode_v1",
        "experiment identifier is fixed",
        checks,
    )
    scope = config["scope"]
    _require(
        scope["primary_estimand"]
        == "paired total effect of each fixed online compiled artifact on 50-step FetchReachDense-v4 dense task return relative to FP32",
        "primary estimand is fixed to paired full-episode FetchReach return",
        checks,
    )
    _require(
        bool(scope["no_extension_after_outcome_access"]),
        "no-extension rule is enabled",
        checks,
    )
    _require(
        not bool(
            config["outcome_access_disclosure"]["fresh_backend_task_outcomes_accessed_before_lock"]
        ),
        "no fresh backend task outcome was accessed before lock",
        checks,
    )

    capability = config["capability_qualification"]
    _require(
        capability["status"] == "capability_pass" and int(capability["seed_count"]) == 128,
        "the fixed 128-seed capability block passed",
        checks,
    )
    _require(
        len(str(capability["summary_sha256"])) == 64,
        "capability summary hash is fixed",
        checks,
    )

    policy = config["policy"]
    _require(
        policy["environment"] == "FetchReachDense-v4" and policy["kind"] == "sac",
        "fixed FetchReach SAC policy contract is selected",
        checks,
    )
    _require(len(str(policy["model_sha256"])) == 64, "policy hash is fixed", checks)

    environment = config["environment"]
    _require(
        environment["id"] == "FetchReachDense-v4" and int(environment["episode_cap"]) == 50,
        "FetchReach task and 50-step cap are fixed",
        checks,
    )
    _require(
        int(environment["action_dim"]) == 4
        and float(environment["success_distance_m"]) == 0.05,
        "action dimension and success distance are fixed",
        checks,
    )

    artifacts = config["artifacts"]
    _require(tuple(artifacts) == BACKEND_IDS, "both fixed artifacts are present", checks)
    for backend_id in BACKEND_IDS:
        artifact = artifacts[backend_id]
        _require(
            len(str(artifact["model_sha256"])) == 64
            and len(str(artifact["remote_runner_sha256"])) == 64,
            f"{backend_id} model and remote runner hashes are fixed",
            checks,
        )

    evaluation = config["evaluation"]
    seeds = set(seed_block(dict(evaluation)))
    _require(len(seeds) == 512, "fresh E18 outcome block contains 512 seeds", checks)
    capability_seeds = set(
        range(
            int(capability["seed_start"]),
            int(capability["seed_start"]) + int(capability["seed_count"]),
        )
    )
    _require(
        not seeds.intersection(capability_seeds),
        "outcome seeds are disjoint from capability seeds",
        checks,
    )
    _require(
        int(evaluation["episode_cap"]) == 50
        and bool(evaluation["paired_reset_seed"])
        and bool(evaluation["no_seed_replacement"]),
        "paired 50-step evaluation without seed replacement is fixed",
        checks,
    )
    _require(
        int(evaluation["repeatability_probe_count"]) == 64
        and float(evaluation["repeatability_max_abs_action_difference"]) == 1.0e-9,
        "64-state runtime repeatability gate is fixed",
        checks,
    )

    inference = config["primary_inference"]
    _require(
        tuple(inference["backend_family"]) == BACKEND_IDS,
        "primary family contains both backend rows",
        checks,
    )
    _require(
        inference["endpoint"]
        == "undiscounted FetchReachDense-v4 dense reward accumulated over the fixed 50-step episode",
        "primary endpoint is fixed to dense task return",
        checks,
    )
    _require(
        inference["contrast"] == "return_FP32_minus_return_online_backend",
        "positive primary contrast means backend degradation",
        checks,
    )
    _require(
        int(inference["bootstrap_replicates"]) == 5000
        and int(inference["sign_flip_draws"]) == 200000,
        "primary resampling counts are fixed",
        checks,
    )
    _require(
        float(inference["holm_alpha"]) == 0.05
        and float(inference["practical_threshold_return"]) == 0.5,
        "family alpha and 0.5-return practical threshold are fixed",
        checks,
    )
    _require(
        config["secondary_endpoints"]["multiplicity"]
        == "no secondary endpoint can rescue or expand the primary two-backend return family",
        "secondary endpoints cannot rescue the primary family",
        checks,
    )
    return checks


def validate_hashed_files(
    records: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path,
    label: str,
) -> None:
    """Reject execution when a prospectively hashed local file changed."""

    if not records:
        raise ValueError(f"E18 lock has no {label} hashes")
    for record in records:
        path = repo_root / str(record["path"])
        if not path.is_file():
            raise ValueError(f"missing locked {label} file: {path}")
        if sha256_file(path) != str(record["sha256"]):
            raise ValueError(f"locked {label} file changed: {path}")


def condition_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """Summarize one full-episode condition without paired inference."""

    if not rows:
        raise ValueError("condition rows are empty")
    return {
        "episode_count": len(rows),
        "return_mean": float(np.mean([float(row["return"]) for row in rows])),
        "initial_goal_distance_mean_m": float(
            np.mean([float(row["initial_goal_distance_m"]) for row in rows])
        ),
        "final_goal_distance_mean_m": float(
            np.mean([float(row["final_goal_distance_m"]) for row in rows])
        ),
        "minimum_goal_distance_mean_m": float(
            np.mean([float(row["minimum_goal_distance_m"]) for row in rows])
        ),
        "terminal_success_rate": float(
            np.mean([bool(row["terminal_success"]) for row in rows])
        ),
        "ever_success_rate": float(np.mean([bool(row["ever_success"]) for row in rows])),
        "nonfinite_episode_count": int(np.sum([bool(row["nonfinite"]) for row in rows])),
    }


def primary_interpretation(
    *,
    ci_low: float,
    ci_high: float,
    holm_p: float,
    alpha: float,
    practical_threshold: float,
) -> str:
    """Classify one locked E18 return row."""

    low = float(ci_low)
    high = float(ci_high)
    threshold = float(practical_threshold)
    if low > threshold and float(holm_p) <= float(alpha):
        return "detected_practically_large_return_degradation"
    if low > 0.0 and float(holm_p) <= float(alpha):
        return "detected_return_degradation_below_practical_threshold"
    if low > -threshold and high < threshold:
        return "return_effect_bounded_within_practical_threshold"
    if high < -threshold and float(holm_p) <= float(alpha):
        return "detected_practically_large_return_improvement"
    return "return_effect_inconclusive"
