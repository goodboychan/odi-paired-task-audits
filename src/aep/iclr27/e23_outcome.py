"""Policy-level inference for the prospective E23 outcome family."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np


def paired_policy_contrasts(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
) -> list[dict[str, Any]]:
    """Reduce paired reset-seed outcomes to one mean contrast per policy."""

    by_policy: dict[int, dict[str, dict[int, float]]] = {}
    for row in rows:
        condition = str(row["condition"])
        if condition not in {condition_a, condition_b}:
            continue
        policy_seed = int(row["policy_seed"])
        episode_seed = int(row["episode_seed"])
        condition_rows = by_policy.setdefault(policy_seed, {}).setdefault(condition, {})
        if episode_seed in condition_rows:
            raise ValueError(
                f"duplicate E23 row: policy={policy_seed}, condition={condition}, "
                f"episode={episode_seed}"
            )
        condition_rows[episode_seed] = float(row["return"])
    if not by_policy:
        raise ValueError("no E23 rows match the requested primary contrast")

    contrasts: list[dict[str, Any]] = []
    for policy_seed in sorted(by_policy):
        policy_rows = by_policy[policy_seed]
        if set(policy_rows) != {condition_a, condition_b}:
            raise ValueError(f"missing E23 condition for policy {policy_seed}")
        seeds_a = set(policy_rows[condition_a])
        seeds_b = set(policy_rows[condition_b])
        if seeds_a != seeds_b or not seeds_a:
            raise ValueError(f"paired reset-seed support differs for policy {policy_seed}")
        paired = np.asarray(
            [
                policy_rows[condition_a][seed] - policy_rows[condition_b][seed]
                for seed in sorted(seeds_a)
            ],
            dtype=np.float64,
        )
        contrasts.append(
            {
                "policy_seed": policy_seed,
                "paired_episode_count": int(paired.size),
                "mean_return_contrast": float(np.mean(paired)),
                "median_return_contrast": float(np.median(paired)),
            }
        )
    return contrasts


def exact_sign_flip_pvalue(values: Sequence[float]) -> float:
    """Return the exhaustive two-sided sign-flip p-value for a mean contrast."""

    contrasts = np.asarray(values, dtype=np.float64)
    if contrasts.ndim != 1 or contrasts.size == 0 or not np.all(np.isfinite(contrasts)):
        raise ValueError("sign-flip values must be a non-empty finite vector")
    observed = abs(float(np.mean(contrasts)))
    tolerance = np.finfo(np.float64).eps * max(1.0, observed) * 16.0
    exceedances = 0
    total = 0
    for signs in product((-1.0, 1.0), repeat=int(contrasts.size)):
        statistic = abs(float(np.mean(contrasts * np.asarray(signs))))
        exceedances += int(statistic + tolerance >= observed)
        total += 1
    return float(exceedances / total)


def policy_bootstrap_mean_interval(
    values: Sequence[float],
    *,
    seed: int,
    replicates: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap the mean while resampling independently trained policies."""

    contrasts = np.asarray(values, dtype=np.float64)
    if contrasts.ndim != 1 or contrasts.size == 0 or not np.all(np.isfinite(contrasts)):
        raise ValueError("bootstrap values must be a non-empty finite vector")
    if replicates < 1000:
        raise ValueError("use at least 1000 policy-bootstrap replicates")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, contrasts.size, size=(replicates, contrasts.size))
    samples = np.mean(contrasts[indices], axis=1)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(samples, alpha / 2.0)),
        float(np.quantile(samples, 1.0 - alpha / 2.0)),
    )


def summarize_primary_family(
    policy_rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    practical_threshold: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply the locked E23 policy-level success rule."""

    values = np.asarray(
        [float(row["mean_return_contrast"]) for row in policy_rows], dtype=np.float64
    )
    if values.size < 6:
        raise ValueError("E23 primary inference requires at least six policy units")
    lower, upper = policy_bootstrap_mean_interval(
        values,
        seed=bootstrap_seed,
        replicates=bootstrap_replicates,
    )
    p_value = exact_sign_flip_pvalue(values)
    median = float(np.median(values))
    return {
        "policy_count": int(values.size),
        "mean_return_contrast": float(np.mean(values)),
        "median_return_contrast": median,
        "policy_bootstrap_95_ci": [lower, upper],
        "exact_two_sided_sign_flip_p": p_value,
        "practical_threshold_return": float(practical_threshold),
        "success": bool(
            p_value <= alpha and lower > 0.0 and median > practical_threshold
        ),
        "success_rule": (
            "two-sided sign-flip p <= alpha, policy-bootstrap lower bound > 0, "
            "and median policy contrast > practical threshold"
        ),
    }
