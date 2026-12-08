"""Outcome-blind calibration-family construction and pair selection for E20."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


VARIANT_IDS = (
    "episode_head",
    "episode_tail",
    "even_episodes",
    "odd_episodes",
    "phase_early",
    "phase_middle",
    "phase_late",
    "fixed_random",
)


def _evenly_spaced(values: np.ndarray, count: int) -> np.ndarray:
    if values.ndim != 1 or values.size < count:
        raise ValueError(f"need at least {count} candidate rows")
    positions = np.linspace(0, values.size - 1, num=count, dtype=np.int64)
    selected = values[positions]
    if np.unique(selected).size != count:
        raise ValueError("evenly spaced selection produced duplicate rows")
    return selected


def calibration_indices(
    episode_id: np.ndarray,
    timestep: np.ndarray,
    *,
    variant_id: str,
    count: int,
    random_seed: int,
) -> np.ndarray:
    """Select one fixed calibration subset without task-outcome fields."""

    episodes = np.asarray(episode_id, dtype=np.int64)
    steps = np.asarray(timestep, dtype=np.int64)
    if episodes.ndim != 1 or steps.shape != episodes.shape or episodes.size < count:
        raise ValueError("episode_id and timestep must be aligned one-dimensional arrays")
    if count <= 0:
        raise ValueError("count must be positive")
    if variant_id not in VARIANT_IDS:
        raise ValueError(f"unknown calibration variant: {variant_id}")

    row_index = np.arange(episodes.size, dtype=np.int64)
    order = np.lexsort((row_index, steps, episodes))
    if variant_id == "episode_head":
        selected = order[:count]
    elif variant_id == "episode_tail":
        selected = order[-count:]
    elif variant_id == "even_episodes":
        selected = _evenly_spaced(order[episodes[order] % 2 == 0], count)
    elif variant_id == "odd_episodes":
        selected = _evenly_spaced(order[episodes[order] % 2 == 1], count)
    elif variant_id == "phase_early":
        selected = _evenly_spaced(order[(steps[order] >= 0) & (steps[order] < 16)], count)
    elif variant_id == "phase_middle":
        selected = _evenly_spaced(order[(steps[order] >= 16) & (steps[order] < 32)], count)
    elif variant_id == "phase_late":
        selected = _evenly_spaced(order[(steps[order] >= 34) & (steps[order] < 50)], count)
    else:
        rng = np.random.default_rng(random_seed)
        selected = np.sort(rng.choice(row_index, size=count, replace=False))

    result = np.asarray(selected, dtype=np.int64)
    if result.shape != (count,) or np.unique(result).size != count:
        raise ValueError(f"{variant_id} did not produce exactly {count} unique rows")
    return result


def calibration_dfc_indices(representative_count: int, dfc_count: int) -> np.ndarray:
    """Choose a deterministic, evenly spaced DFC subset from a variant panel."""

    if representative_count <= 0 or dfc_count <= 0 or dfc_count > representative_count:
        raise ValueError("DFC count must be in [1, representative_count]")
    if representative_count % dfc_count == 0:
        result = np.arange(0, representative_count, representative_count // dfc_count)
    else:
        result = np.linspace(0, representative_count - 1, num=dfc_count, dtype=np.int64)
    if result.shape != (dfc_count,) or np.unique(result).size != dfc_count:
        raise ValueError("DFC selection produced duplicate rows")
    return result


def select_pair(
    pair_rows: Sequence[Mapping[str, Any]],
    *,
    eligibility_key: str = "eligible_for_e20_outcome_lock",
) -> dict[str, Any] | None:
    """Apply the locked same-runtime-first pair-selection rule."""

    eligible = [dict(row) for row in pair_rows if bool(row.get(eligibility_key, False))]
    if not eligible:
        return None

    def key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        same_runtime = str(row["runtime_family_a"]) == str(row["runtime_family_b"])
        mean_ratio = float(row["mean_l2_symmetric_ratio"])
        rmse_ratio = float(row["action_rmse_symmetric_ratio"])
        return (
            0 if same_runtime else 1,
            max(mean_ratio, rmse_ratio),
            mean_ratio + rmse_ratio,
            float(row["median_cosine"]),
            str(row["candidate_a"]),
            str(row["candidate_b"]),
        )

    chosen = min(eligible, key=key)
    chosen["selection_tier"] = (
        "same_runtime" if chosen["runtime_family_a"] == chosen["runtime_family_b"] else "cross_runtime"
    )
    return chosen
