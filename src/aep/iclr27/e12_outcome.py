"""Control construction and paired inference for the E12 Ant bridge."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ConstrainedSequenceControls:
    """Norm- and health-pullback-matched controls for one error sequence."""

    real: np.ndarray
    random: np.ndarray
    low_gain: np.ndarray
    aligned: np.ndarray
    health_pullback: np.ndarray
    endpoint_maps: np.ndarray


def canonical_eigh(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return descending eigenpairs with deterministic eigenvector signs."""

    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square")
    symmetric = 0.5 * (array + array.T)
    values, vectors = np.linalg.eigh(symmetric)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    for column in range(vectors.shape[1]):
        nonzero = np.flatnonzero(np.abs(vectors[:, column]) > 1.0e-12)
        if nonzero.size and vectors[nonzero[0], column] < 0.0:
            vectors[:, column] *= -1.0
    return values, vectors


def ant_health_margin_and_gradient(
    observation: np.ndarray,
    *,
    healthy_z_range: tuple[float, float] = (0.2, 1.0),
) -> tuple[float, np.ndarray, str]:
    """Return Ant's signed z margin and active observation-space gradient."""

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if obs.size < 1 or not np.all(np.isfinite(obs)):
        raise ValueError("Ant observation must be finite and non-empty")
    low, high = (float(value) for value in healthy_z_range)
    if not low < high:
        raise ValueError("healthy_z_range must be increasing")
    z = float(obs[0])
    low_margin = z - low
    high_margin = high - z
    gradient = np.zeros_like(obs)
    if low_margin <= high_margin:
        gradient[0] = 1.0
        return float(low_margin), gradient, "z_low"
    gradient[0] = -1.0
    return float(high_margin), gradient, "z_high"


def common_endpoint_maps(
    closed_loop_jacobians: np.ndarray,
    action_jacobians: np.ndarray,
) -> np.ndarray:
    """Map each step's action error to one common terminal state."""

    closed_loop = np.asarray(closed_loop_jacobians, dtype=np.float64)
    action = np.asarray(action_jacobians, dtype=np.float64)
    if closed_loop.ndim != 3 or action.ndim != 3:
        raise ValueError("Jacobian arrays must have shape [time, ...]")
    horizon, observation_dim, observation_dim_right = closed_loop.shape
    if observation_dim != observation_dim_right:
        raise ValueError("closed-loop Jacobians must be square")
    if action.shape[:2] != (horizon, observation_dim):
        raise ValueError("action Jacobians do not align with closed-loop Jacobians")
    maps = np.empty_like(action)
    for offset in range(horizon):
        phi = np.eye(observation_dim, dtype=np.float64)
        for step in range(offset + 1, horizon):
            phi = closed_loop[step] @ phi
        maps[offset] = phi @ action[offset]
    return maps


def _seeded_rng(*parts: object) -> np.random.Generator:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
    return np.random.default_rng(seed)


def _canonical_orthogonal_basis(unit: np.ndarray) -> np.ndarray:
    vector = np.asarray(unit, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError("unit vector is not normalized")
    _u, _s, vh = np.linalg.svd(vector.reshape(1, -1), full_matrices=True)
    basis = vh[1:].T
    for column in range(basis.shape[1]):
        nonzero = np.flatnonzero(np.abs(basis[:, column]) > 1.0e-12)
        if nonzero.size and basis[nonzero[0], column] < 0.0:
            basis[:, column] *= -1.0
    return basis


def _decompose_constraint(
    error: np.ndarray,
    pullback: np.ndarray,
    *,
    floor: float,
) -> tuple[np.ndarray | None, np.ndarray, float, float]:
    vector = np.asarray(error, dtype=np.float64).reshape(-1)
    health = np.asarray(pullback, dtype=np.float64).reshape(-1)
    if vector.shape != health.shape:
        raise ValueError("error and health pullback must have the same shape")
    target_norm = float(np.linalg.norm(vector))
    health_norm = float(np.linalg.norm(health))
    if target_norm <= floor:
        return None, np.eye(vector.size), 0.0, 0.0
    if health_norm <= floor:
        return None, np.eye(vector.size), 0.0, target_norm
    unit = health / health_norm
    projection = float(unit @ vector)
    residual_sq = max(target_norm * target_norm - projection * projection, 0.0)
    residual_norm = math.sqrt(residual_sq)
    return unit, _canonical_orthogonal_basis(unit), projection, residual_norm


def _compose(
    unit: np.ndarray | None,
    basis: np.ndarray,
    projection: float,
    residual_norm: float,
    residual_direction: np.ndarray,
) -> np.ndarray:
    direction = np.asarray(residual_direction, dtype=np.float64).reshape(-1)
    if direction.shape != (basis.shape[1],):
        raise ValueError("residual direction has the wrong dimension")
    direction_norm = float(np.linalg.norm(direction))
    if residual_norm <= 1.0e-15:
        residual = np.zeros(basis.shape[0], dtype=np.float64)
    elif direction_norm <= 1.0e-15:
        raise ValueError("nonzero residual needs a nonzero direction")
    else:
        residual = residual_norm * (basis @ (direction / direction_norm))
    if unit is None:
        return residual
    return projection * unit + residual


def _gain_candidates(
    *,
    error: np.ndarray,
    pullback: np.ndarray,
    gramian: np.ndarray,
    floor: float,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    unit, basis, projection, residual_norm = _decompose_constraint(
        error,
        pullback,
        floor=floor,
    )
    if residual_norm <= floor:
        vector = np.asarray(error, dtype=np.float64).copy()
        return (vector, vector), (vector, vector)
    projected = basis.T @ np.asarray(gramian, dtype=np.float64) @ basis
    _values, eigenvectors = canonical_eigh(projected)
    high = eigenvectors[:, 0]
    low = eigenvectors[:, -1]
    low_candidates = (
        _compose(unit, basis, projection, residual_norm, low),
        _compose(unit, basis, projection, residual_norm, -low),
    )
    high_candidates = (
        _compose(unit, basis, projection, residual_norm, high),
        _compose(unit, basis, projection, residual_norm, -high),
    )
    return low_candidates, high_candidates


def _random_control(
    *,
    error: np.ndarray,
    pullback: np.ndarray,
    rng: np.random.Generator,
    floor: float,
) -> np.ndarray:
    unit, basis, projection, residual_norm = _decompose_constraint(
        error,
        pullback,
        floor=floor,
    )
    if residual_norm <= floor:
        return np.asarray(error, dtype=np.float64).copy()
    draw = rng.normal(size=basis.shape[1])
    while float(np.linalg.norm(draw)) <= floor:
        draw = rng.normal(size=basis.shape[1])
    return _compose(unit, basis, projection, residual_norm, draw)


def _choose_sequence_candidate(
    candidates: tuple[np.ndarray, np.ndarray],
    *,
    endpoint_map: np.ndarray,
    accumulated: np.ndarray,
    maximize: bool,
) -> np.ndarray:
    scored = [float(np.linalg.norm(accumulated + endpoint_map @ item)) for item in candidates]
    if maximize:
        selected = int(np.argmax(scored))
    else:
        selected = int(np.argmin(scored))
    return candidates[selected]


def construct_constrained_sequence_controls(
    *,
    real_errors: np.ndarray,
    endpoint_maps: np.ndarray,
    endpoint_health_gradient: np.ndarray,
    random_draws: int,
    random_key: str,
    floor: float = 1.0e-12,
) -> ConstrainedSequenceControls:
    """Construct typical, low-gain, and aligned controls under two constraints.

    Every control preserves each step's L2 norm and projection onto
    ``H_t.T @ endpoint_health_gradient``. Low/high signs are chosen
    sequentially to minimize/maximize coherent terminal displacement.
    """

    errors = np.asarray(real_errors, dtype=np.float64)
    maps = np.asarray(endpoint_maps, dtype=np.float64)
    gradient = np.asarray(endpoint_health_gradient, dtype=np.float64).reshape(-1)
    if errors.ndim != 2 or maps.ndim != 3:
        raise ValueError("errors and endpoint maps must have rank two and three")
    if maps.shape[0] != errors.shape[0] or maps.shape[2] != errors.shape[1]:
        raise ValueError("errors and endpoint maps do not align")
    if gradient.shape != (maps.shape[1],):
        raise ValueError("endpoint health gradient does not match state dimension")
    if random_draws <= 0:
        raise ValueError("random_draws must be positive")
    pullbacks = np.einsum("hsa,s->ha", maps, gradient)
    horizon, action_dim = errors.shape
    random = np.empty((random_draws, horizon, action_dim), dtype=np.float64)
    for draw_index in range(random_draws):
        rng = _seeded_rng(random_key, draw_index)
        for offset in range(horizon):
            random[draw_index, offset] = _random_control(
                error=errors[offset],
                pullback=pullbacks[offset],
                rng=rng,
                floor=floor,
            )

    low = np.empty_like(errors)
    aligned = np.empty_like(errors)
    low_accumulated = np.zeros(maps.shape[1], dtype=np.float64)
    high_accumulated = np.zeros(maps.shape[1], dtype=np.float64)
    for offset in range(horizon):
        gramian = maps[offset].T @ maps[offset]
        low_candidates, high_candidates = _gain_candidates(
            error=errors[offset],
            pullback=pullbacks[offset],
            gramian=gramian,
            floor=floor,
        )
        low[offset] = _choose_sequence_candidate(
            low_candidates,
            endpoint_map=maps[offset],
            accumulated=low_accumulated,
            maximize=False,
        )
        aligned[offset] = _choose_sequence_candidate(
            high_candidates,
            endpoint_map=maps[offset],
            accumulated=high_accumulated,
            maximize=True,
        )
        low_accumulated += maps[offset] @ low[offset]
        high_accumulated += maps[offset] @ aligned[offset]

    return ConstrainedSequenceControls(
        real=errors.copy(),
        random=random,
        low_gain=low,
        aligned=aligned,
        health_pullback=pullbacks,
        endpoint_maps=maps.copy(),
    )


def coherent_energy(endpoint_maps: np.ndarray, errors: np.ndarray) -> float:
    maps = np.asarray(endpoint_maps, dtype=np.float64)
    field = np.asarray(errors, dtype=np.float64)
    if maps.shape[0] != field.shape[0] or maps.shape[2] != field.shape[1]:
        raise ValueError("endpoint maps and errors do not align")
    displacement = np.einsum("hsa,ha->s", maps, field)
    return float(displacement @ displacement)


def constraint_errors(
    reference: np.ndarray,
    candidate: np.ndarray,
    pullbacks: np.ndarray,
    *,
    floor: float = 1.0e-12,
) -> dict[str, float]:
    """Summarize relative norm and pullback-projection mismatch."""

    real = np.asarray(reference, dtype=np.float64)
    control = np.asarray(candidate, dtype=np.float64)
    health = np.asarray(pullbacks, dtype=np.float64)
    if real.shape != control.shape or real.shape != health.shape:
        raise ValueError("reference, candidate, and pullbacks must align")
    real_norm = np.linalg.norm(real, axis=1)
    control_norm = np.linalg.norm(control, axis=1)
    norm_error = np.abs(control_norm - real_norm) / np.maximum(real_norm, floor)
    real_projection = np.einsum("ha,ha->h", real, health)
    control_projection = np.einsum("ha,ha->h", control, health)
    projection_scale = np.maximum(
        np.linalg.norm(health, axis=1) * np.maximum(real_norm, floor),
        floor,
    )
    projection_error = np.abs(control_projection - real_projection) / projection_scale
    return {
        "max_relative_norm_error": float(np.max(norm_error)),
        "max_relative_pullback_projection_error": float(np.max(projection_error)),
    }


def rmst_value(crossing_step: int | None, *, horizon: int) -> float:
    """Return one discrete restricted survival time through ``horizon``."""

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if crossing_step is None:
        return float(horizon)
    step = int(crossing_step)
    if step < 1 or step > horizon:
        raise ValueError("crossing_step must lie inside the restricted horizon")
    return float(step)


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("paired differences must be finite and non-empty")
    if reps <= 0:
        raise ValueError("bootstrap reps must be positive")
    rng = np.random.default_rng(seed)
    estimates = np.empty(reps, dtype=np.float64)
    for replicate in range(reps):
        sample = rng.integers(0, values.size, size=values.size)
        estimates[replicate] = float(np.mean(values[sample]))
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def paired_sign_flip_pvalue(
    differences: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> float:
    values = np.asarray(differences, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("paired differences must be finite and non-empty")
    observed = abs(float(np.mean(values)))
    nonzero = values[np.abs(values) > 0.0]
    if nonzero.size == 0:
        return 1.0
    if nonzero.size <= 20:
        exceed = 0
        total = 1 << nonzero.size
        for mask in range(total):
            signs = np.asarray(
                [1.0 if mask & (1 << index) else -1.0 for index in range(nonzero.size)]
            )
            exceed += abs(float(np.sum(signs * nonzero) / values.size)) >= observed - 1e-15
        return float(exceed / total)
    if draws <= 0:
        raise ValueError("sign-flip draws must be positive")
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(draws):
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=nonzero.size)
        statistic = abs(float(np.sum(signs * nonzero) / values.size))
        exceed += statistic >= observed - 1e-15
    return float((exceed + 1) / (draws + 1))


def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Return Holm-adjusted p-values keyed like the input mapping."""

    items = sorted((float(value), str(key)) for key, value in pvalues.items())
    if not items:
        raise ValueError("pvalues must not be empty")
    if any(not 0.0 <= value <= 1.0 for value, _key in items):
        raise ValueError("p-values must lie in [0, 1]")
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(items)
    for rank, (value, key) in enumerate(items):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[key] = running
    return adjusted


def normal_mean_ci(values: Sequence[float], *, alpha: float = 0.05) -> tuple[float, float]:
    """Small helper used only for deterministic power/unit tests."""

    array = np.asarray(values, dtype=np.float64)
    if array.size < 2 or not np.all(np.isfinite(array)):
        raise ValueError("at least two finite values are required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    critical = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    half = critical * float(np.std(array, ddof=1)) / math.sqrt(array.size)
    mean = float(np.mean(array))
    return mean - half, mean + half


def equal_weighted_mean(groups: Iterable[Sequence[float]]) -> float:
    """Average group means with equal group weight."""

    means = []
    for group in groups:
        array = np.asarray(group, dtype=np.float64)
        if array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError("groups must be finite and non-empty")
        means.append(float(np.mean(array)))
    if not means:
        raise ValueError("at least one group is required")
    return float(np.mean(means))
