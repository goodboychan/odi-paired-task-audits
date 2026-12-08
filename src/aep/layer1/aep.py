"""AEP linearization utilities used by Layer 1 diagnostics."""

from __future__ import annotations

import numpy as np


def terminal_error_maps(a_seq: np.ndarray, b_seq: np.ndarray) -> np.ndarray:
    """Compute ``H_t = Phi(T, t + 1) B_t`` for terminal-state perturbations."""

    a_arr = np.asarray(a_seq, dtype=float)
    b_arr = np.asarray(b_seq, dtype=float)
    if a_arr.ndim != 3:
        raise ValueError("a_seq must have shape (horizon, state_dim, state_dim)")
    if b_arr.ndim != 3:
        raise ValueError("b_seq must have shape (horizon, state_dim, action_dim)")
    if a_arr.shape[0] != b_arr.shape[0] or a_arr.shape[1] != b_arr.shape[1]:
        raise ValueError("a_seq and b_seq must share horizon and state_dim")

    horizon, state_dim, _ = a_arr.shape
    action_dim = b_arr.shape[2]
    h_maps = np.zeros((horizon, state_dim, action_dim), dtype=float)
    post = np.eye(state_dim, dtype=float)
    for t in range(horizon - 1, -1, -1):
        h_maps[t] = post @ b_arr[t]
        post = post @ a_arr[t]
    return h_maps


def aep_value(h_maps: np.ndarray, action_errors: np.ndarray) -> float:
    """Return ``sum_t ||H_t e_t||^2``."""

    effects = np.einsum("tnm,tm->tn", h_maps, np.asarray(action_errors, dtype=float))
    return float(np.sum(effects * effects))


def coherent_terminal_energy(h_maps: np.ndarray, action_errors: np.ndarray) -> float:
    """Return ``||sum_t H_t e_t||^2``, including cross-time interference terms."""

    delta = predicted_terminal_delta(h_maps, action_errors)
    return float(np.dot(delta, delta))


def predicted_terminal_delta(h_maps: np.ndarray, action_errors: np.ndarray) -> np.ndarray:
    """Return the first-order predicted terminal-state perturbation."""

    return np.einsum("tnm,tm->n", h_maps, np.asarray(action_errors, dtype=float))


def action_reachability_gramians(h_maps: np.ndarray) -> np.ndarray:
    """Return action-space Gramians ``G_t = H_t^T H_t`` for each injection step."""

    h_arr = np.asarray(h_maps, dtype=float)
    if h_arr.ndim != 3:
        raise ValueError("h_maps must have shape (horizon, state_dim, action_dim)")
    return np.einsum("tna,tnb->tab", h_arr, h_arr)


def gramian_alignment_score(
    h_maps: np.ndarray,
    action_errors: np.ndarray,
    *,
    tiny: float = 1.0e-18,
) -> float:
    """Normalize AEP by isotropic same-norm error energy in action space.

    The score is 1.0 for isotropic directions in expectation. For one-action
    systems it is identically 1.0 when the denominator is nonzero, so directional
    alignment must be tested on action_dim >= 2 systems.
    """

    errors = np.asarray(action_errors, dtype=float)
    gramians = action_reachability_gramians(h_maps)
    if errors.ndim != 2 or errors.shape[0] != gramians.shape[0]:
        raise ValueError("action_errors must have shape (horizon, action_dim)")
    if errors.shape[1] != gramians.shape[1]:
        raise ValueError("action_errors action_dim does not match h_maps")
    numerator = float(np.einsum("ta,tab,tb->", errors, gramians, errors))
    squared_norms = np.einsum("ta,ta->t", errors, errors)
    traces = np.trace(gramians, axis1=1, axis2=2)
    denominator = float(np.sum(squared_norms * traces / errors.shape[1]))
    if denominator <= tiny:
        return float("nan")
    return numerator / denominator


def finite_difference_closed_loop_jacobians(
    step_fn,
    nominal_states: np.ndarray,
    action_dim: int,
    fd_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference Jacobians of ``x_next = f(x, e)`` along a trajectory."""

    states = np.asarray(nominal_states, dtype=float)
    if states.ndim != 2 or states.shape[0] < 2:
        raise ValueError("nominal_states must have shape (horizon + 1, state_dim)")
    if fd_step <= 0.0:
        raise ValueError("fd_step must be positive")

    horizon = states.shape[0] - 1
    state_dim = states.shape[1]
    a_seq = np.zeros((horizon, state_dim, state_dim), dtype=float)
    b_seq = np.zeros((horizon, state_dim, action_dim), dtype=float)
    zero_error = np.zeros(action_dim, dtype=float)

    for t in range(horizon):
        state = states[t]
        for i in range(state_dim):
            offset = np.zeros(state_dim, dtype=float)
            offset[i] = fd_step
            plus = step_fn(state + offset, zero_error)
            minus = step_fn(state - offset, zero_error)
            a_seq[t, :, i] = (plus - minus) / (2.0 * fd_step)
        for j in range(action_dim):
            offset = np.zeros(action_dim, dtype=float)
            offset[j] = fd_step
            plus = step_fn(state, zero_error + offset)
            minus = step_fn(state, zero_error - offset)
            b_seq[t, :, j] = (plus - minus) / (2.0 * fd_step)

    return a_seq, b_seq


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average-rank implementation for Spearman correlation without SciPy."""

    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.shape[0], dtype=float)
    sorted_values = arr[order]
    start = 0
    while start < arr.shape[0]:
        end = start + 1
        while end < arr.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def spearman_correlation(x_values: np.ndarray, y_values: np.ndarray) -> float:
    """Return Spearman rank correlation, or NaN for degenerate inputs."""

    x_rank = rankdata(np.asarray(x_values, dtype=float).reshape(-1))
    y_rank = rankdata(np.asarray(y_values, dtype=float).reshape(-1))
    x_centered = x_rank - np.mean(x_rank)
    y_centered = y_rank - np.mean(y_rank)
    denom = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if denom == 0.0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denom)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination over flattened arrays."""

    true = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot
