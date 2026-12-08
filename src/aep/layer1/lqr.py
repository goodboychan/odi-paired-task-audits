"""Discrete-time linear closed-loop system for Layer 1 AEP checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LQRSystem:
    """Linear system with a fixed deterministic linear feedback policy.

    Dynamics use ``x_next = A x + B (K x + e)``, where ``e`` is the injected
    action error. This makes the linearized closed-loop perturbation equation
    exact:

    ``delta x_next = (A + B K) delta x + B e``.
    """

    name: str
    A: np.ndarray
    B: np.ndarray
    K: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", np.asarray(self.A, dtype=float))
        object.__setattr__(self, "B", np.asarray(self.B, dtype=float))
        object.__setattr__(self, "K", np.asarray(self.K, dtype=float))
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be square")
        if self.B.ndim != 2 or self.B.shape[0] != self.A.shape[0]:
            raise ValueError("B must have shape (state_dim, action_dim)")
        if self.K.shape != (self.B.shape[1], self.A.shape[0]):
            raise ValueError("K must have shape (action_dim, state_dim)")

    @property
    def state_dim(self) -> int:
        return int(self.A.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.B.shape[1])

    @property
    def closed_loop_matrix(self) -> np.ndarray:
        return self.A + self.B @ self.K

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.closed_loop_matrix))))

    def policy(self, state: np.ndarray) -> np.ndarray:
        return self.K @ np.asarray(state, dtype=float)

    def step(self, state: np.ndarray, action_error: np.ndarray | None = None) -> np.ndarray:
        state_arr = np.asarray(state, dtype=float)
        if action_error is None:
            err = np.zeros(self.action_dim, dtype=float)
        else:
            err = np.asarray(action_error, dtype=float).reshape(self.action_dim)
        action = self.policy(state_arr) + err
        return self.A @ state_arr + self.B @ action

    def rollout(self, initial_state: np.ndarray, action_errors: np.ndarray) -> np.ndarray:
        errors = np.asarray(action_errors, dtype=float)
        if errors.ndim != 2 or errors.shape[1] != self.action_dim:
            raise ValueError("action_errors must have shape (horizon, action_dim)")
        states = np.zeros((errors.shape[0] + 1, self.state_dim), dtype=float)
        states[0] = np.asarray(initial_state, dtype=float).reshape(self.state_dim)
        for t, err in enumerate(errors):
            states[t + 1] = self.step(states[t], err)
        return states

    def nominal_rollout(self, initial_state: np.ndarray, horizon: int) -> np.ndarray:
        errors = np.zeros((horizon, self.action_dim), dtype=float)
        return self.rollout(initial_state, errors)


def make_default_lqr_system() -> LQRSystem:
    """Return a stable, near-marginal two-state one-action system."""

    a_matrix = np.array(
        [
            [1.02, 0.15],
            [0.00, 0.98],
        ],
        dtype=float,
    )
    b_matrix = np.array(
        [
            [0.00],
            [0.12],
        ],
        dtype=float,
    )
    feedback = np.array([[-1.20, -1.10]], dtype=float)
    return LQRSystem(name="near_marginal_lqr_2d", A=a_matrix, B=b_matrix, K=feedback)


def make_directional_lqr_system() -> LQRSystem:
    """Return a stable three-state two-action system for directional AEP checks."""

    closed_loop = np.array(
        [
            [0.985, 0.120, 0.000],
            [0.000, 0.900, 0.080],
            [0.000, 0.000, 0.720],
        ],
        dtype=float,
    )
    b_matrix = np.array(
        [
            [0.85, 0.03],
            [0.10, 0.25],
            [0.02, 0.08],
        ],
        dtype=float,
    )
    feedback = np.zeros((2, 3), dtype=float)
    return LQRSystem(
        name="multi_input_directional_lqr_3d",
        A=closed_loop,
        B=b_matrix,
        K=feedback,
    )


def make_directional_lqr_actor_system(policy_gain: float = 1.0) -> LQRSystem:
    """Return the directional LQR system with a nonzero two-action policy.

    The existing directional diagnostic uses ``K = 0`` so the closed-loop map is
    the analytic matrix directly. For Gate 0 actor exports we need a nontrivial
    action field while preserving the same near-marginal closed-loop dynamics.
    This factory fixes a two-action feedback matrix ``K`` and solves
    ``A = A_cl - B K`` so that ``A + B K`` remains the directional system.
    """

    if policy_gain <= 0.0:
        raise ValueError("policy_gain must be positive")
    directional = make_directional_lqr_system()
    feedback = policy_gain * np.array(
        [
            [-0.55, 0.20, -0.10],
            [0.15, -0.45, 0.30],
        ],
        dtype=float,
    )
    a_matrix = directional.closed_loop_matrix - directional.B @ feedback
    return LQRSystem(
        name="multi_input_directional_lqr_actor_3d",
        A=a_matrix,
        B=directional.B,
        K=feedback,
    )
