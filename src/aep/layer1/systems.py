"""Analytic nonlinear control systems for Layer 1 AEP diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class AnalyticControlSystem:
    """Small protocol-like base class for controlled discrete-time systems."""

    name: str
    state_dim: int
    action_dim: int

    def sample_initial_states(self, rng: np.random.Generator, count: int) -> np.ndarray:
        raise NotImplementedError

    def policy(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def step(self, state: np.ndarray, action_error: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def analytic_jacobians(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return closed-loop Jacobians wrt state and injected action error."""

        raise NotImplementedError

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

    def analytic_jacobian_sequence(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        state_arr = np.asarray(states, dtype=float)
        horizon = state_arr.shape[0] - 1
        a_seq = np.zeros((horizon, self.state_dim, self.state_dim), dtype=float)
        b_seq = np.zeros((horizon, self.state_dim, self.action_dim), dtype=float)
        for t in range(horizon):
            a_seq[t], b_seq[t] = self.analytic_jacobians(state_arr[t])
        return a_seq, b_seq


@dataclass(frozen=True)
class PendulumSystem(AnalyticControlSystem):
    """Torque-controlled pendulum around the upright equilibrium."""

    dt: float = 0.02
    gravity_over_length: float = 9.81
    damping: float = 0.15
    torque_coeff: float = 1.0
    kp: float = 14.0
    kd: float = 3.0
    initial_theta_scale: float = 0.35
    initial_omega_scale: float = 0.70

    name: str = "pendulum_upright_pd"
    state_dim: int = 2
    action_dim: int = 1

    @property
    def feedback(self) -> np.ndarray:
        return np.array([[-self.kp, -self.kd]], dtype=float)

    def sample_initial_states(self, rng: np.random.Generator, count: int) -> np.ndarray:
        states = np.zeros((count, self.state_dim), dtype=float)
        states[:, 0] = rng.uniform(-self.initial_theta_scale, self.initial_theta_scale, size=count)
        states[:, 1] = rng.uniform(-self.initial_omega_scale, self.initial_omega_scale, size=count)
        return states

    def policy(self, state: np.ndarray) -> np.ndarray:
        return self.feedback @ np.asarray(state, dtype=float)

    def step(self, state: np.ndarray, action_error: np.ndarray | None = None) -> np.ndarray:
        theta, omega = np.asarray(state, dtype=float).reshape(self.state_dim)
        err = 0.0 if action_error is None else float(np.asarray(action_error, dtype=float)[0])
        torque = float(self.policy(np.array([theta, omega]))[0] + err)
        accel = (
            self.gravity_over_length * np.sin(theta)
            - self.damping * omega
            + self.torque_coeff * torque
        )
        omega_next = omega + self.dt * accel
        theta_next = theta + self.dt * omega_next
        return np.array([theta_next, omega_next], dtype=float)

    def analytic_jacobians(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta, _ = np.asarray(state, dtype=float).reshape(self.state_dim)
        k_theta = -self.kp
        k_omega = -self.kd
        accel_theta = self.gravity_over_length * np.cos(theta) + self.torque_coeff * k_theta
        accel_omega = -self.damping + self.torque_coeff * k_omega
        accel_error = self.torque_coeff

        omega_theta = self.dt * accel_theta
        omega_omega = 1.0 + self.dt * accel_omega
        theta_theta = 1.0 + self.dt * omega_theta
        theta_omega = self.dt * omega_omega

        a_mat = np.array(
            [
                [theta_theta, theta_omega],
                [omega_theta, omega_omega],
            ],
            dtype=float,
        )
        b_vec = np.array(
            [
                [self.dt * self.dt * accel_error],
                [self.dt * accel_error],
            ],
            dtype=float,
        )
        return a_mat, b_vec


@dataclass(frozen=True)
class CartpoleSystem(AnalyticControlSystem):
    """Force-controlled cartpole around the upright equilibrium."""

    dt: float = 0.02
    gravity: float = 9.81
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_length: float = 0.5
    k_x: float = 1.0
    k_x_dot: float = 2.0
    k_theta: float = 32.0
    k_theta_dot: float = 6.0
    initial_x_scale: float = 0.05
    initial_x_dot_scale: float = 0.05
    initial_theta_scale: float = 0.08
    initial_theta_dot_scale: float = 0.08

    name: str = "cartpole_upright_pd"
    state_dim: int = 4
    action_dim: int = 1

    @property
    def total_mass(self) -> float:
        return self.cart_mass + self.pole_mass

    @property
    def feedback(self) -> np.ndarray:
        return np.array(
            [[self.k_x, self.k_x_dot, self.k_theta, self.k_theta_dot]],
            dtype=float,
        )

    def sample_initial_states(self, rng: np.random.Generator, count: int) -> np.ndarray:
        states = np.zeros((count, self.state_dim), dtype=float)
        states[:, 0] = rng.uniform(-self.initial_x_scale, self.initial_x_scale, size=count)
        states[:, 1] = rng.uniform(-self.initial_x_dot_scale, self.initial_x_dot_scale, size=count)
        states[:, 2] = rng.uniform(-self.initial_theta_scale, self.initial_theta_scale, size=count)
        states[:, 3] = rng.uniform(
            -self.initial_theta_dot_scale,
            self.initial_theta_dot_scale,
            size=count,
        )
        return states

    def policy(self, state: np.ndarray) -> np.ndarray:
        return self.feedback @ np.asarray(state, dtype=float)

    def _accelerations(self, state: np.ndarray, force: float) -> tuple[float, float]:
        _, _, theta, theta_dot = np.asarray(state, dtype=float).reshape(self.state_dim)
        total_mass = self.total_mass
        polemass_length = self.pole_mass * self.half_length
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        temp = (force + polemass_length * theta_dot * theta_dot * sin_theta) / total_mass
        denom = self.half_length * (
            4.0 / 3.0 - self.pole_mass * cos_theta * cos_theta / total_mass
        )
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / denom
        x_acc = temp - polemass_length * theta_acc * cos_theta / total_mass
        return float(x_acc), float(theta_acc)

    def step(self, state: np.ndarray, action_error: np.ndarray | None = None) -> np.ndarray:
        state_arr = np.asarray(state, dtype=float).reshape(self.state_dim)
        err = 0.0 if action_error is None else float(np.asarray(action_error, dtype=float)[0])
        force = float(self.policy(state_arr)[0] + err)
        x_acc, theta_acc = self._accelerations(state_arr, force)
        x, x_dot, theta, theta_dot = state_arr
        return np.array(
            [
                x + self.dt * x_dot,
                x_dot + self.dt * x_acc,
                theta + self.dt * theta_dot,
                theta_dot + self.dt * theta_acc,
            ],
            dtype=float,
        )

    def _acceleration_partials(
        self,
        state: np.ndarray,
        force: float,
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        _, _, theta, theta_dot = np.asarray(state, dtype=float).reshape(self.state_dim)
        total_mass = self.total_mass
        polemass_length = self.pole_mass * self.half_length
        mass_ratio = self.pole_mass / total_mass
        length_mass_ratio = polemass_length / total_mass
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        temp = (force + polemass_length * theta_dot * theta_dot * sin_theta) / total_mass
        temp_theta = polemass_length * theta_dot * theta_dot * cos_theta / total_mass
        temp_theta_dot = 2.0 * polemass_length * theta_dot * sin_theta / total_mass
        temp_force = 1.0 / total_mass

        numer = self.gravity * sin_theta - cos_theta * temp
        denom = self.half_length * (4.0 / 3.0 - mass_ratio * cos_theta * cos_theta)
        numer_theta = self.gravity * cos_theta + sin_theta * temp - cos_theta * temp_theta
        numer_theta_dot = -cos_theta * temp_theta_dot
        numer_force = -cos_theta * temp_force
        denom_theta = 2.0 * self.half_length * mass_ratio * cos_theta * sin_theta

        theta_acc = numer / denom
        theta_acc_theta = (numer_theta * denom - numer * denom_theta) / (denom * denom)
        theta_acc_theta_dot = numer_theta_dot / denom
        theta_acc_force = numer_force / denom

        x_acc_theta = (
            temp_theta
            + length_mass_ratio * sin_theta * theta_acc
            - length_mass_ratio * cos_theta * theta_acc_theta
        )
        x_acc_theta_dot = temp_theta_dot - length_mass_ratio * cos_theta * theta_acc_theta_dot
        x_acc_force = temp_force - length_mass_ratio * cos_theta * theta_acc_force

        x_partials = np.array([0.0, 0.0, x_acc_theta, x_acc_theta_dot], dtype=float)
        theta_partials = np.array([0.0, 0.0, theta_acc_theta, theta_acc_theta_dot], dtype=float)
        return x_partials, x_acc_force, theta_partials, theta_acc_force

    def analytic_jacobians(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        state_arr = np.asarray(state, dtype=float).reshape(self.state_dim)
        force = float(self.policy(state_arr)[0])
        x_partials, x_force, theta_partials, theta_force = self._acceleration_partials(
            state_arr,
            force,
        )
        feedback = self.feedback.reshape(self.state_dim)
        x_closed = x_partials + x_force * feedback
        theta_closed = theta_partials + theta_force * feedback

        a_mat = np.array(
            [
                [1.0, self.dt, 0.0, 0.0],
                [
                    self.dt * x_closed[0],
                    1.0 + self.dt * x_closed[1],
                    self.dt * x_closed[2],
                    self.dt * x_closed[3],
                ],
                [0.0, 0.0, 1.0, self.dt],
                [
                    self.dt * theta_closed[0],
                    self.dt * theta_closed[1],
                    self.dt * theta_closed[2],
                    1.0 + self.dt * theta_closed[3],
                ],
            ],
            dtype=float,
        )
        b_vec = np.array(
            [
                [0.0],
                [self.dt * x_force],
                [0.0],
                [self.dt * theta_force],
            ],
            dtype=float,
        )
        return a_mat, b_vec


def make_nonlinear_layer1_systems() -> list[AnalyticControlSystem]:
    return [
        PendulumSystem(),
        CartpoleSystem(),
    ]
