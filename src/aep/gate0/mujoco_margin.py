"""MuJoCo closed-loop margin utilities for trained ReLU actors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MarginBins:
    """Closed-loop margin bin thresholds used before injection experiments."""

    contractive: float = 0.80
    near_marginal_low: float = 0.95
    near_marginal_high: float = 1.05


@dataclass(frozen=True)
class MuJoCoTaskSpec:
    """Task-specific observation reconstruction and boundary metadata."""

    family: str
    env_ids: tuple[str, ...]
    observation_dim: int
    qpos_dim: int
    qvel_dim: int
    qpos_without_root_dim: int
    qvel_observation_start: int
    healthy_z_range: tuple[float, float]
    healthy_angle_range: tuple[float, float]
    root_qpos_excluded_dim: int = 1
    qvel_observation_stop: int | None = None
    reconstruction_kind: str = "direct_qpos"
    health_boundary_kind: str = "z_angle"

    @property
    def qpos_observation_slice(self) -> slice:
        return slice(0, self.qpos_without_root_dim)

    @property
    def qvel_observation_slice(self) -> slice:
        stop = self.qvel_observation_stop
        return slice(self.qvel_observation_start, self.observation_dim if stop is None else stop)

    @property
    def has_finite_health_boundary(self) -> bool:
        """Whether this task exposes a finite physical termination boundary."""

        if self.health_boundary_kind == "inverted_double_pendulum_tip":
            return True
        ranges = (*self.healthy_z_range, *self.healthy_angle_range)
        return any(np.isfinite(value) for value in ranges)


def load_actor_parameters(path: str) -> dict[str, np.ndarray]:
    """Load `W{i}`/`b{i}` arrays from a saved actor weights NPZ."""

    with np.load(path, allow_pickle=False) as loaded:
        return {key: np.asarray(loaded[key], dtype=np.float64) for key in loaded.files}


def relu_mlp_forward_and_jacobian(
    observation: np.ndarray,
    parameters: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw actor output and `d action / d observation` for a ReLU MLP."""

    x = np.asarray(observation, dtype=np.float64).reshape(-1)
    jac = np.eye(x.shape[0], dtype=np.float64)
    layer_count = len([key for key in parameters if key.startswith("W")])
    if layer_count <= 0:
        raise ValueError("parameters must contain at least W0/b0")

    for layer_idx in range(layer_count):
        weight = np.asarray(parameters[f"W{layer_idx}"], dtype=np.float64)
        bias = np.asarray(parameters[f"b{layer_idx}"], dtype=np.float64)
        z = x @ weight + bias
        jac = jac @ weight
        if layer_idx < layer_count - 1:
            mask = z > 0.0
            z = np.where(mask, z, 0.0)
            jac = jac * mask[None, :]
        x = z
    return x.astype(np.float64), jac.T.astype(np.float64)


def clipped_relu_mlp_action(
    observation: np.ndarray,
    parameters: dict[str, np.ndarray],
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> np.ndarray:
    """Return externally clipped actor output for simulator rollout."""

    raw, _jac = relu_mlp_forward_and_jacobian(observation, parameters)
    return np.clip(raw, np.asarray(action_low, dtype=np.float64), np.asarray(action_high, dtype=np.float64))


WALKER2D_TASK = MuJoCoTaskSpec(
    family="walker2d",
    env_ids=("Walker2d-v5", "Walker2d-v4"),
    observation_dim=17,
    qpos_dim=9,
    qvel_dim=9,
    qpos_without_root_dim=8,
    qvel_observation_start=8,
    healthy_z_range=(0.8, 2.0),
    healthy_angle_range=(-1.0, 1.0),
)

HOPPER_TASK = MuJoCoTaskSpec(
    family="hopper",
    env_ids=("Hopper-v5", "Hopper-v4"),
    observation_dim=11,
    qpos_dim=6,
    qvel_dim=6,
    qpos_without_root_dim=5,
    qvel_observation_start=5,
    healthy_z_range=(0.7, float("inf")),
    healthy_angle_range=(-0.2, 0.2),
)

HALFCHEETAH_TASK = MuJoCoTaskSpec(
    family="halfcheetah",
    env_ids=("HalfCheetah-v5", "HalfCheetah-v4"),
    observation_dim=17,
    qpos_dim=9,
    qvel_dim=9,
    qpos_without_root_dim=8,
    qvel_observation_start=8,
    healthy_z_range=(float("-inf"), float("inf")),
    healthy_angle_range=(float("-inf"), float("inf")),
)

ANT_TASK = MuJoCoTaskSpec(
    family="ant",
    env_ids=("Ant-v5", "Ant-v4"),
    observation_dim=105,
    qpos_dim=15,
    qvel_dim=14,
    qpos_without_root_dim=13,
    qvel_observation_start=13,
    qvel_observation_stop=27,
    healthy_z_range=(0.2, 1.0),
    healthy_angle_range=(float("-inf"), float("inf")),
    root_qpos_excluded_dim=2,
    health_boundary_kind="z",
)

ANT_NO_CONTACT_TASK = MuJoCoTaskSpec(
    family="ant",
    env_ids=("Ant-v5", "Ant-v4"),
    observation_dim=27,
    qpos_dim=15,
    qvel_dim=14,
    qpos_without_root_dim=13,
    qvel_observation_start=13,
    qvel_observation_stop=27,
    healthy_z_range=(0.2, 1.0),
    healthy_angle_range=(float("-inf"), float("inf")),
    root_qpos_excluded_dim=2,
    health_boundary_kind="z",
)

HUMANOID_TASK = MuJoCoTaskSpec(
    family="humanoid",
    env_ids=("Humanoid-v5", "Humanoid-v4"),
    observation_dim=348,
    qpos_dim=24,
    qvel_dim=23,
    qpos_without_root_dim=22,
    qvel_observation_start=22,
    qvel_observation_stop=45,
    healthy_z_range=(1.0, 2.0),
    healthy_angle_range=(float("-inf"), float("inf")),
    root_qpos_excluded_dim=2,
    health_boundary_kind="z",
)

INVERTED_PENDULUM_TASK = MuJoCoTaskSpec(
    family="inverted_pendulum",
    env_ids=("InvertedPendulum-v5", "InvertedPendulum-v4"),
    observation_dim=4,
    qpos_dim=2,
    qvel_dim=2,
    qpos_without_root_dim=2,
    qvel_observation_start=2,
    healthy_z_range=(float("-inf"), float("inf")),
    healthy_angle_range=(-0.2, 0.2),
    root_qpos_excluded_dim=0,
    health_boundary_kind="angle",
)

INVERTED_DOUBLE_PENDULUM_TASK = MuJoCoTaskSpec(
    family="inverted_double_pendulum",
    env_ids=("InvertedDoublePendulum-v5", "InvertedDoublePendulum-v4"),
    observation_dim=9,
    qpos_dim=3,
    qvel_dim=3,
    qpos_without_root_dim=0,
    qvel_observation_start=5,
    qvel_observation_stop=8,
    healthy_z_range=(float("-inf"), float("inf")),
    healthy_angle_range=(float("-inf"), float("inf")),
    root_qpos_excluded_dim=0,
    reconstruction_kind="inverted_double_pendulum_sincos",
    health_boundary_kind="inverted_double_pendulum_tip",
)


def mujoco_task_from_env_id(env_id: str, observation_dim: int | None = None) -> MuJoCoTaskSpec:
    """Return the supported task spec for a Gymnasium MuJoCo env id."""

    normalized = str(env_id)
    for spec in (
        WALKER2D_TASK,
        HOPPER_TASK,
        HALFCHEETAH_TASK,
        ANT_TASK,
        ANT_NO_CONTACT_TASK,
        HUMANOID_TASK,
        INVERTED_PENDULUM_TASK,
        INVERTED_DOUBLE_PENDULUM_TASK,
    ):
        if normalized in spec.env_ids or normalized.lower().startswith(spec.family):
            if observation_dim is not None and int(observation_dim) != spec.observation_dim:
                continue
            return spec
    raise ValueError(
        f"unsupported MuJoCo task {env_id!r}; supported families are "
        "walker2d, hopper, halfcheetah, ant, humanoid, inverted_pendulum, "
        "and inverted_double_pendulum"
    )


def observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    env_id: str,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct MuJoCo qpos/qvel from Gymnasium observations.

    Gymnasium's Walker2d/Hopper observations exclude root x by default. The
    reconstructed qpos therefore inserts `root_x` into qpos[0] and maps the
    observed generalized coordinates into qpos[1:].
    """

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    task = mujoco_task_from_env_id(env_id, observation_dim=obs.shape[0])
    if obs.shape != (task.observation_dim,):
        raise ValueError(
            f"{task.family} observation must have shape ({task.observation_dim},), got {obs.shape}"
        )
    if task.reconstruction_kind == "inverted_double_pendulum_sincos":
        qpos = np.asarray(
            [
                obs[0],
                np.arctan2(obs[1], obs[3]),
                np.arctan2(obs[2], obs[4]),
            ],
            dtype=np.float64,
        )
    elif task.reconstruction_kind == "direct_qpos":
        qpos = np.zeros(task.qpos_dim, dtype=np.float64)
        if task.root_qpos_excluded_dim > 0:
            qpos[0] = float(root_x)
        qpos[task.root_qpos_excluded_dim :] = obs[task.qpos_observation_slice]
    else:
        raise ValueError(f"unknown reconstruction_kind={task.reconstruction_kind!r}")
    qvel = obs[task.qvel_observation_slice].astype(np.float64)
    if qvel.shape != (task.qvel_dim,):
        raise ValueError(f"{task.family} qvel reconstruction produced shape {qvel.shape}")
    return qpos, qvel


def walker2d_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Walker2d qpos/qvel from Gymnasium's 17D observation.

    Walker2d-v5 excludes the current root x-position from the observation by
    default, so the returned qpos uses `root_x` for that translationally
    invariant coordinate.
    """

    return observation_to_qpos_qvel(observation, env_id="Walker2d-v5", root_x=root_x)


def hopper_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Hopper qpos/qvel from Gymnasium's 11D observation."""

    return observation_to_qpos_qvel(observation, env_id="Hopper-v5", root_x=root_x)


def halfcheetah_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct HalfCheetah qpos/qvel from Gymnasium's 17D observation."""

    return observation_to_qpos_qvel(observation, env_id="HalfCheetah-v5", root_x=root_x)


def ant_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Ant qpos/qvel from Gymnasium's 105D or 27D observation."""

    return observation_to_qpos_qvel(observation, env_id="Ant-v5", root_x=root_x)


def ant_no_contact_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Ant qpos/qvel from the 27D no-contact-force observation."""

    return observation_to_qpos_qvel(observation, env_id="Ant-v5", root_x=root_x)


def humanoid_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
    root_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Humanoid qpos/qvel from Gymnasium's 348D observation."""

    qpos, qvel = observation_to_qpos_qvel(observation, env_id="Humanoid-v5", root_x=root_x)
    qpos[1] = float(root_y)
    return qpos, qvel


def observation_to_minimal_state(
    observation: np.ndarray,
    *,
    env_id: str,
    root_x: float = 0.0,
    root_y: float = 0.0,
) -> np.ndarray:
    """Return the root-invariant qpos/qvel state represented by an observation."""

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    task = mujoco_task_from_env_id(env_id, observation_dim=obs.shape[0])
    qpos, qvel = observation_to_qpos_qvel(obs, env_id=env_id, root_x=root_x)
    if task.root_qpos_excluded_dim > 1:
        qpos[1] = float(root_y)
    return np.concatenate(
        [qpos[task.root_qpos_excluded_dim :], qvel],
        axis=0,
    ).astype(np.float64)


def minimal_state_to_qpos_qvel(
    state: np.ndarray,
    *,
    env_id: str,
    observation_dim: int | None = None,
    root_x: float = 0.0,
    root_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a root-invariant qpos/qvel state into full MuJoCo qpos/qvel."""

    task = mujoco_task_from_env_id(env_id, observation_dim=observation_dim)
    x = np.asarray(state, dtype=np.float64).reshape(-1)
    qpos_observed_dim = task.qpos_dim - task.root_qpos_excluded_dim
    expected_dim = qpos_observed_dim + task.qvel_dim
    if x.shape != (expected_dim,):
        raise ValueError(
            f"{task.family} minimal state must have shape ({expected_dim},), got {x.shape}"
        )
    qpos = np.zeros(task.qpos_dim, dtype=np.float64)
    if task.root_qpos_excluded_dim > 0:
        qpos[0] = float(root_x)
    if task.root_qpos_excluded_dim > 1:
        qpos[1] = float(root_y)
    qpos[task.root_qpos_excluded_dim :] = x[:qpos_observed_dim]
    qvel = x[qpos_observed_dim:].astype(np.float64)
    return qpos, qvel


def inverted_pendulum_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct InvertedPendulum qpos/qvel from Gymnasium's 4D observation."""

    del root_x
    return observation_to_qpos_qvel(observation, env_id="InvertedPendulum-v5", root_x=0.0)


def inverted_double_pendulum_observation_to_qpos_qvel(
    observation: np.ndarray,
    *,
    root_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct InvertedDoublePendulum qpos/qvel from sin/cos observations."""

    del root_x
    return observation_to_qpos_qvel(observation, env_id="InvertedDoublePendulum-v5", root_x=0.0)


def inverted_double_pendulum_tip_height(observation: np.ndarray) -> float:
    """Return MuJoCo tip site height from InvertedDoublePendulum observations."""

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if obs.shape != (INVERTED_DOUBLE_PENDULUM_TASK.observation_dim,):
        raise ValueError(
            "inverted_double_pendulum observation must have shape "
            f"({INVERTED_DOUBLE_PENDULUM_TASK.observation_dim},), got {obs.shape}"
        )
    theta_1 = np.arctan2(obs[1], obs[3])
    theta_2 = np.arctan2(obs[2], obs[4])
    return float(0.6 * (np.cos(theta_1) + np.cos(theta_1 + theta_2)))


def health_boundary_distance(
    observation: np.ndarray,
    *,
    env_id: str,
) -> float:
    """Distance in observation coordinates to the nearest healthy boundary.

    HalfCheetah has no physical termination boundary in Gymnasium's standard
    task, so its distance is intentionally infinite. This keeps margin/Gate 0
    diagnostics reusable while preventing boundary-event claims for that task.
    """

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    task = mujoco_task_from_env_id(env_id, observation_dim=obs.shape[0])
    if obs.shape != (task.observation_dim,):
        raise ValueError(
            f"{task.family} observation must have shape ({task.observation_dim},), got {obs.shape}"
        )
    if not task.has_finite_health_boundary:
        return float("inf")
    if task.health_boundary_kind == "inverted_double_pendulum_tip":
        return inverted_double_pendulum_tip_height(obs) - 1.0
    z = float(obs[0])
    angle = float(obs[1])
    candidates = []
    if np.isfinite(task.healthy_z_range[0]):
        candidates.append(z - float(task.healthy_z_range[0]))
    if np.isfinite(task.healthy_z_range[1]):
        candidates.append(float(task.healthy_z_range[1]) - z)
    if np.isfinite(task.healthy_angle_range[0]):
        candidates.append(angle - float(task.healthy_angle_range[0]))
    if np.isfinite(task.healthy_angle_range[1]):
        candidates.append(float(task.healthy_angle_range[1]) - angle)
    return float(np.min(candidates))


def health_boundary_distances(
    observations: np.ndarray,
    *,
    env_id: str,
) -> np.ndarray:
    """Vectorized health-boundary distance for a state trajectory."""

    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim == 1:
        return np.asarray([health_boundary_distance(obs, env_id=env_id)], dtype=np.float64)
    return np.asarray([health_boundary_distance(row, env_id=env_id) for row in obs], dtype=np.float64)


def velocity_clip_hit_count(
    observation: np.ndarray,
    *,
    env_id: str,
    clip_value: float = 10.0,
) -> int:
    """Count observed qvel dimensions that hit Gymnasium's default clip value."""

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    task = mujoco_task_from_env_id(env_id, observation_dim=obs.shape[0])
    if obs.shape != (task.observation_dim,):
        raise ValueError(
            f"{task.family} observation must have shape ({task.observation_dim},), got {obs.shape}"
        )
    qvel = obs[task.qvel_observation_slice]
    return int(np.sum(np.isclose(np.abs(qvel), float(clip_value))))


def finite_difference_jacobian(
    step_fn: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    *,
    fd_step: float,
) -> np.ndarray:
    """Central-difference Jacobian of an observation-space step function."""

    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if fd_step <= 0.0:
        raise ValueError("fd_step must be positive")
    base_out = np.asarray(step_fn(obs), dtype=np.float64).reshape(-1)
    jac = np.zeros((base_out.shape[0], obs.shape[0]), dtype=np.float64)
    for dim in range(obs.shape[0]):
        offset = np.zeros_like(obs)
        offset[dim] = fd_step
        plus = np.asarray(step_fn(obs + offset), dtype=np.float64).reshape(-1)
        minus = np.asarray(step_fn(obs - offset), dtype=np.float64).reshape(-1)
        jac[:, dim] = (plus - minus) / (2.0 * fd_step)
    return jac


def spectral_radius(matrix: np.ndarray) -> float:
    """Return max absolute eigenvalue."""

    eigvals = np.linalg.eigvals(np.asarray(matrix, dtype=np.float64))
    return float(np.max(np.abs(eigvals)))


def spectral_norm(matrix: np.ndarray) -> float:
    """Return largest singular value."""

    return float(np.linalg.norm(np.asarray(matrix, dtype=np.float64), ord=2))


def summarize_values(values: np.ndarray) -> dict[str, float]:
    """Return compact distribution statistics."""

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            "count": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p05": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def margin_bin_counts(radii: np.ndarray, bins: MarginBins | None = None) -> dict[str, int]:
    """Count local radii in pre-registered regime bins."""

    cfg = bins or MarginBins()
    arr = np.asarray(radii, dtype=np.float64).reshape(-1)
    return {
        "contractive": int(np.sum(arr < cfg.contractive)),
        "intermediate": int(np.sum((arr >= cfg.contractive) & (arr < cfg.near_marginal_low))),
        "near_marginal": int(
            np.sum((arr >= cfg.near_marginal_low) & (arr <= cfg.near_marginal_high))
        ),
        "unstable": int(np.sum(arr > cfg.near_marginal_high)),
    }


def monodromy_equivalent_radii(
    jacobians: np.ndarray,
    state_ids: np.ndarray,
    episode_ids: np.ndarray,
    timesteps: np.ndarray,
    *,
    window: int,
) -> np.ndarray:
    """Return per-step equivalent spectral radii for consecutive windows."""

    if window <= 0:
        raise ValueError("window must be positive")
    jacs = np.asarray(jacobians, dtype=np.float64)
    ids = np.asarray(state_ids, dtype=np.int64).reshape(-1)
    episodes = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    ts = np.asarray(timesteps, dtype=np.int64).reshape(-1)
    if jacs.shape[0] != ids.shape[0] or ids.shape != episodes.shape or ids.shape != ts.shape:
        raise ValueError("jacobians, state_ids, episode_ids, and timesteps must share length")

    id_to_row = {int(state_id): idx for idx, state_id in enumerate(ids)}
    radii: list[float] = []
    for start_idx, state_id in enumerate(ids):
        rows = []
        valid = True
        for offset in range(window):
            row_idx = id_to_row.get(int(state_id + offset))
            if row_idx is None:
                valid = False
                break
            if episodes[row_idx] != episodes[start_idx] or ts[row_idx] != ts[start_idx] + offset:
                valid = False
                break
            rows.append(row_idx)
        if not valid:
            continue
        product = np.eye(jacs.shape[1], dtype=np.float64)
        for row_idx in rows:
            product = jacs[row_idx] @ product
        radii.append(spectral_radius(product) ** (1.0 / float(window)))
    return np.asarray(radii, dtype=np.float64)
