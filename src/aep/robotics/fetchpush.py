"""Fetch goal-conditioned observation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def register_gymnasium_robotics_envs() -> None:
    """Register Gymnasium-Robotics environments with Gymnasium."""

    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)


def flatten_fetch_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
    """Return the actor input used for Fetch tasks: observation plus desired goal."""

    base = np.asarray(observation["observation"], dtype=np.float32).reshape(-1)
    goal = np.asarray(observation["desired_goal"], dtype=np.float32).reshape(-1)
    return np.concatenate([base, goal], axis=0).astype(np.float32)


def fetch_goal_distance(observation: dict[str, np.ndarray]) -> float:
    """Euclidean achieved-goal to desired-goal distance."""

    achieved = np.asarray(observation["achieved_goal"], dtype=np.float64).reshape(-1)
    desired = np.asarray(observation["desired_goal"], dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(achieved - desired))


def _fetch_goal_flatten_wrapper_base() -> type[Any]:
    import gymnasium as gym

    return gym.ObservationWrapper


class FetchGoalFlattenObservation(_fetch_goal_flatten_wrapper_base()):
    """Observation wrapper that exposes `[observation, desired_goal]` as a Box."""

    def __init__(self, env: Any) -> None:
        import gymnasium as gym

        super().__init__(env)
        self._gym = gym
        sample = env.observation_space
        obs_space = sample["observation"]
        goal_space = sample["desired_goal"]
        obs_dim = int(np.prod(obs_space.shape))
        goal_dim = int(np.prod(goal_space.shape))
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim + goal_dim,),
            dtype=np.float32,
        )

    def observation(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        return flatten_fetch_observation(observation)


def make_fetch_goal_env(env_id: str, **env_kwargs: Any) -> Any:
    """Create a Fetch goal env with the flat actor-input wrapper."""

    import gymnasium as gym

    register_gymnasium_robotics_envs()
    return FetchGoalFlattenObservation(gym.make(env_id, **env_kwargs))


def make_fetchpush_env(env_id: str, **env_kwargs: Any) -> Any:
    """Backward-compatible alias for the generic Fetch goal wrapper."""

    return make_fetch_goal_env(env_id, **env_kwargs)


def snapshot_fetch_state(env: Any) -> dict[str, np.ndarray]:
    """Capture MuJoCo state needed to revisit a Fetch rollout state."""

    unwrapped = env.unwrapped
    return {
        "qpos": np.asarray(unwrapped.data.qpos, dtype=np.float64).copy(),
        "qvel": np.asarray(unwrapped.data.qvel, dtype=np.float64).copy(),
        "goal": np.asarray(unwrapped.goal, dtype=np.float64).copy(),
    }
