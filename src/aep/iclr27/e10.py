"""Pure helpers for the prospective E10 Ant capability and force lock."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one runtime-lock file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_locked_runtime_files(
    config: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> list[dict[str, str]]:
    """Fail closed if any prospectively hashed runtime source has changed."""

    root = Path(repo_root)
    items = config.get("locked_runtime_files", [])
    if not items:
        raise ValueError("locked runtime file list must not be empty")
    observed: list[dict[str, str]] = []
    for item in items:
        raw_path = Path(item["path"])
        path = raw_path if raw_path.is_absolute() else root / raw_path
        if not path.is_file():
            raise FileNotFoundError(f"locked runtime file is missing: {path}")
        digest = sha256_file(path)
        if digest != item["sha256"]:
            raise ValueError(f"locked runtime file hash differs: {path}")
        observed.append({"path": str(raw_path), "sha256": digest})
    return observed


def seed_values(block: Mapping[str, Any]) -> tuple[int, ...]:
    """Expand one explicit or contiguous seed block."""

    if "values" in block:
        values = tuple(int(value) for value in block["values"])
    else:
        start = int(block["start"])
        count = int(block["count"])
        if count <= 0:
            raise ValueError("seed block count must be positive")
        values = tuple(range(start, start + count))
    if not values or any(value < 0 for value in values):
        raise ValueError("seed values must be non-empty and non-negative")
    if len(values) != len(set(values)):
        raise ValueError("seed values must be unique within a block")
    return values


def _require(
    condition: bool,
    message: str,
    checks: list[dict[str, Any]],
) -> None:
    checks.append({"check": message, "pass": bool(condition)})
    if not condition:
        raise ValueError(message)


def validate_lock(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate the parts of the E10 lock that must precede candidate training."""

    checks: list[dict[str, Any]] = []
    _require(
        config["status"] == "locked_not_started",
        "status is locked_not_started",
        checks,
    )
    _require(
        not bool(config["experiment_started"]),
        "experiment_started is false",
        checks,
    )
    _require(
        not bool(config["outcome_access"]["backend_outcomes_observed"]),
        "no E10 backend outcome has been observed",
        checks,
    )
    _require(
        not bool(config["outcome_access"]["backend_actions_allowed_during_policy_selection"]),
        "backend actions are prohibited during policy selection",
        checks,
    )
    _require(
        not bool(config["outcome_access"]["clae_allowed_during_policy_selection"]),
        "CLAE is prohibited during policy selection",
        checks,
    )

    policy = config["policy"]
    policy_seeds = seed_values(policy["training_seeds"])
    _require(len(policy_seeds) == 3, "exactly three policy seeds are locked", checks)
    _require(
        policy["algorithm"] == "stable_baselines3.SAC",
        "policy algorithm is stable_baselines3.SAC",
        checks,
    )
    _require(
        policy["checkpoint_rule"] == "final_checkpoint_only",
        "checkpoint rule is final_checkpoint_only",
        checks,
    )
    _require(
        int(policy["total_timesteps"]) == 1_000_000,
        "training budget is exactly one million steps",
        checks,
    )
    _require(
        int(policy["training_time_evaluation_episodes"]) == 0
        and int(policy["training_time_state_panel_count"]) == 0,
        "training-time candidate inspection is disabled",
        checks,
    )
    _require(
        policy["device"] == "cpu",
        "locked training and evaluation device is CPU",
        checks,
    )
    _require(
        config["environment"]["id"] == "Ant-v5",
        "environment is Ant-v5",
        checks,
    )
    environment = config["environment"]
    expected_environment_kwargs = {
        "forward_reward_weight": 1.0,
        "ctrl_cost_weight": 0.5,
        "contact_cost_weight": 0.0005,
        "healthy_reward": 1.0,
        "terminate_when_unhealthy": True,
        "healthy_z_range": [0.2, 1.0],
        "contact_force_range": [-1.0, 1.0],
        "reset_noise_scale": 0.1,
        "exclude_current_positions_from_observation": True,
        "include_cfrc_ext_in_observation": False,
    }
    _require(
        environment["kwargs"] == expected_environment_kwargs,
        "Ant-v5 reward, health, reset, and no-contact observation kwargs are locked",
        checks,
    )
    _require(
        int(environment["observation_dim"]) == 27 and int(environment["action_dim"]) == 8,
        "Ant-v5 observation and action dimensions are 27 and 8",
        checks,
    )
    _require(
        int(environment["episode_limit_steps"]) == 1000,
        "Ant-v5 episode limit is 1000 steps",
        checks,
    )

    reference = config["external_reference"]
    _require(
        int(reference["reported_training_steps"]) == int(policy["total_timesteps"])
        and int(reference["reported_policy_seed_count"]) == 3,
        "external reference matches the candidate budget and seed count",
        checks,
    )

    seed_blocks = {name: set(seed_values(block)) for name, block in config["seed_blocks"].items()}
    for name, values in seed_blocks.items():
        _require(
            not set(policy_seeds).intersection(values),
            f"policy training seeds and {name} seeds are disjoint",
            checks,
        )
    names = sorted(seed_blocks)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            _require(
                not seed_blocks[left_name].intersection(seed_blocks[right_name]),
                f"seed blocks {left_name} and {right_name} are disjoint",
                checks,
            )
    _require(
        len(seed_blocks["capability"]) == 100,
        "capability block contains 100 seeds",
        checks,
    )
    _require(
        len(seed_blocks["candidate_engineering"]) == 8,
        "candidate-engineering block contains 8 seeds",
        checks,
    )
    _require(
        len(seed_blocks["fp32_calibration"]) == 320,
        "FP32 calibration block contains 320 seeds",
        checks,
    )
    _require(
        len(seed_blocks["held_out"]) == 320,
        "held-out block contains 320 seeds",
        checks,
    )

    capability = config["capability_gates"]
    _require(
        int(capability["episode_count"]) == len(seed_blocks["capability"]),
        "capability episode count matches its seed block",
        checks,
    )
    _require(
        float(capability["return_mean_min"]) > 1000.0,
        "return gate exceeds accumulated unit healthy reward",
        checks,
    )
    derived_return_floor = (
        math.floor(0.5 * float(reference["reported_ant_v5_return_mean"]) / 500.0) * 500.0
    )
    _require(
        float(capability["return_mean_min"]) == derived_return_floor == 3000.0,
        "return gate matches the locked external-reference derivation",
        checks,
    )
    _require(
        float(capability["forward_progress_median_min_m"]) == 50.0,
        "median forward-progress gate is 50 metres",
        checks,
    )
    _require(
        0.0 <= float(capability["termination_rate_max"]) <= 0.05,
        "termination gate is at most 0.05",
        checks,
    )
    _require(
        int(capability["episode_length_median_min"]) >= 900,
        "median episode-length gate is at least 900",
        checks,
    )
    _require(
        0.0 <= float(capability["saturated_action_fraction_max"]) <= 0.10,
        "saturated-action gate is at most 0.10",
        checks,
    )
    _require(
        float(capability["normalized_action_abs_threshold"]) == 0.99,
        "scalar action-saturation threshold is 0.99",
        checks,
    )
    _require(
        int(capability["minimum_passing_policy_seeds"]) == 2,
        "at least two policy seeds must pass",
        checks,
    )

    force = config["force_calibration"]
    grid = tuple(float(value) for value in force["force_grid_newtons"])
    _require(
        bool(grid)
        and all(math.isfinite(value) and value > 0.0 for value in grid)
        and tuple(sorted(set(grid))) == grid,
        "force grid is finite, positive, unique, and increasing",
        checks,
    )
    directions = np.asarray(force["directions_xy"], dtype=np.float64)
    _require(
        directions.shape == (4, 2),
        "four two-dimensional force directions are locked",
        checks,
    )
    _require(
        len(force["direction_names"]) == 4,
        "four force-direction names are locked",
        checks,
    )
    _require(
        np.allclose(np.linalg.norm(directions, axis=1), 1.0),
        "force directions have unit norm",
        checks,
    )
    _require(
        len({tuple(row) for row in directions.tolist()}) == 4,
        "force directions are unique",
        checks,
    )
    _require(
        int(force["minimum_held_out_eligible"]) == 240,
        "held-out support gate is 240",
        checks,
    )
    _require(
        int(force["followup_steps"]) == 100,
        "force-calibration follow-up is 100 steps",
        checks,
    )
    _require(
        int(force["pulse_control_steps"]) == 1,
        "force pulse lasts exactly one control step",
        checks,
    )
    _require(
        int(force["force_onset_step"])
        + int(force["pulse_control_steps"])
        + int(force["followup_steps"])
        < int(environment["episode_limit_steps"]),
        "force onset and follow-up fit inside the episode limit",
        checks,
    )
    _require(
        0.0 < float(force["a0_snapshot_atol"]) <= 1e-9,
        "A0 snapshot tolerance is positive and at most 1e-9",
        checks,
    )
    _require(
        0.0 < float(force["a0_force_newtons"]) <= max(grid),
        "A0 qualification force is positive and within the locked grid maximum",
        checks,
    )
    return checks


def _assignment_digest(*, salt: str, phase: str, seed: int) -> bytes:
    payload = f"{salt}|{phase}|{seed}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def assign_balanced_directions(
    phase_by_seed: Mapping[int, str],
    *,
    direction_count: int,
    salt: str,
) -> dict[int, int]:
    """Assign directions with deterministic phase and global count balance.

    Every phase receives an equal base count in each direction. Any remainder
    is assigned to the currently least-filled global directions, with
    SHA-256-only tie breaking. This guarantees both within-phase and overall
    count imbalance of at most one without consulting a force outcome.
    """

    if direction_count <= 0:
        raise ValueError("direction_count must be positive")
    if not salt:
        raise ValueError("salt must not be empty")
    grouped: dict[str, list[int]] = defaultdict(list)
    for raw_seed, raw_phase in phase_by_seed.items():
        seed = int(raw_seed)
        phase = str(raw_phase)
        if seed < 0 or not phase:
            raise ValueError("phase assignments require non-negative seeds and non-empty phases")
        grouped[phase].append(seed)

    assignment: dict[int, int] = {}
    overall_counts = [0] * direction_count
    ordered_phases = sorted(
        grouped,
        key=lambda phase: (
            hashlib.sha256(f"{salt}|phase-order|{phase}".encode()).digest(),
            phase,
        ),
    )
    for phase in ordered_phases:
        ordered = sorted(
            grouped[phase],
            key=lambda seed: (_assignment_digest(salt=salt, phase=phase, seed=seed), seed),
        )
        base, remainder = divmod(len(ordered), direction_count)
        phase_counts = [base] * direction_count
        for direction in range(direction_count):
            overall_counts[direction] += base
        remainder_order = sorted(
            range(direction_count),
            key=lambda direction: (
                overall_counts[direction],
                hashlib.sha256(f"{salt}|phase-remainder|{phase}|{direction}".encode()).digest(),
                direction,
            ),
        )
        for direction in remainder_order[:remainder]:
            phase_counts[direction] += 1
            overall_counts[direction] += 1

        direction_order = sorted(
            range(direction_count),
            key=lambda direction: (
                hashlib.sha256(
                    f"{salt}|phase-direction-order|{phase}|{direction}".encode()
                ).digest(),
                direction,
            ),
        )
        slots: list[int] = []
        remaining = phase_counts.copy()
        while len(slots) < len(ordered):
            for direction in direction_order:
                if remaining[direction] > 0:
                    slots.append(direction)
                    remaining[direction] -= 1
        for seed, direction in zip(ordered, slots, strict=True):
            assignment[seed] = int(direction)
    return assignment


def direction_balance_summary(
    phase_by_seed: Mapping[int, str],
    assignment: Mapping[int, int],
    *,
    direction_count: int,
) -> dict[str, Any]:
    """Summarize within-phase and overall direction balance."""

    seeds = {int(seed) for seed in phase_by_seed}
    assigned_seeds = {int(seed) for seed in assignment}
    if seeds != assigned_seeds:
        raise ValueError("direction assignment must cover exactly the phase seeds")
    if any(
        int(direction) < 0 or int(direction) >= direction_count for direction in assignment.values()
    ):
        raise ValueError("direction assignment index is out of range")
    phase_counts: dict[str, list[int]] = {}
    for phase in sorted(set(phase_by_seed.values())):
        counts = [0] * direction_count
        for seed, seed_phase in phase_by_seed.items():
            if seed_phase == phase:
                counts[int(assignment[int(seed)])] += 1
        phase_counts[str(phase)] = counts
    imbalances = [max(counts) - min(counts) for counts in phase_counts.values() if counts]
    overall_counter = Counter(int(value) for value in assignment.values())
    overall = [overall_counter[index] for index in range(direction_count)]
    return {
        "phase_counts": phase_counts,
        "maximum_within_phase_imbalance": max(imbalances, default=0),
        "overall_counts": overall,
        "maximum_overall_direction_imbalance": max(overall, default=0) - min(overall, default=0),
        "all_directions_represented": all(count > 0 for count in overall),
    }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "p05": float(np.quantile(values, 0.05)),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
    }


def summarize_capability(
    episode_rows: Sequence[Mapping[str, Any]],
    gates: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the locked capability gates to one final policy checkpoint."""

    if not episode_rows:
        raise ValueError("capability evaluation requires episode rows")
    expected_count = int(gates["episode_count"])
    if len(episode_rows) != expected_count:
        raise ValueError(f"capability evaluation requires exactly {expected_count} episodes")
    returns = np.asarray([row["return"] for row in episode_rows], dtype=np.float64)
    lengths = np.asarray([row["length"] for row in episode_rows], dtype=np.float64)
    progress = np.asarray(
        [row["forward_progress_m"] for row in episode_rows],
        dtype=np.float64,
    )
    if (
        not np.all(np.isfinite(returns))
        or not np.all(np.isfinite(progress))
        or not np.all(np.isfinite(lengths))
        or np.any(lengths <= 0)
    ):
        raise ValueError("capability returns, progress, and positive lengths must be finite")
    saturated_count = int(sum(int(row["saturated_action_count"]) for row in episode_rows))
    action_count = int(sum(int(row["action_count"]) for row in episode_rows))
    if action_count <= 0 or saturated_count < 0 or saturated_count > action_count:
        raise ValueError("capability action and saturation counts are invalid")
    termination_rate = float(np.mean([bool(row["terminated"]) for row in episode_rows]))
    saturation_fraction = float(saturated_count / action_count)
    metrics = {
        "episode_count": len(episode_rows),
        "return_mean": float(np.mean(returns)),
        "return_quantiles": _quantiles(returns),
        "episode_length_mean": float(np.mean(lengths)),
        "episode_length_median": float(np.median(lengths)),
        "episode_length_quantiles": _quantiles(lengths),
        "termination_rate": termination_rate,
        "forward_progress_mean_m": float(np.mean(progress)),
        "forward_progress_median_m": float(np.median(progress)),
        "forward_progress_quantiles_m": _quantiles(progress),
        "saturated_action_count": saturated_count,
        "action_count": action_count,
        "saturated_action_fraction": saturation_fraction,
    }
    gate_results = {
        "return_mean": metrics["return_mean"] >= float(gates["return_mean_min"]),
        "forward_progress_median": metrics["forward_progress_median_m"]
        >= float(gates["forward_progress_median_min_m"]),
        "termination_rate": termination_rate <= float(gates["termination_rate_max"]),
        "episode_length_median": metrics["episode_length_median"]
        >= int(gates["episode_length_median_min"]),
        "saturated_action_fraction": saturation_fraction
        <= float(gates["saturated_action_fraction_max"]),
    }
    return {
        **metrics,
        "gate_results": gate_results,
        "passes_all_capability_gates": all(gate_results.values()),
    }


def choose_capability_candidate(
    policy_summaries: Iterable[Mapping[str, Any]],
    *,
    minimum_passing: int,
) -> dict[str, Any]:
    """Select the lowest passing seed without using margins or backend geometry."""

    summaries = list(policy_summaries)
    if len(summaries) != 3:
        raise ValueError("candidate selection requires exactly three policy summaries")
    seeds = [int(summary["policy_seed"]) for summary in summaries]
    if len(set(seeds)) != 3:
        raise ValueError("candidate policy seeds must be unique")
    if minimum_passing <= 0 or minimum_passing > 3:
        raise ValueError("minimum_passing must be between one and three")
    passing = sorted(
        int(summary["policy_seed"])
        for summary in summaries
        if bool(summary["passes_all_capability_gates"])
    )
    return {
        "passing_policy_seeds": passing,
        "passing_policy_count": len(passing),
        "minimum_passing_policy_seeds": int(minimum_passing),
        "plan_a_capability_pass": len(passing) >= int(minimum_passing),
        "selected_policy_seed": (int(passing[0]) if len(passing) >= int(minimum_passing) else None),
        "selection_rule": "lowest_seed_id_among_passing_final_checkpoints",
    }


def _bin(value: float, threshold: float) -> str:
    if value < -threshold:
        return "neg"
    if value > threshold:
        return "pos"
    return "mid"


def phase_descriptor(
    qpos: np.ndarray,
    qvel: np.ndarray,
    descriptor: Mapping[str, Any],
) -> str:
    """Return the fixed, outcome-blind gait phase descriptor."""

    qpos_arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
    qvel_arr = np.asarray(qvel, dtype=np.float64).reshape(-1)
    vertical_index = int(descriptor["vertical_velocity_qvel_index"])
    hip_indices = tuple(int(index) for index in descriptor["hip_qpos_indices"])
    hip_signs = np.asarray(descriptor["hip_qpos_signs"], dtype=np.float64)
    if vertical_index >= qvel_arr.size:
        raise ValueError("vertical velocity index exceeds qvel")
    if not hip_indices or max(hip_indices) >= qpos_arr.size:
        raise ValueError("hip qpos indices exceed qpos")
    if hip_signs.shape != (len(hip_indices),):
        raise ValueError("hip_qpos_signs must match hip_qpos_indices")
    diagonal_phase = float(np.dot(qpos_arr[list(hip_indices)], hip_signs))
    vertical = _bin(
        float(qvel_arr[vertical_index]),
        float(descriptor["vertical_velocity_threshold_mps"]),
    )
    diagonal = _bin(
        diagonal_phase,
        float(descriptor["diagonal_hip_threshold_rad"]),
    )
    return f"vz={vertical}|diag_hip={diagonal}"


def _normal_two_sided_power(
    *,
    effect: float,
    standard_error: float,
    alpha: float,
) -> float:
    if effect <= 0.0 or standard_error <= 0.0:
        raise ValueError("effect and standard_error must be positive")
    normal = NormalDist()
    critical = normal.inv_cdf(1.0 - alpha / 2.0)
    noncentral = effect / standard_error
    upper = 1.0 - normal.cdf(critical - noncentral)
    lower = normal.cdf(-critical - noncentral)
    return float(upper + lower)


def select_force(
    force_rows: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the locked admissibility and power-first force ranking."""

    if not force_rows:
        raise ValueError("force selection requires the complete fixed grid")
    alpha = float(calibration["alpha_first_holm"])
    rmst_effect = float(calibration["smallest_rmst_effect_steps"])
    incidence_effect = float(calibration["smallest_incidence_effect"])
    rmst_sds = tuple(float(value) for value in calibration["paired_rmst_sd_grid_steps"])
    discordance = tuple(float(value) for value in calibration["paired_discordance_grid"])
    minimum_survival = float(calibration["immediate_survival_rate_min"])
    prevalence_low, prevalence_high = (
        float(value) for value in calibration["crossing_prevalence_band"]
    )
    force_values = tuple(float(row["force_newtons"]) for row in force_rows)
    if len(force_values) != len(set(force_values)) or not all(
        math.isfinite(value) and value > 0.0 for value in force_values
    ):
        raise ValueError("force rows must have unique positive finite forces")
    if not (0.0 < alpha < 1.0):
        raise ValueError("force-selection alpha must lie between zero and one")

    ranked_rows: list[dict[str, Any]] = []
    for source in force_rows:
        row = dict(source)
        sample_size = int(row["immediate_survivor_count"])
        admissible = (
            float(row["immediate_survival_rate"]) >= minimum_survival
            and prevalence_low
            <= float(row["crossing_prevalence_among_survivors"])
            <= prevalence_high
            and int(row["maximum_within_phase_direction_imbalance"]) <= 1
            and int(row["maximum_overall_direction_imbalance"]) <= 1
            and bool(row["all_directions_represented"])
            and sample_size > 0
        )
        row["admissible"] = admissible
        if admissible:
            rmst_powers = {
                str(sd): _normal_two_sided_power(
                    effect=rmst_effect,
                    standard_error=sd / math.sqrt(sample_size),
                    alpha=alpha,
                )
                for sd in rmst_sds
            }
            incidence_powers = {
                str(fraction): _normal_two_sided_power(
                    effect=incidence_effect,
                    standard_error=math.sqrt(fraction / sample_size),
                    alpha=alpha,
                )
                for fraction in discordance
            }
            row["rmst_power_by_paired_sd"] = rmst_powers
            row["incidence_power_by_discordance"] = incidence_powers
            row["minimum_rmst_power"] = min(rmst_powers.values())
            row["minimum_incidence_power"] = min(incidence_powers.values())
        else:
            row["rmst_power_by_paired_sd"] = {}
            row["incidence_power_by_discordance"] = {}
            row["minimum_rmst_power"] = None
            row["minimum_incidence_power"] = None
        ranked_rows.append(row)

    admissible_rows = [row for row in ranked_rows if row["admissible"]]
    ordered = sorted(
        admissible_rows,
        key=lambda row: (
            -float(row["minimum_rmst_power"]),
            -float(row["minimum_incidence_power"]),
            abs(float(row["crossing_prevalence_among_survivors"]) - 0.50),
            float(row["force_newtons"]),
        ),
    )
    selected = ordered[0] if ordered else None
    for row in ranked_rows:
        row["selected"] = bool(
            selected is not None and float(row["force_newtons"]) == float(selected["force_newtons"])
        )
    return {
        "status": "force_selected" if selected is not None else "no_admissible_force_stop",
        "selected_force_newtons": (
            float(selected["force_newtons"]) if selected is not None else None
        ),
        "ranking_rule": [
            "largest_minimum_rmst_power",
            "largest_minimum_incidence_power",
            "crossing_prevalence_closest_to_0.50",
            "smaller_force",
        ],
        "force_rows": ranked_rows,
    }


_MUJOCO_ARRAY_FIELDS = (
    "qpos",
    "qvel",
    "act",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
    "userdata",
)


def _wrapper_chain(env: Any) -> list[Any]:
    wrappers = []
    current = env
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        wrappers.append(current)
        if not hasattr(current, "env"):
            break
        current = current.env
    return wrappers


def capture_mujoco_state(env: Any) -> dict[str, Any]:
    """Capture standard Gymnasium MuJoCo integration and wrapper state."""

    unwrapped = env.unwrapped
    data = unwrapped.data
    arrays = {
        name: np.copy(getattr(data, name)) for name in _MUJOCO_ARRAY_FIELDS if hasattr(data, name)
    }
    elapsed_steps = {
        depth: int(getattr(wrapper, "_elapsed_steps"))
        for depth, wrapper in enumerate(_wrapper_chain(env))
        if hasattr(wrapper, "_elapsed_steps")
    }
    rng_state = None
    rng = getattr(unwrapped, "np_random", None)
    if rng is not None and hasattr(rng, "bit_generator"):
        rng_state = copy.deepcopy(rng.bit_generator.state)
    return {
        "arrays": arrays,
        "time": float(data.time),
        "elapsed_steps": elapsed_steps,
        "rng_state": rng_state,
    }


def restore_mujoco_state(
    env: Any,
    snapshot: Mapping[str, Any],
    mujoco_module: Any,
) -> None:
    """Restore a state captured by :func:`capture_mujoco_state`."""

    unwrapped = env.unwrapped
    data = unwrapped.data
    arrays = snapshot["arrays"]
    for name, value in arrays.items():
        if name == "qacc_warmstart":
            continue
        getattr(data, name)[:] = value
    data.time = float(snapshot["time"])
    mujoco_module.mj_forward(unwrapped.model, data)
    if "qacc_warmstart" in arrays:
        data.qacc_warmstart[:] = arrays["qacc_warmstart"]
    wrappers = _wrapper_chain(env)
    for depth, value in snapshot["elapsed_steps"].items():
        wrapper = wrappers[int(depth)]
        wrapper._elapsed_steps = int(value)
    if snapshot["rng_state"] is not None:
        unwrapped.np_random.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
