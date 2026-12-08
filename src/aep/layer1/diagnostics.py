"""Layer 1 diagnostic runners."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aep.layer1.aep import (
    action_reachability_gramians,
    aep_value,
    coherent_terminal_energy,
    finite_difference_closed_loop_jacobians,
    gramian_alignment_score,
    predicted_terminal_delta,
    r2_score,
    spearman_correlation,
    terminal_error_maps,
)
from aep.layer1.lqr import LQRSystem, make_default_lqr_system, make_directional_lqr_system
from aep.layer1.systems import AnalyticControlSystem, make_nonlinear_layer1_systems


@dataclass(frozen=True)
class LQRDiagnosticConfig:
    """Configuration for the first Layer 1 LQR dry run."""

    num_trajectories: int = 128
    horizon: int = 40
    seed: int = 0
    fd_step: float = 1.0e-5
    state_scale: float = 1.0
    min_pulse_magnitude: float = 1.0e-4
    max_pulse_magnitude: float = 1.0e-2
    tiny_aep_floor: float = 1.0e-18
    output_dir: str = "runs/layer1_lqr_diagnostic"

    def validate(self) -> None:
        if self.num_trajectories <= 0:
            raise ValueError("num_trajectories must be positive")
        if self.horizon <= 1:
            raise ValueError("horizon must be greater than 1")
        if self.fd_step <= 0.0:
            raise ValueError("fd_step must be positive")
        if self.state_scale <= 0.0:
            raise ValueError("state_scale must be positive")
        if not (0.0 < self.min_pulse_magnitude <= self.max_pulse_magnitude):
            raise ValueError("pulse magnitudes must be positive and ordered")


@dataclass(frozen=True)
class LQRDirectionalDiagnosticConfig:
    """Configuration for multi-input LQR directional and coherence checks."""

    horizon: int = 40
    pulse_magnitude: float = 1.0e-3
    field_magnitude: float = 1.0e-3
    tiny_aep_floor: float = 1.0e-20
    output_dir: str = "runs/layer1_lqr_directional_diagnostic"

    def validate(self) -> None:
        if self.horizon <= 1:
            raise ValueError("horizon must be greater than 1")
        if self.pulse_magnitude <= 0.0:
            raise ValueError("pulse_magnitude must be positive")
        if self.field_magnitude <= 0.0:
            raise ValueError("field_magnitude must be positive")
        if self.tiny_aep_floor <= 0.0:
            raise ValueError("tiny_aep_floor must be positive")


@dataclass(frozen=True)
class NonlinearDiagnosticConfig:
    """Configuration for nonlinear Layer 1 analytic-vs-FD diagnostics."""

    num_trajectories: int = 128
    horizon: int = 80
    seed: int = 1
    fd_steps: tuple[float, ...] = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)
    selected_fd_step: float = 1.0e-5
    min_pulse_magnitude: float = 1.0e-5
    max_pulse_magnitude: float = 5.0e-4
    tiny_aep_floor: float = 1.0e-20
    output_dir: str = "runs/layer1_nonlinear_diagnostics"

    def validate(self) -> None:
        if self.num_trajectories <= 0:
            raise ValueError("num_trajectories must be positive")
        if self.horizon <= 1:
            raise ValueError("horizon must be greater than 1")
        if not self.fd_steps:
            raise ValueError("at least one fd_step is required")
        if any(step <= 0.0 for step in self.fd_steps):
            raise ValueError("all fd_steps must be positive")
        if self.selected_fd_step not in self.fd_steps:
            raise ValueError("selected_fd_step must be listed in fd_steps")
        if not (0.0 < self.min_pulse_magnitude <= self.max_pulse_magnitude):
            raise ValueError("pulse magnitudes must be positive and ordered")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return proc.stdout.strip()


def _draw_log_uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    log_low = math.log(low)
    log_high = math.log(high)
    return np.exp(rng.uniform(log_low, log_high, size=size))


def _metric_pass(summary: dict[str, float | int | bool]) -> dict[str, bool]:
    return {
        "lqr_exact_check": bool(summary["terminal_delta_r2"] >= 0.95),
        "analytic_rank_check": bool(summary["spearman_aep_analytic_vs_terminal_energy"] >= 0.85),
        "fd_rank_check": bool(summary["spearman_aep_fd_vs_aep_analytic"] >= 0.85),
        "fd_relative_error_check": bool(summary["median_relative_aep_fd_error"] <= 0.25),
    }


def run_lqr_diagnostic(
    config: LQRDiagnosticConfig | None = None,
    system: LQRSystem | None = None,
) -> dict[str, Any]:
    """Run an exact LQR diagnostic and write first-milestone artifacts."""

    cfg = config or LQRDiagnosticConfig()
    cfg.validate()
    lqr = system or make_default_lqr_system()
    rng = np.random.default_rng(cfg.seed)

    n = cfg.num_trajectories
    horizon = cfg.horizon
    action_dim = lqr.action_dim
    state_dim = lqr.state_dim

    initial_states = rng.normal(loc=0.0, scale=cfg.state_scale, size=(n, state_dim))
    pulse_steps = rng.integers(low=0, high=horizon, size=n)
    pulse_magnitudes = _draw_log_uniform(
        rng,
        cfg.min_pulse_magnitude,
        cfg.max_pulse_magnitude,
        n,
    )
    pulse_signs = rng.choice(np.array([-1.0, 1.0]), size=n)

    nominal_states = np.zeros((n, horizon + 1, state_dim), dtype=float)
    perturbed_states = np.zeros((n, horizon + 1, state_dim), dtype=float)
    action_errors = np.zeros((n, horizon, action_dim), dtype=float)
    true_terminal_delta = np.zeros((n, state_dim), dtype=float)
    predicted_delta_analytic = np.zeros((n, state_dim), dtype=float)
    predicted_delta_fd = np.zeros((n, state_dim), dtype=float)
    metrics: list[dict[str, Any]] = []

    a_analytic = np.repeat(lqr.closed_loop_matrix[None, :, :], horizon, axis=0)
    b_analytic = np.repeat(lqr.B[None, :, :], horizon, axis=0)
    h_analytic = terminal_error_maps(a_analytic, b_analytic)
    first_h_fd = None

    for idx in range(n):
        errors = np.zeros((horizon, action_dim), dtype=float)
        errors[pulse_steps[idx], 0] = pulse_signs[idx] * pulse_magnitudes[idx]
        action_errors[idx] = errors

        nominal = lqr.nominal_rollout(initial_states[idx], horizon)
        perturbed = lqr.rollout(initial_states[idx], errors)
        nominal_states[idx] = nominal
        perturbed_states[idx] = perturbed

        a_fd, b_fd = finite_difference_closed_loop_jacobians(
            lqr.step,
            nominal,
            action_dim=action_dim,
            fd_step=cfg.fd_step,
        )
        h_fd = terminal_error_maps(a_fd, b_fd)
        if first_h_fd is None:
            first_h_fd = h_fd.copy()

        true_delta = perturbed[-1] - nominal[-1]
        pred_analytic = predicted_terminal_delta(h_analytic, errors)
        pred_fd = predicted_terminal_delta(h_fd, errors)
        aep_analytic = aep_value(h_analytic, errors)
        aep_fd = aep_value(h_fd, errors)
        terminal_energy = float(np.dot(true_delta, true_delta))
        rel_error = abs(aep_fd - aep_analytic) / max(abs(aep_analytic), cfg.tiny_aep_floor)

        true_terminal_delta[idx] = true_delta
        predicted_delta_analytic[idx] = pred_analytic
        predicted_delta_fd[idx] = pred_fd

        metrics.append(
            {
                "trajectory_id": idx,
                "pulse_step": int(pulse_steps[idx]),
                "pulse_magnitude": float(pulse_magnitudes[idx]),
                "pulse_sign": float(pulse_signs[idx]),
                "aep_analytic": aep_analytic,
                "aep_fd": aep_fd,
                "terminal_deviation_energy": terminal_energy,
                "relative_aep_fd_error": rel_error,
                "action_mse": float(np.mean(errors * errors)),
                "max_action_error": float(np.max(np.abs(errors))),
            }
        )

    aep_analytic_values = np.array([m["aep_analytic"] for m in metrics], dtype=float)
    aep_fd_values = np.array([m["aep_fd"] for m in metrics], dtype=float)
    terminal_energy_values = np.array([m["terminal_deviation_energy"] for m in metrics], dtype=float)
    relative_errors = np.array([m["relative_aep_fd_error"] for m in metrics], dtype=float)
    non_tiny = aep_analytic_values > cfg.tiny_aep_floor

    summary: dict[str, Any] = {
        "system": lqr.name,
        "num_trajectories": n,
        "horizon": horizon,
        "seed": cfg.seed,
        "fd_step": cfg.fd_step,
        "spectral_radius": lqr.spectral_radius,
        "terminal_delta_r2": r2_score(true_terminal_delta, predicted_delta_analytic),
        "terminal_delta_fd_r2": r2_score(true_terminal_delta, predicted_delta_fd),
        "spearman_aep_analytic_vs_terminal_energy": spearman_correlation(
            aep_analytic_values,
            terminal_energy_values,
        ),
        "spearman_aep_fd_vs_terminal_energy": spearman_correlation(
            aep_fd_values,
            terminal_energy_values,
        ),
        "spearman_aep_fd_vs_aep_analytic": spearman_correlation(
            aep_fd_values,
            aep_analytic_values,
        ),
        "median_relative_aep_fd_error": float(np.median(relative_errors[non_tiny])),
        "max_relative_aep_fd_error": float(np.max(relative_errors[non_tiny])),
    }
    pass_checks = _metric_pass(summary)
    summary["pass_checks"] = pass_checks
    summary["overall_pass"] = all(pass_checks.values())

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": output_dir.name,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "layer1_lqr_analytic_fd_diagnostic",
        "config": asdict(cfg),
        "system": {
            "name": lqr.name,
            "A": lqr.A,
            "B": lqr.B,
            "K": lqr.K,
            "closed_loop_matrix": lqr.closed_loop_matrix,
            "spectral_radius": lqr.spectral_radius,
        },
    }

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    np.savez(
        output_dir / "states.npz",
        initial_states=initial_states,
        nominal_states=nominal_states,
        perturbed_states=perturbed_states,
        action_errors=action_errors,
        pulse_steps=pulse_steps,
        true_terminal_delta=true_terminal_delta,
        predicted_delta_analytic=predicted_delta_analytic,
        predicted_delta_fd=predicted_delta_fd,
    )
    np.savez(
        output_dir / "jacobians.npz",
        A_analytic=a_analytic,
        B_analytic=b_analytic,
        H_analytic=h_analytic,
        H_fd=first_h_fd if first_h_fd is not None else np.empty((0,)),
        fd_step=np.array([cfg.fd_step], dtype=float),
    )
    analysis_lines = [
        "# Layer 1 LQR Diagnostic",
        "",
        f"- system: `{lqr.name}`",
        f"- trajectories: {n}",
        f"- horizon: {horizon}",
        f"- spectral radius: {summary['spectral_radius']:.6f}",
        f"- terminal_delta_r2: {summary['terminal_delta_r2']:.12f}",
        "- spearman AEP analytic vs terminal energy: "
        f"{summary['spearman_aep_analytic_vs_terminal_energy']:.12f}",
        f"- spearman AEP FD vs analytic: {summary['spearman_aep_fd_vs_aep_analytic']:.12f}",
        f"- median relative FD AEP error: {summary['median_relative_aep_fd_error']:.12e}",
        f"- overall pass: {summary['overall_pass']}",
        "",
        "## Verdict",
        "",
        "Pass." if summary["overall_pass"] else "Fail. Inspect summary.json before moving on.",
        "",
    ]
    (output_dir / "analysis_summary.md").write_text("\n".join(analysis_lines), encoding="utf-8")

    return {
        "summary": summary,
        "metrics": metrics,
        "output_dir": str(output_dir),
    }


def _continuous_eigenvectors(gramians: np.ndarray, eigen_index: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros(gramians.shape[0], dtype=float)
    vectors = np.zeros((gramians.shape[0], gramians.shape[1]), dtype=float)
    previous: np.ndarray | None = None
    for t, gramian in enumerate(gramians):
        eigvals, eigvecs = np.linalg.eigh(gramian)
        vector = eigvecs[:, eigen_index]
        if previous is not None and float(np.dot(previous, vector)) < 0.0:
            vector = -vector
        values[t] = eigvals[eigen_index]
        vectors[t] = vector
        previous = vector
    return values, vectors


def _evaluate_lqr_error_sequence(
    lqr: LQRSystem,
    h_maps: np.ndarray,
    errors: np.ndarray,
    *,
    sequence_id: str,
    condition: str,
    kind: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    horizon = errors.shape[0]
    initial_state = np.zeros(lqr.state_dim, dtype=float)
    nominal = lqr.nominal_rollout(initial_state, horizon)
    perturbed = lqr.rollout(initial_state, errors)
    true_delta = perturbed[-1] - nominal[-1]
    pred_delta = predicted_terminal_delta(h_maps, errors)
    gramians = action_reachability_gramians(h_maps)
    squared_norms = np.einsum("ta,ta->t", errors, errors)
    isotropic_aep = float(
        np.sum(squared_norms * np.trace(gramians, axis1=1, axis2=2) / errors.shape[1])
    )
    terminal_energy = float(np.dot(true_delta, true_delta))
    row: dict[str, Any] = {
        "sequence_id": sequence_id,
        "condition": condition,
        "kind": kind,
        "action_mse": float(np.mean(errors * errors)),
        "max_action_error": float(np.max(np.abs(errors))),
        "incoherent_aep": aep_value(h_maps, errors),
        "coherent_terminal_energy": coherent_terminal_energy(h_maps, errors),
        "terminal_deviation_energy": terminal_energy,
        "isotropic_aep": isotropic_aep,
        "gramian_alignment": gramian_alignment_score(h_maps, errors),
        "predicted_delta_error_norm": float(np.linalg.norm(true_delta - pred_delta)),
        "nonzero_error_steps": int(np.count_nonzero(np.linalg.norm(errors, axis=1) > 0.0)),
    }
    if isotropic_aep > 0.0:
        row["directional_gain"] = terminal_energy / isotropic_aep
    else:
        row["directional_gain"] = float("nan")
    if metadata:
        row.update(metadata)
    return row


def _best_cancellation_pair(
    h_maps: np.ndarray,
    gramians: np.ndarray,
    magnitude: float,
) -> dict[str, Any]:
    horizon = h_maps.shape[0]
    best: dict[str, Any] | None = None
    for first_step in range(horizon - 1):
        _, eigvecs = np.linalg.eigh(gramians[first_step])
        first_error = magnitude * eigvecs[:, -1]
        first_effect = h_maps[first_step] @ first_error
        first_norm = float(np.linalg.norm(first_effect))
        if first_norm == 0.0:
            continue
        for second_step in range(first_step + 1, horizon):
            second_error = np.linalg.pinv(h_maps[second_step]) @ (-first_effect)
            residual = first_effect + h_maps[second_step] @ second_error
            residual_ratio = float(np.linalg.norm(residual) / first_norm)
            candidate = {
                "residual_ratio": residual_ratio,
                "first_step": first_step,
                "second_step": second_step,
                "first_error": first_error,
                "second_error": second_error,
                "second_norm_ratio": float(np.linalg.norm(second_error) / np.linalg.norm(first_error)),
            }
            if best is None or residual_ratio < best["residual_ratio"]:
                best = candidate
    if best is None:
        raise ValueError("could not construct cancellation pair")
    return best


def _directional_pass(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "multi_input_check": bool(summary["action_dim"] >= 2),
        "pulse_direction_check": bool(summary["median_pulse_top_bottom_terminal_ratio"] >= 5.0),
        "pulse_alignment_check": bool(summary["min_pulse_top_bottom_alignment_ratio"] >= 5.0),
        "full_field_direction_check": bool(summary["full_field_terminal_ratio_top_vs_rotated"] >= 5.0),
        "coherent_exact_check": bool(summary["coherent_terminal_r2"] >= 0.999999),
        "cancellation_cross_term_check": bool(summary["cancellation_incoherent_to_coherent_ratio"] >= 1.0e6),
    }


def run_lqr_directional_diagnostic(
    config: LQRDirectionalDiagnosticConfig | None = None,
    system: LQRSystem | None = None,
) -> dict[str, Any]:
    """Run the multi-input LQR directional-alignment and coherence diagnostic."""

    cfg = config or LQRDirectionalDiagnosticConfig()
    cfg.validate()
    lqr = system or make_directional_lqr_system()
    if lqr.action_dim < 2:
        raise ValueError("directional LQR diagnostic requires action_dim >= 2")

    horizon = cfg.horizon
    action_dim = lqr.action_dim
    a_seq = np.repeat(lqr.closed_loop_matrix[None, :, :], horizon, axis=0)
    b_seq = np.repeat(lqr.B[None, :, :], horizon, axis=0)
    h_maps = terminal_error_maps(a_seq, b_seq)
    gramians = action_reachability_gramians(h_maps)
    eigvals = np.linalg.eigvalsh(gramians)
    top_values, top_vectors = _continuous_eigenvectors(gramians, -1)
    bottom_values, bottom_vectors = _continuous_eigenvectors(gramians, 0)

    rows: list[dict[str, Any]] = []
    action_errors: dict[str, np.ndarray] = {}

    for step in range(horizon):
        for condition, vectors, eigen_values in (
            ("top_aligned", top_vectors, top_values),
            ("alignment_rotated", bottom_vectors, bottom_values),
        ):
            errors = np.zeros((horizon, action_dim), dtype=float)
            errors[step] = cfg.pulse_magnitude * vectors[step]
            sequence_id = f"pulse_step_{step:03d}_{condition}"
            action_errors[sequence_id] = errors
            rows.append(
                _evaluate_lqr_error_sequence(
                    lqr,
                    h_maps,
                    errors,
                    sequence_id=sequence_id,
                    condition=condition,
                    kind="single_pulse",
                    metadata={
                        "pulse_step": int(step),
                        "selected_eigenvalue": float(eigen_values[step]),
                        "gramian_trace": float(np.trace(gramians[step])),
                        "gramian_condition_number": float(
                            eigvals[step, -1] / max(eigvals[step, 0], cfg.tiny_aep_floor)
                        ),
                    },
                )
            )

    for condition, vectors in (
        ("top_aligned", top_vectors),
        ("alignment_rotated", bottom_vectors),
    ):
        errors = cfg.field_magnitude * vectors
        sequence_id = f"full_horizon_{condition}"
        action_errors[sequence_id] = errors
        rows.append(
            _evaluate_lqr_error_sequence(
                lqr,
                h_maps,
                errors,
                sequence_id=sequence_id,
                condition=condition,
                kind="full_horizon_field",
                metadata={
                    "pulse_step": None,
                    "gramian_trace": float(np.mean(np.trace(gramians, axis1=1, axis2=2))),
                    "gramian_condition_number": float(
                        np.median(eigvals[:, -1] / np.maximum(eigvals[:, 0], cfg.tiny_aep_floor))
                    ),
                },
            )
        )

    cancellation = _best_cancellation_pair(h_maps, gramians, cfg.pulse_magnitude)
    cancel_errors = np.zeros((horizon, action_dim), dtype=float)
    cancel_errors[cancellation["first_step"]] = cancellation["first_error"]
    cancel_errors[cancellation["second_step"]] = cancellation["second_error"]
    reinforce_errors = np.zeros((horizon, action_dim), dtype=float)
    reinforce_errors[cancellation["first_step"]] = cancellation["first_error"]
    reinforce_errors[cancellation["second_step"]] = -cancellation["second_error"]
    for condition, errors in (
        ("cross_time_cancelling", cancel_errors),
        ("cross_time_reinforcing", reinforce_errors),
    ):
        sequence_id = condition
        action_errors[sequence_id] = errors
        rows.append(
            _evaluate_lqr_error_sequence(
                lqr,
                h_maps,
                errors,
                sequence_id=sequence_id,
                condition=condition,
                kind="coherence_probe",
                metadata={
                    "first_step": int(cancellation["first_step"]),
                    "second_step": int(cancellation["second_step"]),
                    "cancellation_residual_ratio": float(cancellation["residual_ratio"]),
                    "second_error_norm_ratio": float(cancellation["second_norm_ratio"]),
                },
            )
        )

    by_sequence = {row["sequence_id"]: row for row in rows}
    pulse_ratios = []
    pulse_alignment_ratios = []
    pulse_directional_gain_ratios = []
    for step in range(horizon):
        top = by_sequence[f"pulse_step_{step:03d}_top_aligned"]
        rotated = by_sequence[f"pulse_step_{step:03d}_alignment_rotated"]
        pulse_ratios.append(
            top["terminal_deviation_energy"]
            / max(rotated["terminal_deviation_energy"], cfg.tiny_aep_floor)
        )
        pulse_alignment_ratios.append(
            top["gramian_alignment"] / max(rotated["gramian_alignment"], cfg.tiny_aep_floor)
        )
        pulse_directional_gain_ratios.append(
            top["directional_gain"] / max(rotated["directional_gain"], cfg.tiny_aep_floor)
        )

    pulse_rows = [row for row in rows if row["kind"] == "single_pulse"]
    full_top = by_sequence["full_horizon_top_aligned"]
    full_rotated = by_sequence["full_horizon_alignment_rotated"]
    cancelling = by_sequence["cross_time_cancelling"]
    reinforcing = by_sequence["cross_time_reinforcing"]
    terminal_values = np.array([row["terminal_deviation_energy"] for row in rows], dtype=float)
    coherent_values = np.array([row["coherent_terminal_energy"] for row in rows], dtype=float)
    incoherent_values = np.array([row["incoherent_aep"] for row in rows], dtype=float)
    alignment_values = np.array([row["gramian_alignment"] for row in pulse_rows], dtype=float)
    directional_gain_values = np.array([row["directional_gain"] for row in pulse_rows], dtype=float)

    summary: dict[str, Any] = {
        "system": lqr.name,
        "horizon": horizon,
        "state_dim": lqr.state_dim,
        "action_dim": action_dim,
        "spectral_radius": lqr.spectral_radius,
        "median_gramian_condition_number": float(
            np.median(eigvals[:, -1] / np.maximum(eigvals[:, 0], cfg.tiny_aep_floor))
        ),
        "max_gramian_condition_number": float(
            np.max(eigvals[:, -1] / np.maximum(eigvals[:, 0], cfg.tiny_aep_floor))
        ),
        "median_pulse_top_bottom_terminal_ratio": float(np.median(pulse_ratios)),
        "min_pulse_top_bottom_terminal_ratio": float(np.min(pulse_ratios)),
        "median_pulse_top_bottom_alignment_ratio": float(np.median(pulse_alignment_ratios)),
        "min_pulse_top_bottom_alignment_ratio": float(np.min(pulse_alignment_ratios)),
        "median_pulse_directional_gain_ratio": float(np.median(pulse_directional_gain_ratios)),
        "spearman_alignment_vs_directional_gain_single_pulse": spearman_correlation(
            alignment_values,
            directional_gain_values,
        ),
        "full_field_terminal_ratio_top_vs_rotated": float(
            full_top["terminal_deviation_energy"]
            / max(full_rotated["terminal_deviation_energy"], cfg.tiny_aep_floor)
        ),
        "full_field_incoherent_ratio_top_vs_rotated": float(
            full_top["incoherent_aep"] / max(full_rotated["incoherent_aep"], cfg.tiny_aep_floor)
        ),
        "full_field_alignment_ratio_top_vs_rotated": float(
            full_top["gramian_alignment"]
            / max(full_rotated["gramian_alignment"], cfg.tiny_aep_floor)
        ),
        "coherent_terminal_r2": r2_score(terminal_values, coherent_values),
        "spearman_incoherent_vs_terminal_all_sequences": spearman_correlation(
            incoherent_values,
            terminal_values,
        ),
        "cancellation_first_step": int(cancellation["first_step"]),
        "cancellation_second_step": int(cancellation["second_step"]),
        "cancellation_residual_ratio": float(cancellation["residual_ratio"]),
        "cancellation_incoherent_to_coherent_ratio": float(
            cancelling["incoherent_aep"]
            / max(cancelling["coherent_terminal_energy"], cfg.tiny_aep_floor)
        ),
        "cancellation_terminal_vs_reinforcing_terminal_ratio": float(
            cancelling["terminal_deviation_energy"]
            / max(reinforcing["terminal_deviation_energy"], cfg.tiny_aep_floor)
        ),
        "cancellation_reinforcing_incoherent_relative_diff": float(
            abs(cancelling["incoherent_aep"] - reinforcing["incoherent_aep"])
            / max(reinforcing["incoherent_aep"], cfg.tiny_aep_floor)
        ),
    }
    pass_checks = _directional_pass(summary)
    summary["pass_checks"] = pass_checks
    summary["overall_pass"] = all(pass_checks.values())

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": output_dir.name,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "layer1_lqr_directional_alignment_and_coherence",
        "config": asdict(cfg),
        "system": {
            "name": lqr.name,
            "A": lqr.A,
            "B": lqr.B,
            "K": lqr.K,
            "closed_loop_matrix": lqr.closed_loop_matrix,
            "spectral_radius": lqr.spectral_radius,
        },
        "interpretation": {
            "incoherent_aep": "sum_t ||H_t e_t||^2; reachability-energy proxy",
            "coherent_terminal_energy": "||sum_t H_t e_t||^2; exact linear terminal deviation",
            "alignment": "incoherent_aep normalized by isotropic same-norm action energy",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    np.savez(
        output_dir / "jacobians.npz",
        A_analytic=a_seq,
        B_analytic=b_seq,
        H_analytic=h_maps,
        G_action=gramians,
        gramian_eigenvalues=eigvals,
        top_eigenvectors=top_vectors,
        bottom_eigenvectors=bottom_vectors,
    )
    np.savez(
        output_dir / "action_errors.npz",
        **action_errors,
    )
    analysis_lines = [
        "# Layer 1 Directional LQR Diagnostic",
        "",
        f"- system: `{lqr.name}`",
        f"- state/action dim: {lqr.state_dim}/{action_dim}",
        f"- horizon: {horizon}",
        f"- spectral radius: {summary['spectral_radius']:.6f}",
        "- median top-vs-rotated pulse terminal ratio: "
        f"{summary['median_pulse_top_bottom_terminal_ratio']:.6f}",
        "- full-field top-vs-rotated terminal ratio: "
        f"{summary['full_field_terminal_ratio_top_vs_rotated']:.6f}",
        "- cancellation incoherent/coherent ratio: "
        f"{summary['cancellation_incoherent_to_coherent_ratio']:.6e}",
        f"- coherent terminal R2: {summary['coherent_terminal_r2']:.12f}",
        f"- overall pass: {summary['overall_pass']}",
        "",
        "## Interpretation",
        "",
        "- Single-pulse rows isolate direction because norm and injection time are matched.",
        "- Full-horizon rows keep deterministic time correlation and expose cross-time terms.",
        "- Cancellation rows are an analytic counterexample where incoherent AEP remains large while the coherent terminal deviation nearly vanishes.",
        "",
    ]
    (output_dir / "analysis_summary.md").write_text("\n".join(analysis_lines), encoding="utf-8")

    return {
        "summary": summary,
        "metrics": rows,
        "output_dir": str(output_dir),
    }


def _summarize_metric_rows(
    metrics: list[dict[str, Any]],
    fd_step: float,
    tiny_aep_floor: float,
) -> dict[str, Any]:
    rows = [row for row in metrics if row["fd_step"] == fd_step]
    aep_analytic = np.array([row["aep_analytic"] for row in rows], dtype=float)
    aep_fd = np.array([row["aep_fd"] for row in rows], dtype=float)
    terminal_energy = np.array([row["terminal_deviation_energy"] for row in rows], dtype=float)
    true_delta = np.array([row["true_terminal_delta"] for row in rows], dtype=float)
    pred_analytic = np.array([row["predicted_delta_analytic"] for row in rows], dtype=float)
    pred_fd = np.array([row["predicted_delta_fd"] for row in rows], dtype=float)
    relative_errors = np.array([row["relative_aep_fd_error"] for row in rows], dtype=float)
    non_tiny = aep_analytic > tiny_aep_floor
    if not np.any(non_tiny):
        raise ValueError("all analytic AEP values are below tiny_aep_floor")

    return {
        "fd_step": fd_step,
        "terminal_delta_r2": r2_score(true_delta, pred_analytic),
        "terminal_delta_fd_r2": r2_score(true_delta, pred_fd),
        "spearman_aep_analytic_vs_terminal_energy": spearman_correlation(
            aep_analytic,
            terminal_energy,
        ),
        "spearman_aep_fd_vs_terminal_energy": spearman_correlation(aep_fd, terminal_energy),
        "spearman_aep_fd_vs_aep_analytic": spearman_correlation(aep_fd, aep_analytic),
        "median_relative_aep_fd_error": float(np.median(relative_errors[non_tiny])),
        "max_relative_aep_fd_error": float(np.max(relative_errors[non_tiny])),
    }


def _nonlinear_pass(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "analytic_rank_check": bool(summary["spearman_aep_analytic_vs_terminal_energy"] >= 0.85),
        "fd_rank_check": bool(summary["spearman_aep_fd_vs_aep_analytic"] >= 0.85),
        "fd_relative_error_check": bool(summary["median_relative_aep_fd_error"] <= 0.25),
        "linearization_check": bool(summary["terminal_delta_r2"] >= 0.90),
    }


def _run_single_nonlinear_system(
    system: AnalyticControlSystem,
    config: NonlinearDiagnosticConfig,
    rng: np.random.Generator,
    output_dir: Path,
) -> dict[str, Any]:
    n = config.num_trajectories
    horizon = config.horizon
    action_dim = system.action_dim
    state_dim = system.state_dim

    initial_states = system.sample_initial_states(rng, n)
    pulse_steps = rng.integers(low=0, high=horizon, size=n)
    pulse_magnitudes = _draw_log_uniform(
        rng,
        config.min_pulse_magnitude,
        config.max_pulse_magnitude,
        n,
    )
    pulse_signs = rng.choice(np.array([-1.0, 1.0]), size=n)

    nominal_states = np.zeros((n, horizon + 1, state_dim), dtype=float)
    perturbed_states = np.zeros((n, horizon + 1, state_dim), dtype=float)
    action_errors = np.zeros((n, horizon, action_dim), dtype=float)
    selected_fd_h = None
    selected_analytic_h = None
    metrics: list[dict[str, Any]] = []
    local_radii: list[float] = []

    for traj_id in range(n):
        errors = np.zeros((horizon, action_dim), dtype=float)
        errors[pulse_steps[traj_id], 0] = pulse_signs[traj_id] * pulse_magnitudes[traj_id]
        action_errors[traj_id] = errors

        nominal = system.nominal_rollout(initial_states[traj_id], horizon)
        perturbed = system.rollout(initial_states[traj_id], errors)
        nominal_states[traj_id] = nominal
        perturbed_states[traj_id] = perturbed
        true_delta = perturbed[-1] - nominal[-1]
        terminal_energy = float(np.dot(true_delta, true_delta))

        a_analytic, b_analytic = system.analytic_jacobian_sequence(nominal)
        local_radii.extend(float(np.max(np.abs(np.linalg.eigvals(a_t)))) for a_t in a_analytic)
        h_analytic = terminal_error_maps(a_analytic, b_analytic)
        pred_analytic = predicted_terminal_delta(h_analytic, errors)
        aep_analytic = aep_value(h_analytic, errors)
        if selected_analytic_h is None:
            selected_analytic_h = h_analytic.copy()

        for fd_step in config.fd_steps:
            a_fd, b_fd = finite_difference_closed_loop_jacobians(
                system.step,
                nominal,
                action_dim=action_dim,
                fd_step=fd_step,
            )
            h_fd = terminal_error_maps(a_fd, b_fd)
            pred_fd = predicted_terminal_delta(h_fd, errors)
            aep_fd = aep_value(h_fd, errors)
            rel_error = abs(aep_fd - aep_analytic) / max(
                abs(aep_analytic),
                config.tiny_aep_floor,
            )
            if fd_step == config.selected_fd_step and selected_fd_h is None:
                selected_fd_h = h_fd.copy()

            metrics.append(
                {
                    "system": system.name,
                    "trajectory_id": traj_id,
                    "fd_step": float(fd_step),
                    "pulse_step": int(pulse_steps[traj_id]),
                    "pulse_magnitude": float(pulse_magnitudes[traj_id]),
                    "pulse_sign": float(pulse_signs[traj_id]),
                    "aep_analytic": aep_analytic,
                    "aep_fd": aep_fd,
                    "terminal_deviation_energy": terminal_energy,
                    "relative_aep_fd_error": rel_error,
                    "action_mse": float(np.mean(errors * errors)),
                    "max_action_error": float(np.max(np.abs(errors))),
                    "true_terminal_delta": true_delta,
                    "predicted_delta_analytic": pred_analytic,
                    "predicted_delta_fd": pred_fd,
                }
            )

    sweep = [
        _summarize_metric_rows(metrics, fd_step, config.tiny_aep_floor)
        for fd_step in config.fd_steps
    ]
    selected_summary = dict(next(row for row in sweep if row["fd_step"] == config.selected_fd_step))
    selected_summary.update(
        {
            "system": system.name,
            "num_trajectories": n,
            "horizon": horizon,
            "seed": config.seed,
            "selected_fd_step": config.selected_fd_step,
            "median_local_spectral_radius": float(np.median(local_radii)),
            "max_local_spectral_radius": float(np.max(local_radii)),
            "fd_sweep": sweep,
        }
    )
    pass_checks = _nonlinear_pass(selected_summary)
    selected_summary["pass_checks"] = pass_checks
    selected_summary["overall_pass"] = all(pass_checks.values())

    system_dir = output_dir / system.name
    system_dir.mkdir(parents=True, exist_ok=True)
    serializable_metrics = [
        {
            key: value
            for key, value in row.items()
            if key
            not in {
                "true_terminal_delta",
                "predicted_delta_analytic",
                "predicted_delta_fd",
            }
        }
        for row in metrics
    ]
    (system_dir / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (system_dir / "metrics.json").write_text(
        json.dumps(serializable_metrics, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    np.savez(
        system_dir / "states.npz",
        initial_states=initial_states,
        nominal_states=nominal_states,
        perturbed_states=perturbed_states,
        action_errors=action_errors,
        pulse_steps=pulse_steps,
        pulse_magnitudes=pulse_magnitudes,
        pulse_signs=pulse_signs,
    )
    np.savez(
        system_dir / "jacobians.npz",
        H_analytic=selected_analytic_h if selected_analytic_h is not None else np.empty((0,)),
        H_fd=selected_fd_h if selected_fd_h is not None else np.empty((0,)),
        fd_step=np.array([config.selected_fd_step], dtype=float),
    )
    analysis_lines = [
        f"# Layer 1 Nonlinear Diagnostic: {system.name}",
        "",
        f"- trajectories: {n}",
        f"- horizon: {horizon}",
        f"- selected fd step: {config.selected_fd_step:.1e}",
        f"- median local spectral radius: {selected_summary['median_local_spectral_radius']:.6f}",
        f"- terminal_delta_r2: {selected_summary['terminal_delta_r2']:.12f}",
        "- spearman AEP analytic vs terminal energy: "
        f"{selected_summary['spearman_aep_analytic_vs_terminal_energy']:.12f}",
        "- spearman AEP FD vs analytic: "
        f"{selected_summary['spearman_aep_fd_vs_aep_analytic']:.12f}",
        "- median relative FD AEP error: "
        f"{selected_summary['median_relative_aep_fd_error']:.12e}",
        f"- overall pass: {selected_summary['overall_pass']}",
        "",
    ]
    (system_dir / "analysis_summary.md").write_text("\n".join(analysis_lines), encoding="utf-8")
    return {
        "summary": selected_summary,
        "metrics": serializable_metrics,
        "output_dir": str(system_dir),
    }


def run_nonlinear_diagnostics(
    config: NonlinearDiagnosticConfig | None = None,
    systems: list[AnalyticControlSystem] | None = None,
) -> dict[str, Any]:
    """Run pendulum/cartpole analytic-vs-FD diagnostics and FD-step sweeps."""

    cfg = config or NonlinearDiagnosticConfig()
    cfg.validate()
    selected_systems = systems or make_nonlinear_layer1_systems()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    system_results = [
        _run_single_nonlinear_system(system, cfg, rng, output_dir)
        for system in selected_systems
    ]
    summary = {
        "experiment": "layer1_nonlinear_analytic_fd_diagnostics",
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "systems": [result["summary"] for result in system_results],
        "overall_pass": all(result["summary"]["overall_pass"] for result in system_results),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    analysis_lines = [
        "# Layer 1 Nonlinear Diagnostics",
        "",
        f"- systems: {', '.join(result['summary']['system'] for result in system_results)}",
        f"- overall pass: {summary['overall_pass']}",
        "",
    ]
    for result in system_results:
        system_summary = result["summary"]
        analysis_lines.extend(
            [
                f"## {system_summary['system']}",
                "",
                f"- terminal_delta_r2: {system_summary['terminal_delta_r2']:.12f}",
                "- spearman AEP FD vs analytic: "
                f"{system_summary['spearman_aep_fd_vs_aep_analytic']:.12f}",
                "- median relative FD AEP error: "
                f"{system_summary['median_relative_aep_fd_error']:.12e}",
                f"- pass: {system_summary['overall_pass']}",
                "",
            ]
        )
    (output_dir / "analysis_summary.md").write_text("\n".join(analysis_lines), encoding="utf-8")
    return {
        "summary": summary,
        "systems": system_results,
        "output_dir": str(output_dir),
    }
