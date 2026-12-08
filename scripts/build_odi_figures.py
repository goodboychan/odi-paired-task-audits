#!/usr/bin/env python3
"""Build the ODI 2026 short-paper figures from checked experiment outputs.

The ODI draft prioritizes the primary return endpoint and the cross-policy
calibration replication, so it uses its own two figures instead of the ICLR
main-text pack. Every value is read from a tracked result summary; this script
performs no inference and derives no new interval.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_paper_figures import (  # noqa: E402
    PALETTE,
    rel,
    sha256,
    svg_circle,
    svg_line,
    svg_text,
    write_svg,
    x_map,
    y_map,
)


DEFAULT_E14_SOURCE = REPO_ROOT / "docs/iclr27/E14/2026-08-02_results/e14_result_summary.json"
DEFAULT_E17_SOURCE = REPO_ROOT / "docs/iclr27/E17/2026-08-02_results/e17_result_summary.json"
DEFAULT_E18_SOURCE = REPO_ROOT / "docs/iclr27/E18/2026-08-02_results/e18_result_summary.json"
DEFAULT_E21_SOURCE = REPO_ROOT / "docs/iclr27/E21/2026-08-03_results/e21_result_summary.json"
DEFAULT_E23_PRIMARY_SOURCE = (
    REPO_ROOT / "docs/iclr27/E23/2026-08-03_outcome_results/e23_primary_summary.json"
)
DEFAULT_E23_CONTRAST_SOURCE = (
    REPO_ROOT / "docs/iclr27/E23/2026-08-03_outcome_results/e23_primary_policy_contrasts.csv"
)
DEFAULT_E23_DESCRIPTIVE_SOURCE = (
    REPO_ROOT / "docs/iclr27/E23/2026-08-03_outcome_results/e23_descriptive_summary.json"
)
DEFAULT_M8_SOURCE = (
    REPO_ROOT / "docs/mlforsystems2026/M8/2026-08-23_results/m8_result_summary.json"
)
DEFAULT_M10_SOURCE = (
    REPO_ROOT / "docs/mlforsystems2026/M10/2026-08-24_results/m10_result_summary.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "paper/odi2026/figures"

BACKENDS = ("edgetpu_int8", "hailo_int8")
BACKEND_LABELS = {"edgetpu_int8": "Edge TPU", "hailo_int8": "Hailo"}
BACKEND_COLORS = {
    "edgetpu_int8": PALETTE["blue"],
    "hailo_int8": PALETTE["green"],
}


def _manifest_path(path: Path) -> str:
    try:
        return rel(path)
    except ValueError:
        return str(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _index_backend_rows(rows: object, *, source: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        raise ValueError(f"expected backend rows in {source}")
    indexed: dict[str, dict[str, Any]] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError(f"invalid backend row in {source}: {raw!r}")
        backend_id = str(raw.get("backend_id"))
        if backend_id in indexed:
            raise ValueError(f"duplicate {backend_id} row in {source}")
        indexed[backend_id] = raw
    if set(indexed) != set(BACKENDS):
        raise ValueError(f"backend rows differ in {source}: {sorted(indexed)}")
    return indexed


# --------------------------------------------------------------------------
# Figure 1: controlled calibration evidence first, then task breadth
# --------------------------------------------------------------------------


def _extract_outcomes(
    *,
    e14_source: Path,
    e17_source: Path,
    e18_source: Path,
    e21_source: Path,
    m8_source: Path,
) -> dict[str, Any]:
    e14 = _read_json(e14_source)
    e17 = _read_json(e17_source)
    e18 = _read_json(e18_source)
    e21 = _read_json(e21_source)
    m8 = _read_json(m8_source)

    ant = _index_backend_rows(e14.get("primary_results"), source=e14_source)
    ant_plot: dict[str, dict[str, float]] = {}
    for backend_id, row in ant.items():
        fp32 = float(row["fp32_mean_return"])
        degradation = float(row["return_degradation_mean"])
        ci_low = float(row["return_degradation_ci_low"])
        ci_high = float(row["return_degradation_ci_high"])
        ant_plot[backend_id] = {
            "fp32_mean_return": fp32,
            "return_loss": degradation,
            "return_loss_ci_low": ci_low,
            "return_loss_ci_high": ci_high,
        }

    fetch_rows: list[dict[str, Any]] = []
    for task, summary, source in (
        ("FetchPush", e17, e17_source),
        ("FetchReach", e18, e18_source),
    ):
        primary = _index_backend_rows(summary.get("primary_results"), source=source)
        secondary = _index_backend_rows(summary.get("secondary_results"), source=source)
        fp32_success = {float(row["fp32_terminal_success_rate"]) for row in secondary.values()}
        if len(fp32_success) != 1:
            raise ValueError(f"{task} FP32 success differs by backend")
        fp32_success_value = 100.0 * fp32_success.pop()
        for backend_id in BACKENDS:
            row = primary[backend_id]
            fetch_rows.append(
                {
                    "task": task,
                    "backend_id": backend_id,
                    "fp32_terminal_success_percent": fp32_success_value,
                    "backend_terminal_success_percent": 100.0
                    * float(secondary[backend_id]["backend_terminal_success_rate"]),
                    "return_loss": float(row["return_degradation_mean"]),
                    "return_loss_ci_low": float(row["return_degradation_ci_low"]),
                    "return_loss_ci_high": float(row["return_degradation_ci_high"]),
                    "interpretation": str(row["interpretation"]),
                    "pair_count": int(row["pair_count"]),
                }
            )

    family_rows = e21.get("family_results")
    condition_rows = e21.get("condition_results")
    matched_pair_rows = e21.get("scalar_matched_pair_results")
    if not isinstance(family_rows, list) or len(family_rows) != 2:
        raise ValueError(f"missing E21 family results in {e21_source}")
    if not isinstance(condition_rows, list):
        raise ValueError(f"missing E21 condition results in {e21_source}")
    if not isinstance(matched_pair_rows, list) or len(matched_pair_rows) != 5:
        raise ValueError(f"missing E21 matched-pair results in {e21_source}")
    condition_by_id = {str(row["condition"]): row for row in condition_rows}
    family: dict[str, dict[str, Any]] = {}
    for row in family_rows:
        backend = str(row["backend"])
        best = str(row["best_condition"])
        worst = str(row["worst_condition"])
        prefix = f"e20_{backend}_"
        artifacts = sorted(
            (
                {
                    "rule": str(c["condition"])[len(prefix) :],
                    "return_loss": float(c["fp32_minus_condition_return"]),
                }
                for c in condition_rows
                if str(c["condition"]).startswith(prefix)
            ),
            key=lambda a: a["return_loss"],
        )
        if len(artifacts) != int(row["artifact_count"]):
            raise ValueError(
                f"expected {row['artifact_count']} {backend} artifacts, got {len(artifacts)}"
            )
        family[backend] = {
            "artifacts": artifacts,
            "best_mean_return": float(row["best_mean_return"]),
            "worst_mean_return": float(row["worst_mean_return"]),
            "best_terminal_success_percent": 100.0
            * float(condition_by_id[best]["terminal_success_rate"]),
            "worst_terminal_success_percent": 100.0
            * float(condition_by_id[worst]["terminal_success_rate"]),
            "return_range": float(row["fixed_family_return_range"]),
            "return_range_ci_low": float(row["range_bootstrap_ci_low"]),
            "return_range_ci_high": float(row["range_bootstrap_ci_high"]),
        }
    matched_abs = [abs(float(row["return_a_minus_b_mean"])) for row in matched_pair_rows]

    fp32_mean_return = float(condition_by_id["fp32"]["mean_return"])
    m8_level0 = m8["secondary"]["matched_level0_eight_rule_family"]
    m8_level1 = m8["primary"]["level1_eight_rule_family"]
    hailo_level0_range = float(family["hailo"]["return_range"])
    if not math.isclose(
        float(m8_level0["best_minus_worst_mean_return_range"]),
        hailo_level0_range,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("M8 matched level-0 range does not reproduce the E21 Hailo family")
    level1_artifacts = sorted(
        (
            {
                "rule": str(rule),
                "return_loss": fp32_mean_return - float(mean_return),
            }
            for rule, mean_return in m8_level1["artifact_mean_returns"].items()
        ),
        key=lambda row: row["return_loss"],
    )
    family["hailo"]["level1_robustness"] = {
        "artifacts": level1_artifacts,
        "return_range": float(m8_level1["best_minus_worst_mean_return_range"]),
        "return_range_ci_low": float(m8_level1["selection_aware_range_bootstrap_95_ci"][0]),
        "return_range_ci_high": float(m8_level1["selection_aware_range_bootstrap_95_ci"][1]),
        "status": "outcome-informed robustness audit",
    }

    return {
        "ant_return_loss": ant_plot,
        "fetch_primary_return_rows": fetch_rows,
        "fetchreach_artifact_family": {
            "seed_count": int(family_rows[0]["seed_count"]),
            "artifact_count_per_backend": int(family_rows[0]["artifact_count"]),
            "backends": family,
            "scalar_matched_pair_count": len(matched_pair_rows),
            "scalar_matched_abs_return_min": min(matched_abs),
            "scalar_matched_abs_return_max": max(matched_abs),
            "practical_threshold_return": float(matched_pair_rows[0]["practical_threshold_return"]),
        },
    }

def _extract_row_identity(
    *,
    family: dict[str, Any],
    m10_source: Path,
) -> dict[str, Any]:
    m10 = _read_json(m10_source)
    specs = m10["secondary"]["all_build_specs"]
    stride = family["backends"]["hailo"]
    rows = [
        {
            "label": "64 head",
            "range": float(specs["level0_calibset64"]["best_minus_worst_mean_return_range"]),
            "ci_low": float(
                specs["level0_calibset64"]["selection_aware_range_bootstrap_95_ci"][0]
            ),
            "ci_high": float(
                specs["level0_calibset64"]["selection_aware_range_bootstrap_95_ci"][1]
            ),
        },
        {
            "label": "64 stride-4",
            "range": float(stride["return_range"]),
            "ci_low": float(stride["return_range_ci_low"]),
            "ci_high": float(stride["return_range_ci_high"]),
        },
        {
            "label": "256 full",
            "range": float(specs["level0_calibset256"]["best_minus_worst_mean_return_range"]),
            "ci_low": float(
                specs["level0_calibset256"]["selection_aware_range_bootstrap_95_ci"][0]
            ),
            "ci_high": float(
                specs["level0_calibset256"]["selection_aware_range_bootstrap_95_ci"][1]
            ),
        },
    ]
    return {
        "rows": rows,
        "policy_seed": 9500,
        "paired_start_count": 1024,
        "optimization_level": 0,
    }


def _build_outcomes_svg(
    results: dict[str, Any],
    replication: dict[str, Any],
) -> list[str]:
    body: list[str] = []

    # Keep the main-text figure to two claims: the controlled family spread and
    # its prospective cross-policy recurrence. Row-identity controls remain in
    # the text and appendix rather than competing for a third visual panel.
    family = results["fetchreach_artifact_family"]
    # Leave a true cap-height margin above the panel heading.  The compact
    # 240-pixel canvas otherwise makes the title look clipped after LaTeX
    # scales the figure into the two-column page.
    heading_y = 29.0
    body.append(svg_text(12, heading_y, "A", size=24, weight=700))
    body.append(
        svg_text(
            42,
            heading_y,
            "Calibration-family spread",
            size=22,
            weight=700,
        )
    )
    _family_dot_panel(body, family, left=145, right=565, top=56, rows=(93, 138))

    body.append(svg_line(595, 12, 595, 228, stroke=PALETTE["light_gray"]))
    _core_replication_panel(body, replication)
    return body


def _family_dot_panel(
    body: list[str],
    family: dict[str, Any],
    *,
    left: float,
    right: float,
    top: float,
    rows: tuple[float, float],
) -> None:
    """Per-artifact return loss for both fixed calibration families.

    A log axis is the only way to hold 0.14 and 15.08 in one panel; the two
    families are on the same axis because they share the endpoint, the seeds,
    and the paired FP32 reference.
    """

    low, high = 0.1, 20.0
    span = math.log10(high) - math.log10(low)

    def place(value: float) -> float:
        fraction = (math.log10(max(value, low)) - math.log10(low)) / span
        return left + fraction * (right - left)

    axis_bottom = 204.0
    for tick in (0.1, 0.3, 1.0, 3.0, 10.0, 20.0):
        x = place(tick)
        body.append(svg_line(x, top, x, axis_bottom, stroke=PALETTE["grid"], width=1))
        anchor = "end" if tick == high else "middle"
        body.append(
            svg_text(x, top - 10, f"{tick:g}", size=19, anchor=anchor, fill=PALETTE["gray"])
        )
    body.append(svg_line(left, top, right, top, stroke=PALETTE["gray"], width=1))
    body.append(
        svg_text(
            (left + right) / 2,
            232,
            "Return loss (log scale)",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )

    threshold = float(family["practical_threshold_return"])
    tx = place(threshold)
    body.append(svg_line(tx, top, tx, axis_bottom, stroke=PALETTE["red"], width=1, dash="4 3"))
    body.append(
        svg_text(
            tx,
            top - 10,
            f"{threshold:g}",
            size=17,
            weight=700,
            anchor="middle",
            fill=PALETTE["red"],
        )
    )

    def stacked_positions(
        values: list[float], base_y: float
    ) -> list[tuple[float, float]]:
        """Separate markers that overlap on the rendered log axis."""

        xs = [place(value) for value in values]
        order = sorted(range(len(xs)), key=lambda index: (xs[index], index))
        clusters: list[list[int]] = []
        for index in order:
            if not clusters or xs[index] - xs[clusters[-1][-1]] > 11.0:
                clusters.append([index])
            else:
                clusters[-1].append(index)

        ys = [base_y] * len(xs)
        for cluster in clusters:
            midpoint = (len(cluster) - 1) / 2
            for position, index in enumerate(cluster):
                ys[index] = base_y + (position - midpoint) * 10.5
        return list(zip(xs, ys, strict=True))

    for backend, y in zip(("edgetpu", "hailo"), rows, strict=True):
        entry = family["backends"][backend]
        color = BACKEND_COLORS[f"{backend}_int8"]
        label = "Edge TPU" if backend == "edgetpu" else "Hailo L0"
        artifacts = entry["artifacts"]
        body.append(
            svg_text(left - 14, y + 5, label, size=21, weight=700, anchor="end", fill=color)
        )
        losses = [float(a["return_loss"]) for a in artifacts]
        body.append(svg_line(place(min(losses)), y, place(max(losses)), y, stroke=color, width=2))
        for x, marker_y in stacked_positions(losses, y):
            body.append(svg_circle(x, marker_y, 4.5, fill=color, stroke_width=1.2))

    level1 = family["backends"]["hailo"]["level1_robustness"]
    level1_y = 183.0
    level1_color = BACKEND_COLORS["hailo_int8"]
    body.append(
        svg_text(
            left - 14,
            level1_y + 5,
            "Hailo L1",
            size=21,
            weight=700,
            anchor="end",
            fill=level1_color,
        )
    )
    level1_losses = [float(row["return_loss"]) for row in level1["artifacts"]]
    body.append(
        svg_line(
            place(min(level1_losses)),
            level1_y,
            place(max(level1_losses)),
            level1_y,
            stroke=level1_color,
            width=1.6,
        )
    )
    for x, marker_y in stacked_positions(level1_losses, level1_y):
        body.append(
            svg_circle(
                x,
                marker_y,
                4.5,
                fill="#FFFFFF",
                stroke=level1_color,
                stroke_width=2.0,
            )
        )


# --------------------------------------------------------------------------
# Figure 2: eight-policy calibration replication
# --------------------------------------------------------------------------


def _read_policy_contrasts(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        if index == 0:
            header = line.split(",")
            if header[:4] != [
                "policy_seed",
                "paired_episode_count",
                "mean_return_contrast",
                "median_return_contrast",
            ]:
                raise ValueError(f"unexpected contrast header in {path}: {header}")
            continue
        parts = line.split(",")
        rows.append(
            {
                "policy_seed": int(parts[0]),
                "paired_episode_count": int(parts[1]),
                "mean": float(parts[2]),
                "median": float(parts[3]),
            }
        )
    if len(rows) != 8:
        raise ValueError(f"expected eight policy rows in {path}")
    return rows


def _extract_replication(
    *,
    primary_source: Path,
    contrast_source: Path,
    descriptive_source: Path,
) -> dict[str, Any]:
    primary = _read_json(primary_source)["primary"]
    descriptive = _read_json(descriptive_source)
    edge = descriptive["edgetpu_phase_early_minus_middle"]
    edge_rows = sorted(
        [
            {
                "policy_seed": int(item["policy_seed"]),
                "mean": float(item["return_contrast"]),
            }
            for item in edge["policy_values"]
        ],
        key=lambda row: row["policy_seed"],
    )
    edge_values = [float(row["mean"]) for row in edge_rows]
    return {
        "hailo_policy_rows": _read_policy_contrasts(contrast_source),
        "hailo_primary": {
            "mean": float(primary["mean_return_contrast"]),
            "median": float(primary["median_return_contrast"]),
            "ci_low": float(primary["policy_bootstrap_95_ci"][0]),
            "ci_high": float(primary["policy_bootstrap_95_ci"][1]),
            "exact_p": float(primary["exact_two_sided_sign_flip_p"]),
            "policy_count": int(primary["policy_count"]),
            "practical_threshold_return": float(primary["practical_threshold_return"]),
        },
        "edgetpu_policy_rows": edge_rows,
        "edgetpu_descriptive_mean": float(edge["mean_policy_return_contrast"]),
        "edgetpu_descriptive_median": float(edge["median_policy_return_contrast"]),
        "edgetpu_descriptive_range": [min(edge_values), max(edge_values)],
        "edgetpu_positive_policy_count": int(edge["positive_return_policy_count"]),
        "edgetpu_above_threshold_policy_count": int(edge["return_above_0_5_policy_count"]),
    }


def _contrast_panel(
    body: list[str],
    *,
    rows: list[dict[str, float]],
    left: float,
    right: float,
    top: float,
    bottom: float,
    y_min: float,
    y_max: float,
    ticks: tuple[float, ...],
    color: str,
    show_median: bool,
    label_seed_suffix: bool = False,
    font_size: int = 11,
    marker_radius: float = 5.0,
) -> None:
    for tick in ticks:
        y = y_map(tick, y_min, y_max, top, bottom)
        body.append(svg_line(left, y, right, y, stroke=PALETTE["light_gray"], width=1.0))
        body.append(svg_text(left - 8, y + 5, f"{tick:g}", size=font_size, anchor="end"))
    zero_y = y_map(0.0, y_min, y_max, top, bottom)
    body.append(svg_line(left, zero_y, right, zero_y, stroke=PALETTE["dark"], width=1.2))
    threshold_y = y_map(0.5, y_min, y_max, top, bottom)
    body.append(
        svg_line(
            left, threshold_y, right, threshold_y, stroke=PALETTE["red"], width=1.2, dash="5,4"
        )
    )
    body.append(svg_line(left, top, left, bottom, stroke=PALETTE["dark"]))

    step = (right - left) / (len(rows) + 1)
    for index, row in enumerate(rows):
        x = left + step * (index + 1)
        y = y_map(float(row["mean"]), y_min, y_max, top, bottom)
        body.append(svg_line(x, zero_y, x, y, stroke=color, width=1.2))
        body.append(svg_circle(x, y, marker_radius, fill=color))
        if show_median:
            ym = y_map(float(row["median"]), y_min, y_max, top, bottom)
            body.append(svg_line(x - 9, ym, x + 9, ym, stroke=PALETTE["dark"], width=1.6))
        seed_label = str(int(row["policy_seed"]))
        if label_seed_suffix:
            seed_label = seed_label[-2:]
        body.append(
            svg_text(
                x,
                bottom + font_size + 7,
                seed_label,
                size=font_size,
                anchor="middle",
            )
        )


def _replication_panel_a(body: list[str], results: dict[str, Any]) -> None:
    """Standalone eight-policy panel for the ICLR replication figure."""

    primary = results["hailo_primary"]

    body.append(
        svg_text(
            20,
            28,
            "Hailo: early minus middle calibration, per policy",
            size=18,
            weight=700,
        )
    )
    body.append(
        svg_text(
            20,
            50,
            ("8 policies, 256 paired seeds each; dot = mean, tick = median"),
            size=12,
            fill=PALETTE["gray"],
        )
    )

    body.append(
        svg_text(
            20,
            70,
            (
                f"Policy-level mean {primary['mean']:.3f} "
                f"[{primary['ci_low']:.3f}, {primary['ci_high']:.3f}], "
                "7/8 positive, 6/8 above 0.5, "
                f"median {primary['median']:.3f}"
            ),
            size=13,
            weight=700,
            fill=PALETTE["green"],
        )
    )

    left, right, top, bottom = 84.0, 700.0, 92.0, 252.0
    y_min, y_max = -2.0, 18.0
    for bound in ("ci_low", "ci_high"):
        y = y_map(primary[bound], y_min, y_max, top, bottom)
        body.append(svg_line(left, y, right, y, stroke=PALETTE["green"], width=1.0, dash="3,3"))
    mean_y = y_map(primary["mean"], y_min, y_max, top, bottom)
    body.append(svg_line(left, mean_y, right, mean_y, stroke=PALETTE["green"], width=1.6))
    _contrast_panel(
        body,
        rows=results["hailo_policy_rows"],
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        y_min=y_min,
        y_max=y_max,
        ticks=(0, 5, 10, 15),
        color=PALETTE["green"],
        show_median=True,
    )
    body.append(
        svg_text(
            right + 6,
            mean_y + 4,
            "mean",
            size=10,
            weight=700,
            fill=PALETTE["green"],
        )
    )
    body.append(
        svg_text(
            (left + right) / 2,
            bottom + 40,
            "policy training seed",
            size=12,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )
    body.append(
        svg_text(
            26,
            (top + bottom) / 2,
            "paired return contrast",
            size=12,
            anchor="middle",
            fill=PALETTE["gray"],
            rotate=-90,
        )
    )


def _odi_replication_panel_a(body: list[str], results: dict[str, Any]) -> None:
    primary = results["hailo_primary"]
    left, right, top, bottom = 62.0, 620.0, 82.0, 208.0
    y_min, y_max = -2.0, 18.0

    body.append(svg_text(12, 24, "A", size=24, weight=700))
    body.append(
        svg_text(
            42,
            24,
            "Hailo: repeated middle-episode bottleneck",
            size=22,
            weight=700,
        )
    )
    body.append(
        svg_text(
            42,
            44,
            "256 paired seeds per policy; dot = mean, black tick = median",
            size=16,
            fill=PALETTE["gray"],
        )
    )
    body.append(
        svg_text(
            42,
            65,
            (
                f"mean {primary['mean']:.2f} [{primary['ci_low']:.2f}, "
                f"{primary['ci_high']:.2f}]; median {primary['median']:.2f}; "
                f"exact p = {primary['exact_p']:.4f}"
            ),
            size=16,
            weight=700,
            fill=PALETTE["green"],
        )
    )

    for bound in ("ci_low", "ci_high"):
        y = y_map(primary[bound], y_min, y_max, top, bottom)
        body.append(svg_line(left, y, right, y, stroke=PALETTE["green"], width=1.0, dash="3,3"))
    mean_y = y_map(primary["mean"], y_min, y_max, top, bottom)
    body.append(svg_line(left, mean_y, right, mean_y, stroke=PALETTE["green"], width=1.6))
    _contrast_panel(
        body,
        rows=results["hailo_policy_rows"],
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        y_min=y_min,
        y_max=y_max,
        ticks=(0, 5, 10, 15),
        color=PALETTE["green"],
        show_median=True,
        label_seed_suffix=True,
        font_size=16,
        marker_radius=6.0,
    )
    body.append(
        svg_text(
            right - 5, mean_y - 5, "mean", size=14, weight=700, anchor="end", fill=PALETTE["green"]
        )
    )
    threshold_y = y_map(primary["practical_threshold_return"], y_min, y_max, top, bottom)
    body.append(
        svg_text(right - 5, threshold_y - 4, "0.5", size=13, anchor="end", fill=PALETTE["red"])
    )
    body.append(
        svg_text(
            (left + right) / 2,
            250,
            "policy seed 95xx",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )
    body.append(
        svg_text(
            18,
            (top + bottom) / 2,
            "paired return contrast",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
            rotate=-90,
        )
    )


def _core_replication_panel(body: list[str], results: dict[str, Any]) -> None:
    left, right, top, bottom = 650.0, 980.0, 56.0, 190.0
    y_min, y_max = -2.0, 18.0

    body.append(svg_text(610, 29, "B", size=24, weight=700))
    body.append(svg_text(640, 29, "Level-0 cross-policy replication", size=22, weight=700))
    for tick in (0.0, 5.0, 10.0, 15.0):
        y = y_map(tick, y_min, y_max, top, bottom)
        body.append(svg_line(left, y, right, y, stroke=PALETTE["light_gray"], width=1.0))
        body.append(svg_text(left - 8, y + 5, f"{tick:g}", size=16, anchor="end"))
    zero_y = y_map(0.0, y_min, y_max, top, bottom)
    body.append(svg_line(left, zero_y, right, zero_y, stroke=PALETTE["dark"], width=1.4))
    body.append(svg_line(left, top, left, bottom, stroke=PALETTE["dark"], width=1.0))

    rows = results["hailo_policy_rows"]
    step = (right - left) / (len(rows) + 1)
    for index, row in enumerate(rows):
        x = left + step * (index + 1)
        y = y_map(float(row["mean"]), y_min, y_max, top, bottom)
        body.append(svg_line(x, zero_y, x, y, stroke=PALETTE["green"], width=1.3))
        body.append(svg_circle(x, y, 5.8, fill=PALETTE["green"]))
        body.append(svg_text(x, bottom + 19, str(index + 1), size=18, anchor="middle"))
    body.append(
        svg_text(
            (left + right) / 2,
            232,
            "Policy index",
            size=18,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )
    body.append(
        svg_text(
            615,
            (top + bottom) / 2,
            "Return gap (early − middle)",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
            rotate=-90,
        )
    )
    body.append(
        svg_text(
            right - 4,
            top + 15,
            "7/8 early",
            size=18,
            weight=700,
            anchor="end",
            fill=PALETTE["gray"],
        )
    )


def _row_identity_panel(body: list[str], results: dict[str, Any]) -> None:
    body.append(svg_text(600, 209, "C", size=24, weight=700))
    body.append(svg_text(630, 209, "Count alone is insufficient", size=22, weight=700))
    body.append(
        svg_text(
            630,
            230,
            "same policy, level 0, and 1,024 starts; selected family range",
            size=14,
            fill=PALETTE["gray"],
        )
    )

    left, right = 745.0, 982.0
    x_min, x_max = 0.0, 16.0
    row_y = (254.0, 283.0, 312.0)
    for tick in (0.0, 5.0, 10.0, 15.0):
        x = x_map(tick, x_min, x_max, left, right)
        body.append(svg_line(x, 240, x, 321, stroke=PALETTE["light_gray"], width=1))
        body.append(svg_text(x, 338, f"{tick:g}", size=13, anchor="middle"))
    threshold_x = x_map(0.5, x_min, x_max, left, right)
    body.append(
        svg_line(
            threshold_x,
            240,
            threshold_x,
            321,
            stroke=PALETTE["red"],
            width=1.2,
            dash="4,3",
        )
    )
    body.append(svg_text(threshold_x + 4, 250, "0.5", size=12, fill=PALETTE["red"]))
    for row, y in zip(results["rows"], row_y, strict=True):
        lo = x_map(float(row["ci_low"]), x_min, x_max, left, right)
        hi = x_map(float(row["ci_high"]), x_min, x_max, left, right)
        point = x_map(float(row["range"]), x_min, x_max, left, right)
        body.append(svg_text(left - 12, y + 5, row["label"], size=15, anchor="end"))
        body.append(svg_line(lo, y, hi, y, stroke=PALETTE["green"], width=2.2))
        for edge in (lo, hi):
            body.append(svg_line(edge, y - 4, edge, y + 4, stroke=PALETTE["green"], width=1.6))
        body.append(svg_circle(point, y, 5.2, fill=PALETTE["green"]))
        body.append(
            svg_text(
                point - 5,
                y - 8,
                f"{row['range']:.3f}",
                size=13,
                weight=700,
                anchor="end",
                fill=PALETTE["green"],
            )
        )
    body.append(
        svg_text(
            (left + right) / 2,
            359,
            "best-minus-worst return range (95% CI)",
            size=13,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )


def _build_replication_svg(results: dict[str, Any]) -> list[str]:
    body: list[str] = []
    _odi_replication_panel_a(body, results)

    body.append(svg_line(642, 12, 642, 254, stroke=PALETTE["light_gray"]))
    body.append(svg_text(655, 24, "B", size=24, weight=700))
    body.append(svg_text(685, 24, "Edge TPU descriptive", size=22, weight=700))
    body.append(svg_text(685, 44, "same contrast; different axis", size=16, fill=PALETTE["gray"]))
    edge_min, edge_max = results["edgetpu_descriptive_range"]
    body.append(
        svg_text(
            685,
            64,
            (
                f"mean {results['edgetpu_descriptive_mean']:.3f}; "
                f"median {results['edgetpu_descriptive_median']:.3f}"
            ),
            size=17,
            weight=700,
            fill=PALETTE["blue"],
        )
    )
    body.append(
        svg_text(
            685,
            82,
            (
                f"range {edge_min:.3f}--{edge_max:.3f}; "
                f"{results['edgetpu_positive_policy_count']}/8 positive"
            ),
            size=16,
            fill=PALETTE["blue"],
        )
    )

    edge_left, edge_right, top, bottom = 704.0, 984.0, 94.0, 208.0
    y_min, y_max = -0.5, 3.0
    mean_y = y_map(results["edgetpu_descriptive_mean"], y_min, y_max, top, bottom)
    median_y = y_map(results["edgetpu_descriptive_median"], y_min, y_max, top, bottom)
    body.append(svg_line(edge_left, mean_y, edge_right, mean_y, stroke=PALETTE["blue"], width=1.6))
    body.append(
        svg_line(
            edge_left,
            median_y,
            edge_right,
            median_y,
            stroke=PALETTE["blue"],
            width=1.2,
            dash="3,3",
        )
    )
    _contrast_panel(
        body,
        rows=results["edgetpu_policy_rows"],
        left=edge_left,
        right=edge_right,
        top=top,
        bottom=bottom,
        y_min=y_min,
        y_max=y_max,
        ticks=(0, 1, 2, 3),
        color=PALETTE["blue"],
        show_median=False,
        label_seed_suffix=True,
        font_size=15,
        marker_radius=5.5,
    )
    body.append(
        svg_text(
            edge_right - 4,
            mean_y - 5,
            "mean",
            size=13,
            weight=700,
            anchor="end",
            fill=PALETTE["blue"],
        )
    )
    body.append(
        svg_text(
            edge_right - 4, median_y + 14, "median", size=13, anchor="end", fill=PALETTE["blue"]
        )
    )
    threshold_y = y_map(0.5, y_min, y_max, top, bottom)
    body.append(svg_text(edge_left + 5, threshold_y - 4, "0.5", size=13, fill=PALETTE["red"]))
    body.append(
        svg_text(
            (edge_left + edge_right) / 2,
            250,
            "policy seed 95xx",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
        )
    )
    body.append(
        svg_text(
            665,
            (top + bottom) / 2,
            "paired return contrast",
            size=16,
            anchor="middle",
            fill=PALETTE["gray"],
            rotate=-90,
        )
    )
    return body


# --------------------------------------------------------------------------


def build(
    *,
    e14_source: Path = DEFAULT_E14_SOURCE,
    e17_source: Path = DEFAULT_E17_SOURCE,
    e18_source: Path = DEFAULT_E18_SOURCE,
    e21_source: Path = DEFAULT_E21_SOURCE,
    e23_primary_source: Path = DEFAULT_E23_PRIMARY_SOURCE,
    e23_contrast_source: Path = DEFAULT_E23_CONTRAST_SOURCE,
    e23_descriptive_source: Path = DEFAULT_E23_DESCRIPTIVE_SOURCE,
    m8_source: Path = DEFAULT_M8_SOURCE,
    m10_source: Path = DEFAULT_M10_SOURCE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    sources = {
        "e14_ant_unforced_return": e14_source.resolve(),
        "e17_fetchpush_outcome": e17_source.resolve(),
        "e18_fetchreach_outcome": e18_source.resolve(),
        "e21_fetchreach_artifact_family": e21_source.resolve(),
        "e23_primary_summary": e23_primary_source.resolve(),
        "e23_primary_policy_contrasts": e23_contrast_source.resolve(),
        "e23_descriptive_summary": e23_descriptive_source.resolve(),
        "m8_level1_robustness": m8_source.resolve(),
        "m10_calibration_budget": m10_source.resolve(),
    }
    outcomes = _extract_outcomes(
        e14_source=sources["e14_ant_unforced_return"],
        e17_source=sources["e17_fetchpush_outcome"],
        e18_source=sources["e18_fetchreach_outcome"],
        e21_source=sources["e21_fetchreach_artifact_family"],
        m8_source=sources["m8_level1_robustness"],
    )
    replication = _extract_replication(
        primary_source=sources["e23_primary_summary"],
        contrast_source=sources["e23_primary_policy_contrasts"],
        descriptive_source=sources["e23_descriptive_summary"],
    )
    row_identity = _extract_row_identity(
        family=outcomes["fetchreach_artifact_family"],
        m10_source=sources["m10_calibration_budget"],
    )

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outcomes_svg = output_dir / "figure_odi_artifact_task_outcomes.svg"
    replication_svg = output_dir / "figure_odi_cross_policy_replication.svg"
    write_svg(
        outcomes_svg,
        1000,
        240,
        _build_outcomes_svg(outcomes, replication),
    )
    write_svg(replication_svg, 1000, 270, _build_replication_svg(replication))

    manifest = {
        "figures": [
            "odi_artifact_task_outcomes",
            "odi_cross_policy_replication",
        ],
        "sources": {
            key: {"path": rel(path), "sha256": sha256(path)} for key, path in sources.items()
        },
        "key_results": {
            "artifact_task_outcomes": outcomes,
            "cross_policy_replication": replication,
            "row_identity": row_identity,
        },
        "output_svg": [_manifest_path(outcomes_svg), _manifest_path(replication_svg)],
    }
    manifest_path = output_dir / "figure_odi_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e14-source", type=Path, default=DEFAULT_E14_SOURCE)
    parser.add_argument("--e17-source", type=Path, default=DEFAULT_E17_SOURCE)
    parser.add_argument("--e18-source", type=Path, default=DEFAULT_E18_SOURCE)
    parser.add_argument("--e21-source", type=Path, default=DEFAULT_E21_SOURCE)
    parser.add_argument("--e23-primary-source", type=Path, default=DEFAULT_E23_PRIMARY_SOURCE)
    parser.add_argument("--e23-contrast-source", type=Path, default=DEFAULT_E23_CONTRAST_SOURCE)
    parser.add_argument(
        "--e23-descriptive-source",
        type=Path,
        default=DEFAULT_E23_DESCRIPTIVE_SOURCE,
    )
    parser.add_argument("--m8-source", type=Path, default=DEFAULT_M8_SOURCE)
    parser.add_argument("--m10-source", type=Path, default=DEFAULT_M10_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    manifest = build(
        e14_source=args.e14_source,
        e17_source=args.e17_source,
        e18_source=args.e18_source,
        e21_source=args.e21_source,
        e23_primary_source=args.e23_primary_source,
        e23_contrast_source=args.e23_contrast_source,
        e23_descriptive_source=args.e23_descriptive_source,
        m8_source=args.m8_source,
        m10_source=args.m10_source,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
