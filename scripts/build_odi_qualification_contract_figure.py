#!/usr/bin/env python3
"""Build the compact ODI qualification-contract figure.

The figure visualizes the paper's three-way decision rule using three observed
Hailo deployment instances.
"""

from __future__ import annotations

import argparse
import csv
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
    svg_circle,
    svg_line,
    svg_rect,
    svg_text,
    write_svg,
    x_map,
    y_map,
)


DEFAULT_SOURCE = (
    REPO_ROOT
    / "docs/iclr27/E21/2026-08-03_results/e21_condition_results.csv"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "paper/odi2026/figures/figure_odi_qualification_contract.svg"
)

CANVAS_WIDTH = 1000
CANVAS_HEIGHT = 260
RETURN_LIMIT = 0.50
SUCCESS_FLOOR = 0.95

EXAMPLES = (
    {
        "condition": "e20_hailo_even_episodes",
        "artifact": "even",
        "decision": "PASS",
        "color": PALETTE["green"],
        "box_fill": "#D9EBDD",
        "label_dx": 78,
        # Keep both lines above the adjacent odd-episodes interval; placing
        # PASS below the point makes it overlap that rectangle after scaling.
        "artifact_dy": -20,
        "decision_dy": 2,
        "anchor": "start",
    },
    {
        "condition": "e20_hailo_odd_episodes",
        "artifact": "odd",
        "decision": "INDETERMINATE",
        "color": PALETTE["yellow"],
        "box_fill": "#F4EFCB",
        "label_dx": 91,
        "artifact_dy": -5,
        "decision_dy": 19,
        "anchor": "start",
    },
    {
        "condition": "e20_hailo_fixed_random",
        "artifact": "fixed-random",
        "decision": "FAIL",
        "color": PALETTE["red"],
        "box_fill": "#FBE1E5",
        "label_dx": -140,
        "artifact_dy": -10,
        "decision_dy": 14,
        "anchor": "end",
    },
)


def _read_examples(source: Path) -> list[dict[str, Any]]:
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = {row["condition"]: row for row in csv.DictReader(handle)}

    examples: list[dict[str, Any]] = []
    for spec in EXAMPLES:
        condition = str(spec["condition"])
        if condition not in rows:
            raise ValueError(f"missing {condition} in {source}")
        row = rows[condition]
        success = float(row["terminal_success_rate"])
        success_loss = float(row["fp32_minus_condition_terminal_success"])
        if not math.isclose(success + success_loss, 1.0, abs_tol=1e-12):
            raise ValueError(
                f"{condition} does not use the unit-success FP32 reference"
            )
        example = {
            **spec,
            "return": float(row["fp32_minus_condition_return"]),
            "return_low": float(row["return_degradation_ci_low"]),
            "return_high": float(row["return_degradation_ci_high"]),
            "success": success,
            # The source stores FP32-minus-deployment success loss, so its
            # interval reverses when expressed as deployment success.
            "success_low": 1.0
            - float(row["terminal_success_loss_ci_high"]),
            "success_high": 1.0
            - float(row["terminal_success_loss_ci_low"]),
        }
        if (
            example["return_high"] <= RETURN_LIMIT
            and example["success_low"] >= SUCCESS_FLOOR
        ):
            decision = "PASS"
        elif (
            example["return_low"] > RETURN_LIMIT
            or example["success_high"] < SUCCESS_FLOOR
        ):
            decision = "FAIL"
        else:
            decision = "INDETERMINATE"
        if decision != spec["decision"]:
            raise ValueError(
                f"{condition} is {decision}, expected {spec['decision']}"
            )
        examples.append(example)
    return examples


def _confidence_box(
    body: list[str],
    *,
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
    point_x: float,
    point_y: float,
    color: str,
    box_fill: str,
) -> None:
    width = max(2.0, x_high - x_low)
    height = max(2.0, y_low - y_high)
    body.append(
        svg_rect(
            x_low,
            y_high,
            width,
            height,
            fill=box_fill,
            stroke=color,
            rx=2,
            opacity=1.0,
        )
    )
    body.append(svg_line(x_low, point_y, x_high, point_y, stroke=color, width=3.0))
    body.append(svg_line(point_x, y_high, point_x, y_low, stroke=color, width=3.0))
    cap = 7.0
    body.append(svg_line(x_low, point_y - cap, x_low, point_y + cap, stroke=color, width=2.0))
    body.append(svg_line(x_high, point_y - cap, x_high, point_y + cap, stroke=color, width=2.0))
    body.append(svg_line(point_x - cap, y_high, point_x + cap, y_high, stroke=color, width=2.0))
    body.append(svg_line(point_x - cap, y_low, point_x + cap, y_low, stroke=color, width=2.0))
    body.append(
        svg_circle(
            point_x,
            point_y,
            7.0,
            fill=color,
            stroke=PALETTE["dark"],
            stroke_width=1.2,
        )
    )


def build(source: Path, output: Path) -> Path:
    examples = _read_examples(source)
    body: list[str] = []

    plot_left = 94.0
    plot_right = 975.0
    plot_top = 10.0
    plot_bottom = 190.0
    x_min, x_max = 0.08, 0.56
    y_min, y_max = 0.90, 0.985

    x_limit = x_map(RETURN_LIMIT, x_min, x_max, plot_left, plot_right)
    y_floor = y_map(SUCCESS_FLOOR, y_min, y_max, plot_top, plot_bottom)

    # Only the upper-left region satisfies both application limits.  A point
    # inside it is insufficient: the entire bounds rectangle must be inside.
    body.append(
        svg_rect(
            plot_left,
            plot_top,
            x_limit - plot_left,
            y_floor - plot_top,
            fill="#EFF7F0",
            opacity=1.0,
        )
    )
    body.append(
        svg_text(
            x_limit - 13,
            plot_top + 21,
            "CONTRACT REGION",
            size=16,
            weight=700,
            fill=PALETTE["green"],
            anchor="end",
        )
    )

    x_ticks = (0.10, 0.20, 0.30, 0.40, 0.50)
    for value in x_ticks:
        x = x_map(value, x_min, x_max, plot_left, plot_right)
        body.append(svg_line(x, plot_top, x, plot_bottom, stroke=PALETTE["grid"], width=0.9))
        body.append(svg_text(x, plot_bottom + 23, f"{value:.2f}", size=15, anchor="middle"))

    y_ticks = (0.90, 0.92, 0.94, 0.95, 0.96, 0.98)
    for value in y_ticks:
        y = y_map(value, y_min, y_max, plot_top, plot_bottom)
        body.append(svg_line(plot_left, y, plot_right, y, stroke=PALETTE["grid"], width=0.9))
        body.append(svg_text(plot_left - 11, y + 5, f"{100 * value:.0f}%", size=15, anchor="end"))

    body.append(svg_line(plot_left, plot_bottom, plot_right, plot_bottom, stroke=PALETTE["dark"], width=1.5))
    body.append(svg_line(plot_left, plot_top, plot_left, plot_bottom, stroke=PALETTE["dark"], width=1.5))
    body.append(svg_line(x_limit, plot_top, x_limit, plot_bottom, stroke=PALETTE["red"], width=2.2, dash="7 5"))
    body.append(svg_line(plot_left, y_floor, plot_right, y_floor, stroke=PALETTE["red"], width=2.2, dash="7 5"))
    for row in examples:
        point_x = x_map(float(row["return"]), x_min, x_max, plot_left, plot_right)
        point_y = y_map(float(row["success"]), y_min, y_max, plot_top, plot_bottom)
        x_low = x_map(float(row["return_low"]), x_min, x_max, plot_left, plot_right)
        x_high = x_map(float(row["return_high"]), x_min, x_max, plot_left, plot_right)
        y_low = y_map(float(row["success_low"]), y_min, y_max, plot_top, plot_bottom)
        y_high = y_map(float(row["success_high"]), y_min, y_max, plot_top, plot_bottom)
        _confidence_box(
            body,
            x_low=x_low,
            x_high=x_high,
            y_low=y_low,
            y_high=y_high,
            point_x=point_x,
            point_y=point_y,
            color=str(row["color"]),
            box_fill=str(row["box_fill"]),
        )
        body.append(
            svg_text(
                point_x + float(row["label_dx"]),
                point_y + float(row["artifact_dy"]),
                row["artifact"],
                size=14,
                weight=600,
                fill=PALETTE["dark"],
                anchor=str(row["anchor"]),
            )
        )
        body.append(
            svg_text(
                point_x + float(row["label_dx"]),
                point_y + float(row["decision_dy"]),
                row["decision"],
                size=16,
                weight=700,
                fill=str(row["color"]),
                anchor=str(row["anchor"]),
            )
        )

    body.append(
        svg_text(
            plot_left + 10,
            plot_bottom - 9,
            "phase-middle: ΔR ≈ 15.1, success 21.4% — off scale",
            size=15,
            weight=600,
            fill=PALETTE["red"],
            anchor="start",
        )
    )

    body.append(
        svg_text(
            (plot_left + plot_right) / 2,
            248,
            "Paired return loss (FP32 - deployed)",
            size=17,
            anchor="middle",
        )
    )
    body.append(
        svg_text(
            24,
            (plot_top + plot_bottom) / 2,
            "Terminal success",
            size=17,
            anchor="middle",
            rotate=-90,
        )
    )

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_svg(output, CANVAS_WIDTH, CANVAS_HEIGHT, body)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(build(args.source.resolve(), args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
