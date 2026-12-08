#!/usr/bin/env python3
"""Quantify the post-outcome M8 change in the selection-aware family range."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m8_dfc_level1_stage_b_v1.json"
DEFAULT_SUMMARY = (
    REPO_ROOT
    / "docs/mlforsystems2026/M8/2026-08-23_results/m8_result_summary.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "docs/mlforsystems2026/M8/2026-08-23_results/"
    "m8_range_change_sensitivity.json"
)
DEFAULT_BOOTSTRAP_SEED = 20260834
DEFAULT_BOOTSTRAP_REPLICATES = 20_000


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _family_matrix(
    rows: list[dict[str, str]], variants: list[str], level: str
) -> np.ndarray:
    selected = [
        row
        for row in rows
        if row["cohort"] == "single_policy_eight_rule_family"
        and row["level"] == level
    ]
    seeds = sorted({int(row["episode_seed"]) for row in selected})
    by_key = {
        (int(row["episode_seed"]), row["variant_id"]): float(row["return"])
        for row in selected
    }
    if len(by_key) != len(seeds) * len(variants):
        raise ValueError(f"incomplete {level} family matrix")
    return np.asarray(
        [[by_key[(seed, variant)] for variant in variants] for seed in seeds],
        dtype=np.float64,
    )


def paired_selection_aware_range_change(
    level0: np.ndarray,
    level1: np.ndarray,
    *,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Bootstrap range(level1)-range(level0), reselecting extrema each time."""

    values0 = np.asarray(level0, dtype=np.float64)
    values1 = np.asarray(level1, dtype=np.float64)
    if values0.shape != values1.shape or values0.ndim != 2:
        raise ValueError("level matrices must have one matching two-dimensional shape")
    if values0.shape[0] < 2 or values0.shape[1] < 2:
        raise ValueError("range change requires at least two clusters and two artifacts")
    if bootstrap_replicates < 1 or chunk_size < 1:
        raise ValueError("bootstrap counts must be positive")
    if not np.all(np.isfinite(values0)) or not np.all(np.isfinite(values1)):
        raise ValueError("level matrices must be finite")

    def family_range(values: np.ndarray) -> float:
        means = np.mean(values, axis=0)
        return float(np.max(means) - np.min(means))

    range0 = family_range(values0)
    range1 = family_range(values1)
    rng = np.random.default_rng(bootstrap_seed)
    changes = np.empty(bootstrap_replicates, dtype=np.float64)
    cluster_count = values0.shape[0]
    for start in range(0, bootstrap_replicates, chunk_size):
        stop = min(start + chunk_size, bootstrap_replicates)
        indices = rng.integers(0, cluster_count, size=(stop - start, cluster_count))
        means0 = np.mean(values0[indices], axis=1)
        means1 = np.mean(values1[indices], axis=1)
        ranges0 = np.max(means0, axis=1) - np.min(means0, axis=1)
        ranges1 = np.max(means1, axis=1) - np.min(means1, axis=1)
        changes[start:stop] = ranges1 - ranges0

    lower, upper = np.quantile(changes, [0.025, 0.975])
    return {
        "cluster_count": int(cluster_count),
        "artifact_count": int(values0.shape[1]),
        "level0_range": range0,
        "level1_range": range1,
        "level1_minus_level0_range_change": range1 - range0,
        "paired_selection_aware_bootstrap_95_ci": [float(lower), float(upper)],
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_replicates": int(bootstrap_replicates),
    }


def analyze(
    *,
    config_path: Path,
    summary_path: Path,
    output_path: Path,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    config = _read_json(config_path)
    summary = _read_json(summary_path)
    if _sha256(config_path) != summary["config_sha256"]:
        raise ValueError("locked config no longer matches the M8 result summary")
    episode_table = _resolve(summary["episode_table_path"])
    if _sha256(episode_table) != summary["episode_table_sha256"]:
        raise ValueError("episode table no longer matches the M8 result summary")

    variants = [
        str(value) for value in config["evaluation"]["single_policy_family"]["variants"]
    ]
    rows = _read_csv(episode_table)
    level0 = _family_matrix(rows, variants, "level0")
    level1 = _family_matrix(rows, variants, "level1")
    result = paired_selection_aware_range_change(
        level0,
        level1,
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
    )
    threshold = float(config["primary_inference"]["practical_threshold_return"])
    lower, upper = result["paired_selection_aware_bootstrap_95_ci"]
    output = {
        "schema_version": 1,
        "analysis_status": "post_outcome_secondary_sensitivity",
        "locked_primary_analysis_changed": False,
        "reason": (
            "Added after review to quantify the matched optimization-level change "
            "in the eight-rule family range."
        ),
        "source_result_summary_path": str(summary_path.relative_to(REPO_ROOT)),
        "source_result_summary_sha256": _sha256(summary_path),
        "episode_table_path": str(episode_table.relative_to(REPO_ROOT)),
        "episode_table_sha256": _sha256(episode_table),
        "estimand": (
            "selection-aware range(level1) minus selection-aware range(level0), "
            "with best and worst artifacts reselected in every paired reset-seed bootstrap"
        ),
        "cluster_unit": "paired episode/reset seed",
        "result": result,
        "practical_threshold_return": threshold,
        "post_outcome_interval_within_plus_minus_threshold": bool(
            lower >= -threshold and upper <= threshold
        ),
        "interpretation_boundary": (
            "This interval was not part of the locked M8 primary family and is not a "
            "confirmatory equivalence test."
        ),
    }
    rendered = json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES
    )
    args = parser.parse_args()
    analyze(
        config_path=args.config.resolve(),
        summary_path=args.summary.resolve(),
        output_path=args.output.resolve(),
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
