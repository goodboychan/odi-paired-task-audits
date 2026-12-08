#!/usr/bin/env python3
"""Package the M8 matched-level outcome rows as a deterministic public bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPISODE_TABLE = (
    REPO_ROOT
    / "runs/mlforsystems2026/M8/dfc_level1_robustness_v1/stage_b_task/outcomes/"
    "m8_matched_level_episode_table.csv"
)
DEFAULT_OUTCOME_SUMMARY = (
    REPO_ROOT
    / "runs/mlforsystems2026/M8/dfc_level1_robustness_v1/stage_b_task/outcomes/"
    "m8_task_outcome_summary.json"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "docs/mlforsystems2026/M8/2026-08-23_results"
)
LOCK_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m8_dfc_level1_stage_b_v1.json"
ANALYSIS_FILES = (
    REPO_ROOT / "scripts/analyze_mlforsystems_m8_task_outcomes.py",
    REPO_ROOT / "scripts/analyze_mlforsystems_m8_range_change_sensitivity.py",
    REPO_ROOT / "scripts/package_mlforsystems_m8_results.py",
)
RESULT_FILES = (
    DEFAULT_OUTPUT_DIR / "m8_result_summary.json",
    DEFAULT_OUTPUT_DIR / "m8_range_change_sensitivity.json",
    DEFAULT_OUTPUT_DIR / "m8_family_condition_summary.csv",
    DEFAULT_OUTPUT_DIR / "m8_policy_contrasts.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def _row_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _line in handle) - 1, 0)


def _write_deterministic_gzip(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_handle, destination.open("wb") as output_handle:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=9,
            fileobj=output_handle,
            mtime=0,
        ) as gzip_handle:
            shutil.copyfileobj(input_handle, gzip_handle)


def package(
    episode_table: Path = DEFAULT_EPISODE_TABLE,
    outcome_summary: Path = DEFAULT_OUTCOME_SUMMARY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, object]:
    episode_table = episode_table.resolve()
    outcome_summary = outcome_summary.resolve()
    output_dir = output_dir.resolve()
    required = (episode_table, outcome_summary, LOCK_CONFIG, *ANALYSIS_FILES, *RESULT_FILES)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    archive_path = output_dir / "m8_matched_level_episode_table.csv.gz"
    summary_copy = output_dir / "m8_task_outcome_summary.json"
    _write_deterministic_gzip(episode_table, archive_path)
    shutil.copyfile(outcome_summary, summary_copy)

    row_count = _row_count(episode_table)
    if row_count != 24_576:
        raise ValueError(f"expected 24,576 M8 episode rows, found {row_count}")

    manifest: dict[str, object] = {
        "schema_version": 1,
        "bundle_id": "mlforsystems2026_m8_matched_level_outcomes_v1",
        "evidence_status": "outcome-informed robustness factorial",
        "lock_commits": {
            "superseded_stage_a": "d387a04",
            "construction_matched_amendment": "47796e7",
            "stage_b_outcome_lock": "2c4423a",
        },
        "lock_config": {
            "path": _display_path(LOCK_CONFIG),
            "sha256": _sha256(LOCK_CONFIG),
        },
        "episode_table": {
            "path": _display_path(archive_path),
            "sha256": _sha256(archive_path),
            "uncompressed_sha256": _sha256(episode_table),
            "row_count": row_count,
        },
        "outcome_summary": {
            "path": _display_path(summary_copy),
            "sha256": _sha256(summary_copy),
        },
        "analysis_files": [
            {"path": _display_path(path), "sha256": _sha256(path)}
            for path in ANALYSIS_FILES
        ],
        "result_files": [
            {"path": _display_path(path), "sha256": _sha256(path)}
            for path in RESULT_FILES
        ],
    }
    manifest_path = output_dir / "m8_public_bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-table", type=Path, default=DEFAULT_EPISODE_TABLE)
    parser.add_argument("--outcome-summary", type=Path, default=DEFAULT_OUTCOME_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    manifest = package(args.episode_table, args.outcome_summary, args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
