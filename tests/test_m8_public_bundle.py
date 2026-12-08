from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "docs/mlforsystems2026/M8/2026-08-23_results"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_m8_public_bundle_tracks_all_episode_rows_and_hashes() -> None:
    manifest = json.loads(
        (BUNDLE_DIR / "m8_public_bundle_manifest.json").read_text(encoding="utf-8")
    )
    episode = manifest["episode_table"]
    archive = REPO_ROOT / episode["path"]
    assert _sha256(archive) == episode["sha256"]

    with gzip.open(archive, mode="rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert len(rows) == episode["row_count"] == 24_576
    assert {row["level"] for row in rows} == {"level0", "level1"}

    for entry in (
        manifest["analysis_files"]
        + manifest["result_files"]
        + [manifest["lock_config"], manifest["outcome_summary"]]
    ):
        assert _sha256(REPO_ROOT / entry["path"]) == entry["sha256"]


def test_m8_policy_p_value_labels_raw_and_holm_separately() -> None:
    summary = json.loads(
        (BUNDLE_DIR / "m8_result_summary.json").read_text(encoding="utf-8")
    )
    policy = summary["primary"]["level1_eight_policy_contrast"]
    assert policy["exact_two_sided_sign_flip_raw_p"] == 0.0078125
    assert policy["holm_p_across_m8_primary_tests"] == 0.0078125
    assert summary["primary"]["level1_eight_rule_family"][
        "holm_p_across_m8_primary_tests"
    ] < policy["holm_p_across_m8_primary_tests"]
