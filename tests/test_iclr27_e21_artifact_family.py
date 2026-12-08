from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from aep.iclr27.e21 import (
    CONDITIONS,
    E20_CANDIDATE_IDS,
    SCALAR_MATCHED_PAIRS,
    batched_sign_flip_pvalue,
    condition_summary,
    family_range_bootstrap,
    family_interpretation,
    pair_interpretation,
    validate_outcome_lock,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/iclr27_e21_fetchreach_artifact_family_v1.json"


def _config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_e21_lock_fixes_complete_family_and_fresh_seed_block() -> None:
    config = _config()
    checks = validate_outcome_lock(config)

    assert checks
    assert all(check["pass"] for check in checks)
    assert len(E20_CANDIDATE_IDS) == 16
    assert len(CONDITIONS) == 19
    assert tuple(config["fixed_family"]["scalar_matched_pairs"]) == tuple(
        list(pair) for pair in SCALAR_MATCHED_PAIRS
    )
    assert set(range(103101, 104125)).isdisjoint(range(101101, 101613))
    assert set(range(103101, 104125)).isdisjoint(range(102101, 102613))


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda config: config["fixed_family"]["candidate_ids"].pop(),
            "all 16 pre-existing",
        ),
        (
            lambda config: config["evaluation"].update({"seed_count": 2048}),
            "fresh 1024-seed",
        ),
        (
            lambda config: config["outcome_access_disclosure"].update(
                {"fresh_e21_outcomes_accessed": True}
            ),
            "were not accessed",
        ),
        (
            lambda config: config["primary_inference"].update(
                {"practical_threshold_return": 0.25}
            ),
            "practical threshold",
        ),
    ],
)
def test_e21_lock_rejects_post_lock_changes(mutator, message: str) -> None:
    config = copy.deepcopy(_config())
    mutator(config)
    with pytest.raises(ValueError, match=message):
        validate_outcome_lock(config)


def test_e21_fixed_artifact_manifest_is_complete_and_current() -> None:
    config = _config()
    manifest_record = config["artifact_manifest"]
    manifest_path = REPO_ROOT / manifest_record["path"]

    assert _sha256(manifest_path) == manifest_record["sha256"]
    entries = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        digest, relative_path = line.split(maxsplit=1)
        entries.append((digest, relative_path.strip()))

    assert len(entries) == manifest_record["file_count"] == 21
    assert len({relative_path for _, relative_path in entries}) == 21
    for expected, relative_path in entries:
        path = REPO_ROOT / relative_path
        assert path.is_file(), relative_path
        assert _sha256(path) == expected, relative_path


def test_e21_fixed_inputs_and_runtime_hashes_are_current() -> None:
    config = _config()
    for record in [*config["fixed_inputs"], *config["locked_runtime_files"]]:
        path = REPO_ROOT / record["path"]
        assert path.is_file(), record["path"]
        assert _sha256(path) == record["sha256"], record["path"]


def test_e21_resume_summary_parses_csv_booleans() -> None:
    rows = [
        {
            "return": "-1.0",
            "initial_goal_distance_m": "0.1",
            "final_goal_distance_m": "0.02",
            "minimum_goal_distance_m": "0.01",
            "terminal_success": "False",
            "ever_success": "True",
            "nonfinite": "False",
        },
        {
            "return": "-2.0",
            "initial_goal_distance_m": "0.2",
            "final_goal_distance_m": "0.10",
            "minimum_goal_distance_m": "0.05",
            "terminal_success": "True",
            "ever_success": "True",
            "nonfinite": "False",
        },
    ]

    summary = condition_summary(rows)
    assert summary["terminal_success_rate"] == pytest.approx(0.5)
    assert summary["ever_success_rate"] == pytest.approx(1.0)
    assert summary["nonfinite_episode_count"] == 0


def test_e21_sign_flip_and_family_bootstrap_are_deterministic() -> None:
    differences = np.asarray([1.0, 1.5, 0.8, 1.2, 0.9, 1.3, 1.1, 1.4])
    first = batched_sign_flip_pvalue(differences, draws=10_000, seed=21)
    second = batched_sign_flip_pvalue(differences, draws=10_000, seed=21)
    assert first == second
    assert first < 0.02
    assert batched_sign_flip_pvalue(np.zeros(8), draws=100, seed=21) == 1.0

    matrix = np.column_stack([np.arange(20), np.arange(20) + 2.0, np.arange(20) - 1.0])
    interval_a = family_range_bootstrap(matrix, reps=500, seed=21)
    interval_b = family_range_bootstrap(matrix, reps=500, seed=21)
    assert interval_a == interval_b
    assert interval_a == pytest.approx((3.0, 3.0))


@pytest.mark.parametrize(
    ("holm_p", "range_low", "expected"),
    [
        (0.20, 1.0, "family_heterogeneity_not_detected"),
        (0.01, 0.6, "family_heterogeneity_detected_and_practically_large"),
        (0.01, 0.4, "family_heterogeneity_detected_below_or_crossing_practical_threshold"),
    ],
)
def test_e21_family_interpretation(holm_p: float, range_low: float, expected: str) -> None:
    assert (
        family_interpretation(
            holm_p=holm_p,
            range_ci_low=range_low,
            practical_threshold=0.5,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("low", "high", "holm_p", "expected"),
    [
        (0.6, 0.9, 0.01, "candidate_a_practically_better"),
        (-0.9, -0.6, 0.01, "candidate_b_practically_better"),
        (0.1, 0.4, 0.01, "pair_difference_detected_below_or_crossing_practical_threshold"),
        (-0.2, 0.2, 0.20, "pair_difference_bounded_within_practical_threshold"),
        (-0.8, 0.2, 0.20, "pair_difference_inconclusive"),
    ],
)
def test_e21_pair_interpretation(
    low: float,
    high: float,
    holm_p: float,
    expected: str,
) -> None:
    assert (
        pair_interpretation(
            ci_low=low,
            ci_high=high,
            holm_p=holm_p,
            practical_threshold=0.5,
        )
        == expected
    )
