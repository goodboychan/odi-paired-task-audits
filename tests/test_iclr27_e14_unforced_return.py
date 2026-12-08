from __future__ import annotations

import json
from pathlib import Path

import pytest

from aep.iclr27.e14 import primary_interpretation, seed_block, validate_lock


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs/iclr27_e14_ant73102_unforced_return_v1.json"


def _config() -> dict[str, object]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_e14_lock_fixes_fresh_unforced_return_family() -> None:
    config = _config()
    checks = validate_lock(config)
    assert checks
    assert all(check["pass"] for check in checks)
    assert seed_block(config["evaluation"]) == list(range(81101, 81421))


def test_e14_lock_rejects_e13_seed_reuse() -> None:
    config = _config()
    config["evaluation"]["seed_start"] = 79101
    with pytest.raises(ValueError, match="E13 stress"):
        validate_lock(config)


def test_e14_lock_rejects_return_threshold_change() -> None:
    config = _config()
    config["primary_inference"]["practical_threshold_return"] = 200.0
    with pytest.raises(ValueError, match="threshold is fixed at 250"):
        validate_lock(config)


@pytest.mark.parametrize(
    ("low", "high", "pvalue", "expected"),
    [
        (300.0, 700.0, 0.01, "detected_practically_large_degradation"),
        (20.0, 200.0, 0.01, "detected_positive_below_practical_threshold"),
        (-100.0, 100.0, 0.80, "bounded_within_250_return"),
        (-400.0, 300.0, 0.80, "inconclusive"),
    ],
)
def test_primary_interpretation(
    low: float, high: float, pvalue: float, expected: str
) -> None:
    assert (
        primary_interpretation(
            ci_low=low,
            ci_high=high,
            holm_p=pvalue,
            alpha=0.05,
            practical_threshold=250.0,
        )
        == expected
    )
