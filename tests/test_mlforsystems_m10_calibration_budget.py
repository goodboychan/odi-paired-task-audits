from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compile_mlforsystems_m10_calibration_budget import (  # noqa: E402
    CLAMP_MARKER,
    LOCKED_STATUS,
    _load_cells,
    _log_gate,
)

CONFIG_PATH = (
    REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_a_v1.json"
)
SPECS = (
    "level0_calibset64",
    "level0_calibset256",
    "level3_calibset64",
    "level3_calibset256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _spec_log(spec_name: str, config: dict) -> str:
    spec = config["compile_contract"]["build_specs"][spec_name]
    lines = [
        "[info] No GPU chosen and no suitable GPU found, falling back to CPU.",
        f"[info] Using dataset with {spec['expected_calibration_entries']} entries for calibration",
    ]
    if spec["expected_adaround_entries"] is not None:
        lines.append(
            f"[info] Using dataset with {spec['expected_adaround_entries']} entries for Adaround"
        )
    lines += [f"[info] {line}" for line in spec["required_log_lines"]]
    lines += [f"[info] {line}" for line in spec["required_substrings"]]
    return "\n".join(lines) + "\n"


def test_stage_a_lock_is_outcome_blind() -> None:
    config = _config()
    assert config["status"] == LOCKED_STATUS
    assert config["scope"]["task_outcomes_authorized"] is False
    disclosure = config["outcome_access_disclosure"]
    assert disclosure["m10_task_outcomes_accessed"] is False
    assert disclosure["m9_learned_level_outcomes_known"] is True
    assert config["stage_b_contract"]["status"] == "not_yet_locked"


def test_build_specs_cross_level_and_calibset_size() -> None:
    specs = _config()["compile_contract"]["build_specs"]
    assert tuple(specs) == SPECS
    seen = {(s["optimization_level"], s["calibset_size"]) for s in specs.values()}
    assert seen == {(0, 64), (0, 256), (3, 64), (3, 256)}
    for name, spec in specs.items():
        path = REPO_ROOT / spec["path"]
        assert _sha256(path) == spec["sha256"]
        body = path.read_text(encoding="utf-8")
        assert f"optimization_level={spec['optimization_level']}" in body
        assert f"calibset_size={spec['calibset_size']}" in body
        assert spec["expected_calibration_entries"] == spec["calibset_size"], name


def test_adaround_runs_unclamped_at_both_calibset_sizes() -> None:
    """Supplied rows, not calibset_size, drive the learned stage's dataset size."""
    specs = _config()["compile_contract"]["build_specs"]
    assert specs["level3_calibset64"]["expected_adaround_entries"] == 256
    assert specs["level3_calibset256"]["expected_adaround_entries"] == 256
    assert specs["level0_calibset64"]["expected_adaround_entries"] is None
    assert specs["level0_calibset256"]["expected_adaround_entries"] is None


def test_counts_and_no_clamp_gate() -> None:
    contract = _config()["compile_contract"]
    assert contract["expected_base_cell_count"] == 8
    assert contract["expected_artifact_count"] == 32
    assert contract["expected_base_cell_count"] * len(SPECS) == 32
    assert contract["expected_supplied_rows"] == 256
    assert "No build in M10 may emit" in contract["no_clamp_gate"]


def test_subset_disclosure_names_the_stride_difference() -> None:
    """The M9 64-row arrays are a stride-4 subsample, not the head block."""
    contract = _config()["compile_contract"]
    disclosure = contract["subset_disclosure"]
    assert "stride-4" in disclosure
    assert "first 64 rows" in disclosure
    prohibited = " ".join(_config()["scope"]["prohibited_interpretations"])
    assert "matched rebuilds of the M9 level-0 cells" in prohibited
    assert "same-multiset contrast" in prohibited


@pytest.mark.requires_local_artifacts(
    "runs/iclr27/E20/fetchreach_calibration_match_v1/family/"
    "calibration_family_manifest.json",
)
def test_cells_load_and_confirm_the_stride_disclosure() -> None:
    cells = _load_cells(_config())
    assert len(cells) == 8
    assert {row["supplied_rows"] for row in cells} == {256}
    assert {row["policy_seed"] for row in cells} == {9500}
    assert all(row["m9_stride_array_is_head_block"] is False for row in cells)
    assert len({row["cell_id"] for row in cells}) == 8


@pytest.mark.parametrize("spec_name", SPECS)
def test_log_gate_accepts_the_expected_log(spec_name: str) -> None:
    config = _config()
    record = _log_gate(_spec_log(spec_name, config), config, "cell", spec_name)
    spec = config["compile_contract"]["build_specs"][spec_name]
    assert record["reported_calibration_entries"] == spec["expected_calibration_entries"]
    assert record["reported_adaround_entries"] == spec["expected_adaround_entries"]
    assert record["clamped"] is False


@pytest.mark.parametrize("spec_name", SPECS)
def test_log_gate_rejects_a_clamped_build(spec_name: str) -> None:
    config = _config()
    log = _spec_log(spec_name, config) + f"[warning] Adaround: {CLAMP_MARKER} of 256\n"
    with pytest.raises(RuntimeError, match="no-clamp gate failed"):
        _log_gate(log, config, "cell", spec_name)


@pytest.mark.parametrize("spec_name", SPECS)
def test_log_gate_rejects_a_wrong_calibration_entry_count(spec_name: str) -> None:
    config = _config()
    spec = config["compile_contract"]["build_specs"][spec_name]
    log = _spec_log(spec_name, config).replace(
        f"Using dataset with {spec['expected_calibration_entries']} entries for calibration",
        "Using dataset with 32 entries for calibration",
    )
    with pytest.raises(RuntimeError, match="calibration-entry gate failed"):
        _log_gate(log, config, "cell", spec_name)


@pytest.mark.parametrize("spec_name", ["level3_calibset64", "level3_calibset256"])
def test_log_gate_rejects_a_shrunken_adaround_dataset(spec_name: str) -> None:
    config = _config()
    log = _spec_log(spec_name, config).replace(
        "Using dataset with 256 entries for Adaround",
        "Using dataset with 64 entries for Adaround",
    )
    with pytest.raises(RuntimeError, match="Adaround-entry gate failed"):
        _log_gate(log, config, "cell", spec_name)


def test_stage_b_contract_preregisters_the_bimodality_check() -> None:
    planned = " ".join(_config()["stage_b_contract"]["planned_secondary"])
    assert "phase_middle and phase_late" in planned
    assert "0.5 practical threshold" in planned
    assert "budget contrast" in planned
    assert "subset contrast" in planned
    tests = _config()["stage_b_contract"]["planned_primary_tests"]
    assert len(tests) == 2
    assert "Holm" in _config()["stage_b_contract"]["planned_multiplicity"]


# --- Stage B ---------------------------------------------------------------

from scripts.run_mlforsystems_m10_task_outcomes import (  # noqa: E402
    _condition_specs,
)

STAGE_B_PATH = (
    REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_b_v1.json"
)


def _stage_b() -> dict:
    return json.loads(STAGE_B_PATH.read_text(encoding="utf-8"))


def test_stage_b_lock_is_declared_before_outcomes() -> None:
    config = _stage_b()
    assert config["status"] == "locked_before_m10_task_outcomes"
    assert config["task_outcomes_authorized"] is True
    disclosure = config["outcome_access_disclosure"]
    assert disclosure["m10_task_outcomes_accessed"] is False
    assert disclosure["m9_learned_level_outcomes_known"] is True
    assert disclosure["bimodality_finding_known"] is True
    assert config["stage_a_lock_commit"] == "70a598d"


def test_stage_b_counts_and_conditions() -> None:
    config = _stage_b()
    evaluation = config["evaluation"]
    assert tuple(evaluation["build_specs"]) == SPECS
    assert evaluation["expected_condition_count"] == 32
    assert evaluation["expected_episode_count"] == 8 * 4 * 1024
    assert len(config["artifacts"]) == 32
    assert len(_condition_specs(config)) == 32
    assert {row["build_spec"] for row in config["artifacts"]} == set(SPECS)


def test_primary_is_the_two_full_budget_specs() -> None:
    primary = _stage_b()["primary_inference"]
    assert primary["specs"] == ["level0_calibset256", "level3_calibset256"]
    assert len(primary["tests"]) == 2
    assert "two full-budget headline tests" in primary["multiplicity"]
    assert primary["practical_threshold_return"] == 0.5
    assert primary["alpha"] == 0.05


def test_secondary_contrast_pairs_are_well_formed() -> None:
    secondary = _stage_b()["secondary_inference"]
    assert secondary["budget_contrasts"] == {
        "level0_budget": ["level0_calibset64", "level0_calibset256"],
        "level3_budget": ["level3_calibset64", "level3_calibset256"],
    }
    assert secondary["level_contrasts"] == {
        "calibset64_level": ["level0_calibset64", "level3_calibset64"],
        "calibset256_level": ["level0_calibset256", "level3_calibset256"],
    }
    for pair in list(secondary["budget_contrasts"].values()) + list(
        secondary["level_contrasts"].values()
    ):
        assert len(pair) == 2 and all(name in SPECS for name in pair)


def test_bimodality_check_is_carried_from_the_stage_a_lock() -> None:
    check = _stage_b()["secondary_inference"]["bimodality_check"]
    assert "phase_middle and phase_late" in check
    assert "0.5 practical threshold" in check
    assert "before outcome access" in check
    prohibited = " ".join(_stage_b()["scope"]["prohibited_interpretations"])
    assert "bimodality analyses may rescue a missed primary result" in prohibited
