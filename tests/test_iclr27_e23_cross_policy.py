from __future__ import annotations

import copy
import csv
import json
import runpy
from pathlib import Path

import pytest

from aep.iclr27.e23 import (
    POLICY_SEEDS,
    capability_family_decision,
    validate_panel_design,
    validate_pretraining_lock,
)
from aep.iclr27.e18 import sha256_file


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/iclr27_e23_fetchreach_cross_policy_v1.json"
MEASUREMENT_CONFIG_PATH = (
    REPO_ROOT / "configs/iclr27_e23_measurement_diagnostic_v1.json"
)
PREPARE_SCRIPT = runpy.run_path(
    str(REPO_ROOT / "scripts/prepare_iclr27_e23_policy_panels.py")
)
qualified_rows = PREPARE_SCRIPT["_qualified_rows"]


def _config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_e23_lock_fixes_policy_family_and_prohibits_backend_outcomes() -> None:
    config = _config()
    checks = validate_pretraining_lock(config)

    assert checks
    assert all(check["pass"] for check in checks)
    assert tuple(config["training"]["policy_seeds"]) == POLICY_SEEDS
    assert config["scope"]["backend_outcomes_authorized"] is False
    assert config["scope"]["artifact_compilation_authorized"] is False


def test_e23_lock_rejects_seed_extension() -> None:
    config = copy.deepcopy(_config())
    config["training"]["policy_seeds"].append(9518)
    with pytest.raises(ValueError, match="fixed_policy_seed_family"):
        validate_pretraining_lock(config)


def test_e23_capability_includes_all_passes_without_ranking() -> None:
    rows = [
        {"policy_seed": seed, "capability_pass": seed not in {9511, 9516}}
        for seed in POLICY_SEEDS
    ]
    decision = capability_family_decision(rows, minimum_qualified=6)

    assert decision["pass"] is True
    assert decision["qualified_policy_seeds"] == [9510, 9512, 9513, 9514, 9515, 9517]
    assert decision["selection_rule"].startswith("include_all")


def test_e23_capability_stops_below_six_without_replacement() -> None:
    rows = [
        {"policy_seed": seed, "capability_pass": index < 5}
        for index, seed in enumerate(POLICY_SEEDS)
    ]
    decision = capability_family_decision(rows, minimum_qualified=6)
    assert decision["pass"] is False
    assert decision["qualified_policy_count"] == 5


def test_e23_panel_design_uses_disjoint_fixed_seed_blocks() -> None:
    checks = validate_panel_design(_config())
    assert checks
    assert all(check["pass"] for check in checks)


def test_e23_panel_design_rejects_outcome_seed_overlap() -> None:
    config = copy.deepcopy(_config())
    config["prospective_outcome_design"]["seed_start"] = config[
        "panel_design_after_capability"
    ]["measurement_panel_seed_start"]
    with pytest.raises(ValueError, match="disjoint_seed_blocks"):
        validate_panel_design(config)


def test_e23_panel_prep_accepts_only_locked_capability_passes(tmp_path: Path) -> None:
    manifest = tmp_path / "capability.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("policy_seed", "capability_pass", "policy_path", "policy_sha256"),
        )
        writer.writeheader()
        for index, seed in enumerate(POLICY_SEEDS):
            writer.writerow(
                {
                    "policy_seed": seed,
                    "capability_pass": index < 6,
                    "policy_path": f"policy-{seed}.zip",
                    "policy_sha256": f"hash-{seed}",
                }
            )
    summary = {
        "status": "capability_pass",
        "backend_artifacts_created": False,
        "backend_outcomes_accessed": False,
        "policy_manifest_path": str(manifest),
        "policy_manifest_sha256": sha256_file(manifest),
        "family_decision": {
            "qualified_policy_seeds": list(POLICY_SEEDS[:6]),
            "minimum_qualified_policies": 6,
        },
    }

    rows = qualified_rows(summary, minimum_qualified=6)
    assert [int(row["policy_seed"]) for row in rows] == list(POLICY_SEEDS[:6])

    summary["status"] = "capability_stop"
    with pytest.raises(RuntimeError, match="did not pass"):
        qualified_rows(summary, minimum_qualified=6)


def test_e23_panel_prep_rejects_lowered_summary_support(tmp_path: Path) -> None:
    manifest = tmp_path / "capability.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("policy_seed", "capability_pass", "policy_path", "policy_sha256"),
        )
        writer.writeheader()
        for seed in POLICY_SEEDS:
            writer.writerow(
                {
                    "policy_seed": seed,
                    "capability_pass": True,
                    "policy_path": f"policy-{seed}.zip",
                    "policy_sha256": f"hash-{seed}",
                }
            )
    summary = {
        "status": "capability_pass",
        "backend_artifacts_created": False,
        "backend_outcomes_accessed": False,
        "policy_manifest_path": str(manifest),
        "policy_manifest_sha256": sha256_file(manifest),
        "family_decision": {
            "qualified_policy_seeds": list(POLICY_SEEDS),
            "minimum_qualified_policies": 1,
        },
    }
    with pytest.raises(RuntimeError, match="threshold differs"):
        qualified_rows(summary, minimum_qualified=6)


def test_e23_measurement_diagnostic_cannot_gate_outcomes() -> None:
    config = json.loads(MEASUREMENT_CONFIG_PATH.read_text())
    assert config["effective_error"]["tail_threshold_l2"] == 0.5
    assert config["effective_error"]["early_state_definition"] == "t_le_3"
    assert config["support"]["policies"].startswith("all capability-qualified")
    assert any("does not gate" in value for value in config["guardrails"])
