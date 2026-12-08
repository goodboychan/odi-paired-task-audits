from __future__ import annotations

import copy

import pytest

from aep.iclr27.e23_compile import validate_compile_authorization


def _panel_manifest() -> dict:
    seeds = [9510, 9511, 9512, 9513, 9514, 9515]
    return {
        "experiment_id": "iclr27_e23_fetchreach_cross_policy_v1",
        "status": "prepared_pending_commit_and_artifact_lock",
        "qualified_policy_seeds": seeds,
        "policies": [{"policy_seed": seed} for seed in seeds],
    }


def _authorization() -> dict:
    return {
        "experiment_id": "iclr27_e23_fetchreach_cross_policy_v1",
        "panel_manifest_sha256": "panel-hash",
        "qualified_policy_seeds": [9510, 9511, 9512, 9513, 9514, 9515],
        "calibration_variants": ["phase_early", "phase_middle", "fixed_random"],
        "artifact_compilation_authorized": True,
        "backend_outcomes_authorized": False,
        "toolchain": {
            "edgetpu_compiler_version": "16.0.384591198",
            "hailo_dfc_version": "3.33.1",
        },
    }


def test_e23_compile_authorization_accepts_exact_panel_lock() -> None:
    checks = validate_compile_authorization(
        _authorization(),
        _panel_manifest(),
        observed_panel_manifest_sha256="panel-hash",
    )
    assert checks
    assert all(check["pass"] for check in checks)


@pytest.mark.parametrize(
    ("field", "value", "failure"),
    [
        ("artifact_compilation_authorized", False, "compilation_authorized"),
        ("backend_outcomes_authorized", True, "backend_outcomes_prohibited"),
        ("qualified_policy_seeds", [9510, 9511, 9512, 9513, 9514], "fixed_policy_family"),
    ],
)
def test_e23_compile_authorization_rejects_scope_changes(
    field: str, value: object, failure: str
) -> None:
    authorization = copy.deepcopy(_authorization())
    authorization[field] = value
    with pytest.raises(ValueError, match=failure):
        validate_compile_authorization(
            authorization,
            _panel_manifest(),
            observed_panel_manifest_sha256="panel-hash",
        )


def test_e23_compile_authorization_rejects_panel_hash_change() -> None:
    with pytest.raises(ValueError, match="panel_manifest_hash"):
        validate_compile_authorization(
            _authorization(),
            _panel_manifest(),
            observed_panel_manifest_sha256="different",
        )
