"""Fail-closed contracts for E23 backend artifact compilation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aep.iclr27.e23 import CALIBRATION_VARIANTS


def validate_compile_authorization(
    authorization: Mapping[str, Any],
    panel_manifest: Mapping[str, Any],
    *,
    observed_panel_manifest_sha256: str,
) -> list[dict[str, Any]]:
    """Validate a post-panel E23 compile authorization without reading outcomes."""

    panel_seeds = tuple(int(value) for value in panel_manifest["qualified_policy_seeds"])
    panel_record_seeds = tuple(
        int(policy["policy_seed"]) for policy in panel_manifest["policies"]
    )
    authorized_seeds = tuple(int(value) for value in authorization["qualified_policy_seeds"])
    variants = tuple(str(value) for value in authorization["calibration_variants"])
    checks = [
        {
            "name": "same_experiment",
            "pass": authorization["experiment_id"] == panel_manifest["experiment_id"],
        },
        {
            "name": "panel_preparation_complete",
            "pass": panel_manifest["status"]
            == "prepared_pending_commit_and_artifact_lock",
        },
        {
            "name": "panel_manifest_hash",
            "pass": authorization["panel_manifest_sha256"]
            == observed_panel_manifest_sha256,
        },
        {
            "name": "fixed_policy_family",
            "pass": authorized_seeds == panel_seeds == panel_record_seeds
            and len(panel_seeds) >= 6,
        },
        {
            "name": "fixed_calibration_variants",
            "pass": variants == CALIBRATION_VARIANTS,
        },
        {
            "name": "compilation_authorized",
            "pass": authorization["artifact_compilation_authorized"] is True,
        },
        {
            "name": "backend_outcomes_prohibited",
            "pass": authorization["backend_outcomes_authorized"] is False,
        },
        {
            "name": "fixed_compilers",
            "pass": authorization["toolchain"]["edgetpu_compiler_version"]
            == "16.0.384591198"
            and authorization["toolchain"]["hailo_dfc_version"] == "3.33.1",
        },
    ]
    failed = [check["name"] for check in checks if not check["pass"]]
    if failed:
        raise ValueError(f"E23 compile authorization differs: {failed}")
    return checks
