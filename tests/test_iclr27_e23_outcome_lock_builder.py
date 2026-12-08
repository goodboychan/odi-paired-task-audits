from __future__ import annotations

import runpy
from pathlib import Path

from aep.iclr27.e23_execution import validate_outcome_lock


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER = runpy.run_path(str(REPO_ROOT / "scripts/build_iclr27_e23_outcome_lock.py"))


def test_e23_outcome_lock_builder_binds_complete_tracked_family() -> None:
    config = BUILDER["build_lock"]()
    checks = validate_outcome_lock(config)
    assert all(check["pass"] for check in checks)
    assert len(config["qualified_policy_seeds"]) == 8
    assert len(config["artifacts"]) == 48
    assert config["access_boundary"]["task_outcomes_accessed_before_this_lock"] is False
