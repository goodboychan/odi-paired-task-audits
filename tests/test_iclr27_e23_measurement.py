from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(
    str(REPO_ROOT / "scripts/analyze_iclr27_e23_measurement_diagnostic.py")
)
load_backend_dump = SCRIPT["load_backend_dump"]


def _write_dump():
    """Load the dump writer on demand.

    The measurement runner reaches Fetch environment construction at import
    time, so it needs the robotics extra; the loader tests above do not, and
    stay runnable in the CPU analysis environment CI installs.
    """

    pytest.importorskip("gymnasium", reason="requires the robotics extra")
    runner = runpy.run_path(
        str(REPO_ROOT / "scripts/run_iclr27_e23_measurement_dumps.py")
    )
    return runner["_write_dump"]


def test_e23_backend_dump_loader_restores_state_order(tmp_path: Path) -> None:
    path = tmp_path / "dump.jsonl"
    rows = [
        {"state_id": 11, "pi_backend": [0.2, 0.3], "valid": True},
        {"state_id": 10, "pi_backend": [0.0, 0.1], "valid": True},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    actions = load_backend_dump(path, np.asarray([10, 11]))
    np.testing.assert_allclose(actions, [[0.0, 0.1], [0.2, 0.3]])


def test_e23_backend_dump_loader_rejects_missing_state(tmp_path: Path) -> None:
    path = tmp_path / "dump.jsonl"
    path.write_text(json.dumps({"state_id": 10, "pi_backend": [0.0], "valid": True}) + "\n")
    with pytest.raises(RuntimeError, match="state support differs"):
        load_backend_dump(path, np.asarray([10, 11]))


def test_e23_measurement_dump_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "repeat0.jsonl"
    state_ids = np.asarray([10, 11], dtype=np.int64)
    actions = np.asarray([[0.1, 0.2, 0.3, 0.4], [-0.1, -0.2, -0.3, -0.4]])
    write_dump = _write_dump()
    write_dump(path, state_ids, actions)
    observed = load_backend_dump(path, state_ids)
    np.testing.assert_array_equal(observed, actions)
