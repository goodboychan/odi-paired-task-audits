from __future__ import annotations

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

# 54 test files import helpers as ``scripts.``.  There is no ``scripts``
# package marker and pytest prepends only ``tests/``, so those imports resolved
# solely because some earlier-collected file happened to insert the repository
# root first.  Any narrower selection then failed at collection.  Insert it
# once, here, so a file passes or fails on its own merits.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Modules under ``scripts/`` also import each other flatly (``import analyze_x``),
# so a file that reaches one of them resolved only when some earlier test had
# already inserted this directory.  Insert it here for the same reason.
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip only checks whose declared, gitignored experiment inputs are absent.

    The repository deliberately excludes most ``runs/`` trees.  Tests carrying
    ``requires_local_artifacts`` still run normally on an analysis workspace
    that has those inputs, while a clean clone reports an explicit skip instead
    of failing with an uninformative ``FileNotFoundError``.
    """

    for item in items:
        marker = item.get_closest_marker("requires_local_artifacts")
        if marker is None:
            continue
        required = [REPO_ROOT / str(path) for path in marker.args]
        missing = [
            path.relative_to(REPO_ROOT).as_posix()
            for path in required
            if not path.exists()
        ]
        if missing:
            item.add_marker(
                pytest.mark.skip(
                    reason="missing gitignored experiment input(s): " + ", ".join(missing)
                )
            )
