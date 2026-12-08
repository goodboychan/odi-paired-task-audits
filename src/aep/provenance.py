"""Read a quantity from the artifact that recorded it, instead of restating it.

Five defects in this repository's history share one shape: a harness restated a
value that a committed artifact already held, and the restatement was wrong.

  the actor's action bounds        action_scale.json declares them
  an axis's held-fixed parameters  the transfer manifest records the filters
  the optimizer's completion marks the M9 gate has the exact strings
  which host compiled a family     the compile manifest records the hostname
  a number quoted into prose       the audit computed it

Every one was one grep away. This module is that grep, written once, so that a
new harness reads rather than restates. Each accessor names the artifact it
reads and fails loudly when the artifact does not say what was expected, because
a registry that guesses is the same defect with more indirection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


class ProvenanceError(LookupError):
    """The artifact does not record the quantity that was asked for."""


def _load(path: Path) -> Any:
    if not path.exists():
        raise ProvenanceError(f"no such artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def committed_value(relative_path: str, *keys: str) -> Any:
    """Follow a key path into a committed JSON artifact, or fail by name.

    `committed_value("data/x/manifest.json", "metrics", "filters")` reads what
    the artifact says. It never falls back to a default, because a default is
    how a restatement gets in.
    """
    payload = _load(REPO_ROOT / relative_path)
    trail: list[str] = []
    for key in keys:
        trail.append(key)
        if not isinstance(payload, dict) or key not in payload:
            raise ProvenanceError(
                f"{relative_path} does not record {'/'.join(trail)}; "
                f"available at that level: {sorted(payload)[:12] if isinstance(payload, dict) else type(payload).__name__}"
            )
        payload = payload[key]
    return payload


# --- the Hailo optimizer log gate ------------------------------------------
#
# The compile driver for the prospective fingerprint stage tested for the bare
# word "adaround", which the line "Adaround skipped" satisfies, and every gate
# it recorded was wrong. The M9 ladder had the correct markers already.

DFC_MARKER_SOURCE = "scripts/compile_mlforsystems_m9_dfc_level_ladder.py"

DFC_STAGE_MARKERS = {
    "bias_correction_completed": "Model Optimization Algorithm Bias Correction is done",
    "finetune_completed": "Model Optimization Algorithm Quantization-Aware Fine-Tuning is done",
    "adaround_completed": "Model Optimization Algorithm Adaround is done",
}
DFC_LEVEL_REDUCED_MARKER = "Reducing optimization level"
DFC_CPU_FALLBACK_MARKER = "falling back to CPU"


def dfc_stage_markers() -> dict[str, str]:
    """The completion markers, checked against the implementation that validated
    them so this copy cannot drift away from the M-series gate."""
    source = (REPO_ROOT / DFC_MARKER_SOURCE).read_text(encoding="utf-8")
    missing = [name for name, marker in DFC_STAGE_MARKERS.items() if marker not in source]
    if missing:
        raise ProvenanceError(
            f"{DFC_MARKER_SOURCE} no longer contains the markers for {missing}; "
            "the registry and the validated gate have diverged"
        )
    return dict(DFC_STAGE_MARKERS)


def dfc_gate(log: str) -> dict[str, Any]:
    """Read one optimizer log the way the M-series gate reads it."""
    markers = dfc_stage_markers()
    gate = {name: marker in log for name, marker in markers.items()}
    gate["requested_level_reduced"] = DFC_LEVEL_REDUCED_MARKER in log
    gate["cpu_fallback"] = DFC_CPU_FALLBACK_MARKER in log
    gate["any_learned_stage_completed"] = any(gate[name] for name in markers)
    return gate


# --- which host built a family ---------------------------------------------

COMPILE_MANIFESTS = {
    "m8_dfc_level1_robustness": "data/mlforsystems2026/m8_dfc_level1_robustness/provenance/m8_stage_a_compile_manifest.json",
    "m9_dfc_level_ladder": "data/mlforsystems2026/m9_dfc_level_ladder/provenance/m9_stage_a_compile_manifest.json",
    "m10_calibration_budget": "data/mlforsystems2026/m10_calibration_budget/provenance/m10_stage_a_compile_manifest.json",
    "m11_coverage_ladder": "data/mlforsystems2026/m11_coverage_ladder/stage_a/provenance/m11_stage_a_compile_manifest.json",
    "m12_geometry_separation": "data/mlforsystems2026/m12_geometry_separation/stage_a/provenance/m12_stage_a_compile_manifest.json",
    "m13_ant_geometry": "data/mlforsystems2026/m13_ant_geometry/stage_a/provenance/m13_stage_a_compile_manifest.json",
}


def compile_host(experiment: str) -> str:
    """Which machine compiled a family, from that family's own manifest.

    This exists because the build host was asserted from memory as the GPU
    workstation, and every M-series manifest records udoo-bolt. The workstation
    appears in exactly one arm, venue_selection_gpu_dfc_path, whose purpose was
    to show the DFC used a GPU.
    """
    if experiment not in COMPILE_MANIFESTS:
        raise ProvenanceError(
            f"no compile manifest registered for {experiment!r}; known: {sorted(COMPILE_MANIFESTS)}"
        )
    return str(committed_value(COMPILE_MANIFESTS[experiment], "environment", "hostname"))
