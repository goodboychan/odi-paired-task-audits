#!/usr/bin/env python3
"""Build the ODI headline provenance record from tracked M10 outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_A_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_a_v1.json"
STAGE_A_MANIFEST = (
    REPO_ROOT / "data/mlforsystems2026/m10_calibration_budget/stage_a_public_manifest.json"
)
STAGE_A_COMPILE_MANIFEST = (
    REPO_ROOT
    / "data/mlforsystems2026/m10_calibration_budget/provenance"
    / "m10_stage_a_compile_manifest.json"
)
STAGE_B_CONFIG = REPO_ROOT / "configs/mlforsystems2026_m10_calibration_budget_stage_b_v1.json"
STAGE_B_SUMMARY = (
    REPO_ROOT
    / "data/mlforsystems2026/m10_calibration_budget/stage_b/m10_task_outcome_summary.json"
)
FIXED_STATE_SUMMARY = (
    REPO_ROOT
    / "data/mlforsystems2026/m10_calibration_budget/fixed_state_gate"
    / "m10_fixed_state_artifact_summary.csv"
)
RESULT_SUMMARY = (
    REPO_ROOT / "docs/mlforsystems2026/M10/2026-08-24_results/m10_result_summary.json"
)
OUTPUT_JSON = REPO_ROOT / "data/odi2026/headline_provenance_manifest.json"
OUTPUT_TEX = REPO_ROOT / "paper/odi2026/generated/headline_provenance_rows.tex"
RELEASE_INPUT_ROOT = (
    REPO_ROOT / "data/mlforsystems2026/m4_tensorrt_qdq_family/source_inputs"
)

SPEC = "level3_calibset256"
VARIANTS = ("even_episodes", "phase_middle")

# These hashes identify files at the locked Stage-A/Stage-B commits. They remain
# historical provenance even if the working-tree copies later change.
CONVERSION_DRIVER_SHA256 = "595df5dc3c37ad313222504ba7f2a6df1f33ee8b0f5f9ef04132e25bf630368a"
ROBOTICS_WRAPPER_SHA256 = "4ffa92f50f81c26f8942b4c397a616e1848d0e9eb2d9a904cd6768caa87e6a29"
STAGE_B_UV_LOCK_SHA256 = "bcb6b1825adae6efa0a334872e7070552251f4bb5064e1202115b0d139d10c62"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _single(rows: list[dict[str, Any]], **match: object) -> dict[str, Any]:
    selected = [row for row in rows if all(row.get(key) == value for key, value in match.items())]
    if len(selected) != 1:
        raise ValueError(f"expected one row for {match}, found {len(selected)}")
    return selected[0]


def build_manifest() -> dict[str, Any]:
    stage_a_config = _read_json(STAGE_A_CONFIG)
    stage_a = _read_json(STAGE_A_MANIFEST)
    stage_a_compile = _read_json(STAGE_A_COMPILE_MANIFEST)
    stage_b = _read_json(STAGE_B_CONFIG)
    stage_b_summary = _read_json(STAGE_B_SUMMARY)
    results = _read_json(RESULT_SUMMARY)
    fixed_rows = _read_csv(FIXED_STATE_SUMMARY)

    primary = results["primary"]["results"][SPEC]
    if primary["best_variant"] != VARIANTS[0] or primary["worst_variant"] != VARIANTS[1]:
        raise ValueError("M10 full-budget level-3 extrema changed")

    policy = stage_b["policies"]
    if len(policy) != 1:
        raise ValueError("expected one M10 source policy")
    policy = policy[0]
    build_contract = stage_a_config["compile_contract"]["build_specs"][SPEC]
    runtime_files = {row["path"]: row["sha256"] for row in stage_b["locked_runtime_files"]}
    environment = stage_b["environment"]
    evaluation = stage_b["evaluation"]["single_policy_family"]

    artifact_rows = []
    for row in stage_a["artifacts"]:
        if row["build_spec"] == SPEC and row["variant_id"] in VARIANTS:
            artifact_rows.append(row)
    runtime_rows = []
    for row in stage_b["artifacts"]:
        if row["build_spec"] == SPEC and row["variant_id"] in VARIANTS:
            runtime_rows.append(row)

    artifacts: dict[str, Any] = {}
    for variant in VARIANTS:
        built = _single(artifact_rows, variant_id=variant, build_spec=SPEC)
        runtime = _single(runtime_rows, variant_id=variant, build_spec=SPEC)
        fixed = _single(
            fixed_rows,
            variant_id=variant,
            build_spec=SPEC,
        )
        if built["public_hef_sha256"] != runtime["model_sha256"]:
            raise ValueError(f"runtime HEF hash differs for {variant}")
        if built["public_hef_sha256"] != fixed["hef_sha256"]:
            raise ValueError(f"fixed-state HEF hash differs for {variant}")
        release_calibration = (
            RELEASE_INPUT_ROOT / "variants" / variant / "reference_inputs.npz"
        )
        if _sha256(release_calibration) != built["calibration_archive_sha256"]:
            raise ValueError(f"release calibration hash differs for {variant}")
        gate = built["optimization_log_gate"]
        if (
            built["supplied_rows"] != 256
            or gate["reported_calibration_entries"] != 256
            or gate["reported_adaround_entries"] != 256
            or gate["learned_stage"] != "adaround_train_all"
        ):
            raise ValueError(f"unexpected level-3 full-budget gate for {variant}")
        repeatability_key = f"seed9500_{variant}_{SPEC}"
        repeatability = stage_b_summary["repeatability"][repeatability_key]
        if not repeatability["pass"] or repeatability["maximum_absolute_action_difference"] != 0:
            raise ValueError(f"hardware repeatability failed for {variant}")

        artifacts[variant] = {
            "selection_role": "family best" if variant == VARIANTS[0] else "family worst",
            "calibration_rule": variant,
            "calibration_archive_path": str(release_calibration.relative_to(REPO_ROOT)),
            "calibration_archive_sha256": built["calibration_archive_sha256"],
            "ordered_calibration_array_sha256": built["derived_calibration_sha256"],
            "sampling_seed": "not applicable; this rule is deterministic",
            "model_script_sha256": built["model_script_sha256"],
            "optimized_har_sha256": built["optimized_har_sha256"],
            "executable_path": built["public_hef_path"],
            "executable_sha256": built["public_hef_sha256"],
            "canonical_hardware_action_dump_sha256": fixed["action_sha256"],
            "fixed_state_panel_size": 800,
            "fixed_state_repeat_exact": fixed["repeat_exact"] == "True",
            "task_repeatability_probe_count": repeatability["probe_count"],
            "task_repeatability_max_abs_action_difference": repeatability[
                "maximum_absolute_action_difference"
            ],
            "mean_return": primary["artifact_mean_returns"][variant],
            "terminal_success_rate": primary["terminal_success_by_variant"][variant],
        }

    if artifacts[VARIANTS[0]]["mean_return"] - artifacts[VARIANTS[1]]["mean_return"] != primary[
        "best_minus_worst_mean_return_range"
    ]:
        raise ValueError("M10 level-3 means do not reproduce the reported range")

    stage_a_environment = stage_a_compile["environment"]
    model_script = stage_a_environment["model_scripts"][SPEC]
    release_onnx = RELEASE_INPUT_ROOT / "source/sac_actor_tanh.onnx"
    if _sha256(release_onnx) != artifact_rows[0]["onnx_sha256"]:
        raise ValueError("release ONNX hash differs from the M10 source")

    return {
        "schema_version": 2,
        "record_role": (
            "ODI 2026 populated provenance example for the M10 full-budget "
            "level-3 FetchReach robustness pair"
        ),
        "evidence_status": (
            "outcome-informed family robustness audit; family extrema were selected after "
            "inspection and are not prospective per-artifact shipping decisions"
        ),
        "source": {
            "policy_seed": policy["policy_seed"],
            "policy_path": policy["model_path"],
            "policy_sha256": policy["model_sha256"],
            "onnx_path": str(release_onnx.relative_to(REPO_ROOT)),
            "onnx_sha256": artifact_rows[0]["onnx_sha256"],
            "conversion_driver": {
                "path": "scripts/compile_mlforsystems_m10_calibration_budget.py",
                "sha256_at_stage_a_lock": CONVERSION_DRIVER_SHA256,
            },
            "model_script": model_script,
            "stage_a_lock_commit": stage_b["stage_a_lock_commit"],
        },
        "calibration": {
            "family_contract_path": stage_a_config["source_manifests"][
                "single_policy_family"
            ]["path"],
            "family_contract_sha256": stage_a_config["source_manifests"][
                "single_policy_family"
            ]["sha256"],
            "release_input_manifest_path": "data/iclr27/e22/e22_minimal_inputs_manifest.json",
            "release_input_manifest_sha256": _sha256(
                REPO_ROOT / "data/iclr27/e22/e22_minimal_inputs_manifest.json"
            ),
            "supplied_count": 256,
            "toolchain_reported_statistics_count": 256,
            "toolchain_reported_adaround_count": 256,
            "behaviorally_inferred_effective_subset": (
                "not isolated row by row; the matched 64-versus-256 audit shows that rows "
                "beyond the first 64 have an aggregate observed effect in every family rule"
            ),
            "per_artifact_rule_and_order_hashes": "see artifacts",
        },
        "build": {
            "compiler": "Hailo Dataflow Compiler 3.33.1",
            "compiler_flags": {
                "parser": [
                    "--hw-arch",
                    "hailo8",
                    "--tensor-shapes",
                    "observation=[1,13]",
                ],
                "optimization_level": 3,
                "compression_level": 0,
                "calibset_size": 256,
                "model_script_sha256": build_contract["sha256"],
            },
            "requested_optimization_level": 3,
            "effective_optimization_level": 3,
            "learned_stage": "AdaRound",
            "build_host_accelerator": "none detected; DFC used the CPU path",
            "input_layout": {
                "onnx_actor": "observation float32 [1,13]",
                "dfc_calibration": "float32 [256,1,1,13]",
                "action": "float32 [1,4]",
            },
            "artifact_specific_executable_hashes": "see artifacts",
        },
        "execution": {
            "runtime": "HailoRT 4.20.0",
            "device": "Hailo-8 over PCIe",
            "runner_path": "scripts/run_hailo_backend_action_dump.py",
            "runner_sha256": runtime_rows[0]["remote_runner_sha256"],
            "observation_preprocessing": (
                "concatenate Gymnasium observation and desired_goal as float32 [13]"
            ),
            "action_postprocessing": "componentwise clip to the environment [-1,1] bounds",
            "deterministic_mode": True,
            "canonical_action_dump_hashes": "see artifacts",
        },
        "audit": {
            "task": environment["id"],
            "environment_versions": {
                "gymnasium": "1.2.3",
                "gymnasium_robotics": "1.4.2",
                "mujoco": "3.11.0",
                "uv_lock_sha256_at_stage_b_commit": STAGE_B_UV_LOCK_SHA256,
            },
            "wrapper": {
                "path": "src/aep/robotics/fetchpush.py",
                "sha256_at_stage_b_commit": ROBOTICS_WRAPPER_SHA256,
                "configuration": "FetchGoalFlattenObservation with default environment kwargs",
            },
            "evaluation_script": {
                "path": "scripts/run_mlforsystems_m10_task_outcomes.py",
                "sha256": runtime_files["scripts/run_mlforsystems_m10_task_outcomes.py"],
            },
            "stage_b_git_commit": stage_b_summary["git_commit"],
            "paired_reset_seeds": {
                "start": evaluation["seed_start"],
                "count": evaluation["seed_count"],
                "replacement": False,
            },
            "episode_horizon": environment["episode_cap"],
            "primary_endpoint": stage_b["primary_inference"]["endpoint"],
            "supporting_endpoint": "terminal goal success at 5 cm",
            "outcome_table_sha256": stage_b_summary["episode_table_sha256"],
        },
        "decision": {
            "family_rule": stage_b["primary_inference"]["success_rule"],
            "multiplicity": stage_b["primary_inference"]["multiplicity"],
            "pre_specified_materiality_reference_return": stage_b["primary_inference"][
                "practical_threshold_return"
            ],
            "application_tolerance": (
                "not prospectively specified for this outcome-informed robustness family"
            ),
            "application_success_floor": (
                "not prospectively specified for this outcome-informed robustness family"
            ),
            "per_artifact_shipping_status": (
                "not assigned; a family-selected artifact requires a disjoint paired block "
                "or simultaneous one-sided bounds"
            ),
            "family_evidence_status": "material heterogeneity retained at full-budget level 3",
        },
        "artifacts": artifacts,
        "family_result": {
            "best_variant": primary["best_variant"],
            "worst_variant": primary["worst_variant"],
            "best_minus_worst_mean_return_range": primary[
                "best_minus_worst_mean_return_range"
            ],
            "selection_aware_range_bootstrap_95_ci": primary[
                "selection_aware_range_bootstrap_95_ci"
            ],
            "terminal_success_best": primary["terminal_success_by_variant"][
                primary["best_variant"]
            ],
            "terminal_success_worst": primary["terminal_success_by_variant"][
                primary["worst_variant"]
            ],
        },
        "source_records": {
            "stage_a_config": {
                "path": str(STAGE_A_CONFIG.relative_to(REPO_ROOT)),
                "sha256": _sha256(STAGE_A_CONFIG),
            },
            "build_manifest": {
                "path": str(STAGE_A_MANIFEST.relative_to(REPO_ROOT)),
                "sha256": _sha256(STAGE_A_MANIFEST),
            },
            "fixed_state_summary": {
                "path": str(FIXED_STATE_SUMMARY.relative_to(REPO_ROOT)),
                "sha256": _sha256(FIXED_STATE_SUMMARY),
            },
            "task_contract": {
                "path": str(STAGE_B_CONFIG.relative_to(REPO_ROOT)),
                "sha256": _sha256(STAGE_B_CONFIG),
            },
            "task_outcome_summary": {
                "path": str(STAGE_B_SUMMARY.relative_to(REPO_ROOT)),
                "sha256": _sha256(STAGE_B_SUMMARY),
            },
            "analysis_summary": {
                "path": str(RESULT_SUMMARY.relative_to(REPO_ROOT)),
                "sha256": _sha256(RESULT_SUMMARY),
            },
        },
    }


def build_tex(manifest: dict[str, Any]) -> str:
    """Render reader-facing fields; preserve full identifiers only in the source record."""
    execution = manifest["execution"]
    audit = manifest["audit"]
    artifacts = manifest["artifacts"]
    best = artifacts[VARIANTS[0]]
    worst = artifacts[VARIANTS[1]]
    rows = [
        (
            "Source",
            "Shared SAC policy and ONNX export",
            "Same",
        ),
        (
            "Calibration",
            "Even episodes",
            "Phase middle",
        ),
        (
            "Counts",
            "256 supplied/reported for statistics and AdaRound; effective count unknown",
            "Same",
        ),
        (
            "Build",
            "DFC 3.33.1; CPU host; requested/effective level 3",
            "Same",
        ),
        (
            "Execution",
            f"{execution['runtime']}, {execution['device']}",
            "Same",
        ),
        (
            "Audit",
            f"{audit['task']}; {audit['paired_reset_seeds']['count']:,} shared starts; "
            f"{audit['episode_horizon']} steps",
            "Same environment, wrapper, and starts",
        ),
        (
            "Evidence",
            f"Best mean deployment return ${best['mean_return']:.3f}$; success "
            f"{100 * best['terminal_success_rate']:.1f}\\%",
            f"Worst mean deployment return ${worst['mean_return']:.3f}$; success "
            f"{100 * worst['terminal_success_rate']:.1f}\\%",
        ),
        (
            "Decision",
            "Outcome-informed; no prospective shipping decision",
            "Same",
        ),
    ]
    return "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n\\bottomrule\n"


def _render_json(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed JSON or TeX rows differ from the tracked M10 sources",
    )
    args = parser.parse_args()

    manifest = build_manifest()
    rendered = {
        OUTPUT_JSON: _render_json(manifest),
        OUTPUT_TEX: build_tex(manifest),
    }
    if args.check:
        stale = [
            path
            for path, expected in rendered.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != expected
        ]
        if stale:
            for path in stale:
                print(f"stale ODI provenance output: {path.relative_to(REPO_ROOT)}")
            return 1
        return 0

    for path, content in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
