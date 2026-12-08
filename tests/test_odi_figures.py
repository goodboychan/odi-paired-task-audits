from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts import build_odi_figures, build_odi_qualification_contract_figure


def test_odi_figure_leads_with_controlled_family_and_core_extensions(
    tmp_path: Path,
) -> None:
    manifest = build_odi_figures.build(output_dir=tmp_path)

    ant = manifest["key_results"]["artifact_task_outcomes"]["ant_return_loss"]
    assert ant["edgetpu_int8"]["return_loss"] == pytest.approx(667.212739)
    assert ant["hailo_int8"]["return_loss"] == pytest.approx(630.744914)

    svg = (tmp_path / "figure_odi_artifact_task_outcomes.svg").read_text(
        encoding="utf-8"
    )
    assert "Calibration-family spread" in svg
    assert "Level-0 cross-policy replication" in svg
    assert "Hailo L0" in svg
    assert "Hailo L1" in svg
    assert "Return loss (log scale)" in svg
    assert '>0.5</text>' in svg
    assert "Return gap (early − middle)" in svg
    assert "Policy index" in svg
    assert "Policy seed" not in svg
    assert "7/8 early" in svg
    assert "7/8 favor early" not in svg
    artifact_marker_y = [
        float(value)
        for value in re.findall(r'<circle cx="[^"]+" cy="([^"]+)"', svg)[:8]
    ]
    assert len(artifact_marker_y) == 8
    assert len(set(artifact_marker_y)) == 4
    assert "Count alone is insufficient" not in svg
    assert "one policy, path, and task" not in svg
    assert "0.5 return ≈ 1 cm mean goal distance; 15 ≈ 30 cm" not in svg
    assert "median" not in svg.lower()
    assert "exchangeability sign-flip p=.0156; sign-only p=.0703" not in svg
    assert "64 head" not in svg
    assert "64 stride-4" not in svg
    assert "256 full" not in svg
    assert "Ant task-loss breadth" not in svg
    assert "Robot-arm task-loss breadth" not in svg
    assert svg.index("Calibration-family spread") < svg.index(
        "Level-0 cross-policy replication"
    )
    assert "0.5 materiality reference" not in svg
    assert "Ant return retained" not in svg
    assert ">20</text>" in svg
    assert "range 0.4892" not in svg
    assert "Hailo, forced level 1" not in svg
    assert "range 14.5666" not in svg

    level1 = manifest["key_results"]["artifact_task_outcomes"][
        "fetchreach_artifact_family"
    ]["backends"]["hailo"]["level1_robustness"]
    assert level1["return_range"] == pytest.approx(14.5666084468)
    assert level1["return_range_ci_low"] == pytest.approx(13.9194131165)
    assert level1["return_range_ci_high"] == pytest.approx(15.2111459125)
    assert "m8_level1_robustness" in manifest["sources"]
    assert "m10_calibration_budget" in manifest["sources"]

    row_identity = manifest["key_results"]["row_identity"]["rows"]
    assert [row["label"] for row in row_identity] == [
        "64 head",
        "64 stride-4",
        "256 full",
    ]
    assert [row["range"] for row in row_identity] == pytest.approx(
        [6.7316601263, 14.9261970311, 14.9691046798]
    )


def test_odi_replication_figure_frames_middle_episode_as_the_bottleneck(
    tmp_path: Path,
) -> None:
    build_odi_figures.build(output_dir=tmp_path)

    svg = (tmp_path / "figure_odi_cross_policy_replication.svg").read_text(
        encoding="utf-8"
    )
    assert "Hailo: repeated middle-episode bottleneck" in svg
    assert "Hailo confirmatory: early minus middle" not in svg


def test_odi_contract_figure_identifies_examples_and_off_scale_failure(
    tmp_path: Path,
) -> None:
    output = tmp_path / "qualification.svg"
    build_odi_qualification_contract_figure.build(
        build_odi_qualification_contract_figure.DEFAULT_SOURCE,
        output,
    )

    svg = output.read_text(encoding="utf-8")
    for label in ("even", "odd", "fixed-random"):
        assert f">{label}</text>" in svg
    for decision in ("PASS", "INDETERMINATE", "FAIL"):
        assert f">{decision}</text>" in svg
    assert "phase-middle: ΔR ≈ 15.1, success 21.4% — off scale" in svg
