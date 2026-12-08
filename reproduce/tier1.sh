#!/usr/bin/env bash
# Tier 1: recompute the ODI paper, poster and project-page numbers from the committed
# episode tables, result summaries and action dumps. CPU only; no accelerator, no
# toolchain licence. Run from a clean checkout; it regenerates three outputs in place
# and fails if any byte differs from the committed copy.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
export PYTHONPATH="$PWD/src"

if [ -n "$(git status --porcelain)" ]; then
  echo "tier1: start from a clean checkout (git status is not empty)" >&2
  exit 1
fi

echo "== 1/4 provenance"
"$PY" tools/verify_provenance.py

echo "== 2/4 guards"
# The two deselected tests replay a recorded run under the original interpreter build and
# compare its full package list; they can only pass in the source environment.
"$PY" -m pytest -q -p no:cacheprovider \
  --deselect tests/test_action_timing_intervention.py::test_live_smoke_reproduces_and_only_covers_disposable_cells \
  --deselect tests/test_action_timing_intervention.py::test_readiness_report_numbers_reproduce \
  tests/test_iclr27_e14_result_artifact.py tests/test_iclr27_e14_unforced_return.py \
  tests/test_iclr27_e17_fetchpush.py tests/test_iclr27_e18_fetchreach.py \
  tests/test_iclr27_e21_artifact_family.py tests/test_iclr27_e23_*.py \
  tests/test_mlforsystems_m10_calibration_budget.py tests/test_mlforsystems_m8_dfc_level1.py \
  tests/test_m8_public_bundle.py tests/test_action_timing_intervention.py tests/test_odi_*.py

echo "== 3/4 builder checks"
"$PY" scripts/build_odi_headline_provenance.py --check
"$PY" scripts/report_odi_range_coverage.py --check
"$PY" scripts/build_odi_poster.py --check
"$PY" scripts/build_odi_project_page.py --check

echo "== 4/4 regenerate and compare"
regenerated=(docs/odi2026/range_coverage_v1 paper/odi2026/figures)
restore() { git checkout -q -- "${regenerated[@]}"; }
trap restore EXIT
rm docs/odi2026/range_coverage_v1/result.json
"$PY" scripts/describe_odi_hailo_range_coverage.py
"$PY" scripts/build_odi_figures.py
"$PY" scripts/build_odi_qualification_contract_figure.py
git diff --exit-code --stat -- "${regenerated[@]}"
echo "tier1: all outputs reproduced byte for byte"
