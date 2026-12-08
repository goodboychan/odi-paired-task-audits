"""The ODI range diagnostic must follow its post-outcome record and refuse wording the record does not show."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import report_odi_range_coverage as report  # noqa: E402

RECORD = json.loads((ROOT / 'docs/odi2026/range_coverage_v1/result.json').read_text())
# The earliest calibration timestep per rule, as the selection records give it.
STEPS = {rule: 0 for rule in report.LABELS}
STEPS.update(phase_middle=16, phase_late=34, phase_early=0)
LEVELS = {rule: True for rule in report.LABELS}


def test_fragments_match_the_committed_record():
    if not report.SELECTIONS.exists():
        pytest.skip('retained calibration selections are not present')
    steps = report.first_steps()
    levels = {rule: report.level_zero(rule) for rule in report.LABELS}
    assert all(levels.values())
    assert (ROOT / 'paper/odi2026/generated/range_coverage.tex').read_text() == report.render(RECORD, steps, levels)
    assert (ROOT / 'paper/odi2026/generated/range_coverage_layers.tex').read_text() == report.render_layers(RECORD, steps)


def test_table_rows_recompute_from_the_record():
    text = report.render(RECORD, STEPS, LEVELS)
    for rule, label in report.LABELS.items():
        e = RECORD['rules'][rule]
        lo, hi = e['layers']['conv3']['range']
        row = '%s & $[%.2f, %.2f]$ & %.1f & %.1f & %.1f & %.1f \\\\' % (
            label, lo, hi, 100 * e['layers']['conv3']['state_fraction_any_outside']['early'],
            100 * e['device']['state_fraction_any_at_bound']['early'], 100 * e['outcome']['terminal_success'],
            100 * e['edgetpu']['outcome']['terminal_success'])
        assert row in text


def test_wording_refused_when_the_record_does_not_show_it():
    broken = copy.deepcopy(RECORD)
    broken['rules']['fixed_random']['layers']['conv3']['range'][1] = 0.2
    with pytest.raises(ValueError, match='exactly the middle and late'):
        report.render(broken, STEPS, LEVELS)
    broken = copy.deepcopy(RECORD)
    broken['rules']['phase_middle']['edgetpu']['outcome']['terminal_success'] = 0.1
    with pytest.raises(ValueError, match='higher success'):
        report.render(broken, STEPS, LEVELS)
    broken = copy.deepcopy(RECORD)
    broken['rules']['episode_head']['layers']['conv2']['state_fraction_any_outside']['early'] = 0.5
    with pytest.raises(ValueError, match='hidden layers'):
        report.render_layers(broken, STEPS)
    with pytest.raises(ValueError, match='original level-0'):
        report.render(RECORD, STEPS, dict(LEVELS, phase_middle=False))
    with pytest.raises(ValueError, match='without early-phase rows'):
        report.render(RECORD, dict(STEPS, episode_tail=16), LEVELS)


def test_fragments_are_in_the_paper():
    draft = (ROOT / 'paper/odi2026/odi2026_draft.tex').read_text()
    appendix = (ROOT / 'paper/odi2026/odi2026_appendix.tex').read_text()
    assert r'\input{generated/range_coverage}' in draft
    assert r'\input{generated/range_coverage_layers}' in appendix
    assert r'\label{app:range-coverage}' in appendix


def test_range_wording_stays_non_causal_and_names_what_was_measured():
    paragraph = ' '.join(report.render(RECORD, STEPS, LEVELS).split())
    layers = ' '.join(report.render_layers(RECORD, STEPS).split())
    appendix = (ROOT / 'paper/odi2026/odi2026_appendix.tex').read_text()
    draft = (ROOT / 'paper/odi2026/odi2026_draft.tex').read_text()
    for text in (paragraph, layers, appendix, draft):
        flat = ' '.join(text.split())
        for phrase in ('accounts for the return', 'explains the lost return', 'under the same truncation',
                       'explains their lost return'):
            assert phrase not in flat, phrase
    assert 'possible contributor, not an isolated cause' in paragraph
    assert 'internal ranges were not read' in paragraph
    assert 'The table does not explain the cross-path gap' in paragraph
    # Fixed-panel FP32 activations against calibrated ranges are not accelerator clipping during rollouts.
    for text in (paragraph, layers):
        assert 'not observations of clipping inside the accelerator' in text
        assert 'clipped' not in text and 'clipping occurs' not in text
    assert 'during the failing rollouts' in paragraph
    # Rounded bounds such as 1.00 must not look inconsistent with a non-zero outside fraction.
    assert 'outside-range fractions use the unrounded bounds' in paragraph
    assert 'original level-0 Hailo family' in paragraph
    assert 'approximately 97.9' in paragraph and 'at least 97.9' not in paragraph
    # The state-level event definitions match the describe script's implementation.
    assert 'any component of that layer\'s FP32 activation lies strictly below or above' in layers
    assert 'within $10^{-6}$ of a calibrated output bound' in layers
    assert report.describe.BOUND_TOLERANCE == 1e-6
    assert 'Out-of-range activations are most frequent at the output layer' in layers
    # The summary precedes the table so the appendix does not end on a stranded paragraph.
    assert layers.rstrip().endswith('\\end{table}')
    assert 'concentrated in the output layer' not in layers
