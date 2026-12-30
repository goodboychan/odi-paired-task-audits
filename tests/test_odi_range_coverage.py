"""The range diagnostic in the paper rests on these properties of the committed record."""
import importlib.util
import json
from pathlib import Path

from aep.provenance import dfc_gate

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('describe_odi', ROOT / 'scripts/describe_odi_hailo_range_coverage.py')
describe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(describe)

RECORD = json.loads((ROOT / 'docs/odi2026/range_coverage_v1/result.json').read_text())
SELECTIONS = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/family/variants'
RULES = RECORD['rules']
TRUNCATED = ['phase_late', 'phase_middle']


def test_record_recomputes_from_the_retained_files():
    assert len(RULES) == 8
    assert describe.describe() == RECORD


def test_only_middle_and_late_truncate_the_output_range():
    assert sorted(r for r, e in RULES.items() if e['layers']['conv3']['range'][1] < 0.5) == TRUNCATED
    assert all(RULES[r]['edgetpu']['action_max'] < 0.5 for r in TRUNCATED)


def test_the_truncating_rules_are_those_without_early_phase_rows():
    first = {r: json.loads((SELECTIONS / r / 'selection.json').read_text())['t_min'] for r in RULES}
    assert sorted(r for r, t in first.items() if t > RECORD['phases']['early'][1]) == TRUNCATED


def test_edge_tpu_keeps_higher_success_under_the_truncated_rules():
    for rule in TRUNCATED:
        assert RULES[rule]['edgetpu']['outcome']['terminal_success'] > RULES[rule]['outcome']['terminal_success']


def test_hidden_layers_leave_their_ranges_less_often_than_the_truncated_output_layer():
    hidden = max(v for e in RULES.values() for layer in ('conv1', 'conv2')
                 for v in e['layers'][layer]['state_fraction_any_outside'].values())
    assert hidden < min(RULES[r]['layers']['conv3']['state_fraction_any_outside']['early'] for r in TRUNCATED)


def test_every_hailo_build_in_the_record_fell_back_to_level_zero():
    for rule in RULES:
        gate = dfc_gate((describe.COMPILED / rule / 'hailo' / 'optimize.stdout.log').read_text())
        assert gate['requested_level_reduced'] and not gate['any_learned_stage_completed'], rule
