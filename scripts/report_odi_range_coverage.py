"""Generate the ODI camera-ready range diagnostic from the post-outcome description.

The description is recomputed from the retained HARs, panel and device dumps
and must equal its committed record. Two fragments are written: the main-text
paragraph with the output-layer table, and the appendix table of every layer.
The wording is refused unless the record shows what it states: exactly the
phase-middle and phase-late rules truncate the final layer in the Hailo files
and cap the Edge TPU's recorded actions; those are exactly the rules whose
calibration rows contain no early-phase state; under them the Edge TPU keeps
higher terminal success than Hailo-8; and no hidden layer leaves its range as
often as the truncated output layer does.

"Outside" counts FP32 activations recomputed on the fixed panel against the
calibrated range; "at bound" counts recorded Hailo-8 actions equal to a
calibrated bound. Neither observes clipping inside the accelerator or during
the failing rollouts, and the captions say so.
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from aep.provenance import dfc_gate  # noqa: E402
import describe_odi_hailo_range_coverage as describe  # noqa: E402

OUTPUT = ROOT / 'paper/odi2026/generated/range_coverage.tex'
LAYERS_OUTPUT = ROOT / 'paper/odi2026/generated/range_coverage_layers.tex'
SELECTIONS = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/family/variants'
TRUNCATED = ['phase_late', 'phase_middle']
# Row order and labels of the family table (tab:supp-family) in the appendix.
LABELS = {'episode_head': 'Episode head', 'episode_tail': 'Episode tail', 'even_episodes': 'Even episodes',
          'odd_episodes': 'Odd episodes', 'phase_early': 'Phase early', 'phase_middle': 'Phase middle',
          'phase_late': 'Phase late', 'fixed_random': 'Fixed random'}
LAYER_LABELS = {'conv1': 'Hidden 1', 'conv2': 'Hidden 2', 'conv3': 'Output'}


def pct(x):
    return '%.1f' % (100 * x)


def check(record, first_steps):
    """Refuse the wording unless the record and the calibration selections show it."""
    rules = record['rules']
    if sorted(rules) != sorted(LABELS) or sorted(first_steps) != sorted(LABELS):
        raise ValueError('table assumes the eight registered rules')
    # A rule truncates when its calibrated final-layer upper bound is well inside tanh's range.
    truncated = sorted(r for r, e in rules.items() if e['layers']['conv3']['range'][1] < 0.5)
    if truncated != TRUNCATED or any(rules[r]['edgetpu']['action_max'] >= 0.5 for r in truncated):
        raise ValueError('wording assumes exactly the middle and late rules truncate on both paths')
    early_end = record['phases']['early'][1]
    if sorted(r for r, t in first_steps.items() if t > early_end) != TRUNCATED:
        raise ValueError('wording assumes the truncating rules are exactly those without early-phase rows')
    if any(rules[r]['edgetpu']['outcome']['terminal_success'] <= rules[r]['outcome']['terminal_success'] for r in truncated):
        raise ValueError('wording assumes the Edge TPU keeps higher success under the truncated rules')
    hidden = max(v for e in rules.values() for layer in ('conv1', 'conv2')
                 for v in e['layers'][layer]['state_fraction_any_outside'].values())
    output = min(rules[r]['layers']['conv3']['state_fraction_any_outside']['early'] for r in truncated)
    if hidden >= output:
        raise ValueError('wording assumes hidden layers leave their ranges less often than the truncated output layer')
    return hidden, output


def level_zero(rule):
    """Whether this rule's Hailo build fell back to level 0, read the way the M-series gate reads the log."""
    gate = dfc_gate((describe.COMPILED / rule / 'hailo' / 'optimize.stdout.log').read_text())
    return gate['requested_level_reduced'] and not gate['any_learned_stage_completed']


def render(record, first_steps, levels):
    check(record, first_steps)
    if sorted(levels) != sorted(LABELS) or not all(levels.values()):
        raise ValueError('caption assumes every rule is from the original level-0 Hailo family')
    rules = record['rules']
    early = record['phases']['early']
    rows = []
    for rule, label in LABELS.items():
        e = rules[rule]
        lo, hi = e['layers']['conv3']['range']
        rows.append('%s & $[%.2f, %.2f]$ & %s & %s & %s & %s \\\\' % (
            label, lo, hi, pct(e['layers']['conv3']['state_fraction_any_outside']['early']),
            pct(e['device']['state_fraction_any_at_bound']['early']), pct(e['outcome']['terminal_success']),
            pct(e['edgetpu']['outcome']['terminal_success'])))
    edge_success = min(rules[r]['edgetpu']['outcome']['terminal_success'] for r in TRUNCATED)
    return (
        'A post-outcome inspection reads each Hailo file\'s '
        'calibrated range for the output (tanh) layer and compares it with FP32 activations and recorded Hailo-8 '
        'actions on the fixed 800-state panel (Table~\\ref{tab:range-diagnostic}; \\appref{app:range-coverage}).\n\n'
        '\\begin{table}[ht]\n\\centering\n\\small\n'
        '\\caption{Output-layer range diagnostic for the original level-0 Hailo family '
        '(Table~\\ref{tab:supp-family}) on the fixed 800-state panel, early-phase states (steps %d--%d). '
        '\\emph{Outside}: states with an FP32 output activation outside the calibrated range. '
        '\\emph{At bound}: states with a recorded Hailo-8 action at a calibrated bound (\\appref{app:range-coverage} '
        'gives both definitions). Both are fixed-panel '
        'measurements, not observations of clipping inside the accelerator or during the failing rollouts. '
        'Success: terminal success on 1{,}024 paired starts. Ranges are rounded for display; outside-range '
        'fractions use the unrounded bounds.}\n'
        '\\label{tab:range-diagnostic}\n'
        '\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n'
        '& Hailo output & Outside & At bound & \\multicolumn{2}{c}{Success (\\%%)} \\\\\n'
        '\\cmidrule(lr){5-6}\n'
        'Calibration rule & range & (\\%%) & (\\%%) & Hailo & Edge TPU \\\\\n\\midrule\n'
        '%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n'
        'Only phase-middle and phase-late, the two rules whose calibration rows contain no early-phase state, '
        'calibrate the output layer to a restricted range; under them, early-phase FP32 outputs leave that range, '
        'Hailo-8 actions sit at its bounds, and Hailo-8 success collapses. The table does not explain the '
        'cross-path gap: under the same rules the Edge TPU\'s recorded actions show a similar upper bound, although '
        'its internal ranges were not read, yet its success stays at approximately %s\\%%. The restricted range is '
        'therefore a possible contributor, not an isolated cause.\n'
        % (early[0], early[1], '\n'.join(rows), pct(edge_success)))


def render_layers(record, first_steps):
    hidden, output = check(record, first_steps)
    rules = record['rules']
    phases = list(record['phases'])
    rows = []
    for rule, label in LABELS.items():
        cells = [pct(rules[rule]['layers'][layer]['state_fraction_any_outside'][p])
                 for layer in LAYER_LABELS for p in phases]
        rows.append('%s & %s \\\\' % (label, ' & '.join(cells)))
    header = ' & '.join('\\multicolumn{%d}{c}{%s}' % (len(phases), name) for name in LAYER_LABELS.values())
    rules_cmid = ''.join('\\cmidrule(lr){%d-%d}' % (2 + i * len(phases), 1 + (i + 1) * len(phases))
                         for i in range(len(LAYER_LABELS)))
    sub = ' & '.join([p[0].upper() for p in phases] * len(LAYER_LABELS))
    spans = ', '.join('%s %d--%d' % (p, lo, hi) for p, (lo, hi) in record['phases'].items())
    tolerance = round(math.log10(describe.BOUND_TOLERANCE))
    if 10.0 ** tolerance != describe.BOUND_TOLERANCE:
        raise ValueError('definition sentence assumes a power-of-ten bound tolerance')
    return (
        'A state counts as \\emph{outside} a layer\'s range when any component of that layer\'s FP32 activation '
        'lies strictly below or above its calibrated bounds, and as \\emph{at bound} when any component of its '
        'recorded Hailo-8 action lies within $10^{%d}$ of a calibrated output bound. '
        'Out-of-range activations are most frequent at the output layer (Table~\\ref{tab:range-layers}): '
        '%s\\%% of early-phase states under phase-middle and phase-late, against at most %s\\%% for either '
        'hidden layer under any rule and phase.\n\n'
        '\\begin{table}[ht]\n\\centering\n\\small\n'
        '\\caption{Panel states (\\%%) with an FP32 activation outside the calibrated range of each layer, by '
        'episode phase (%s). These are fixed-panel measurements, not observations of clipping inside the '
        'accelerator.}\n'
        '\\label{tab:range-layers}\n'
        '\\begin{tabular}{@{}l%s@{}}\n\\toprule\n& %s \\\\\n%s\n'
        'Calibration rule & %s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
        % (tolerance, pct(output), pct(hidden), spans, 'r' * (len(phases) * len(LAYER_LABELS)), header, rules_cmid,
           sub, '\n'.join(rows)))


def first_steps():
    """The earliest timestep among each rule's calibration rows, from its selection record."""
    return {rule: json.loads((SELECTIONS / rule / 'selection.json').read_text())['t_min'] for rule in LABELS}


def generate(check_only=False):
    record = json.loads(describe.OUTPUT.read_text())
    if describe.describe() != record:
        raise ValueError('retained files no longer reproduce the range-coverage record')
    steps = first_steps()
    levels = {rule: level_zero(rule) for rule in LABELS}
    for path, text in ((OUTPUT, render(record, steps, levels)), (LAYERS_OUTPUT, render_layers(record, steps))):
        if check_only:
            if not path.exists() or path.read_text() != text:
                raise ValueError('stale range-coverage fragment: %s' % path.name)
        else:
            path.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    generate(parser.parse_args().check)
