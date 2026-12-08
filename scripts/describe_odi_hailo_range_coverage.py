"""Post-outcome description of calibrated activation ranges in the ODI FetchReach Hailo family.

Written after the task outcomes were known, in answer to a reviewer's request
for a direct diagnostic; it registers nothing and decides no claim. For each
of the eight Hailo calibration rules it reads the per-layer calibrated output
ranges (limvals_out) from the retained optimized HAR, rebuilds the FP32 network
from that HAR's native weights, and counts how often FP32 activations on the
fixed 800-state measurement panel fall outside each rule's ranges, by episode
phase. The FP32 rebuild must reproduce the panel's recorded FP32 actions or the
script halts. Task outcomes are joined from the committed E21 summary.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from aep.provenance import committed_value as cv  # noqa: E402
from run_mlsys_architecture_campaign import save, sha  # noqa: E402

E20 = 'configs/iclr27_e20_fetchreach_calibration_match_v1.json'
COMPILED = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/compiled'
PANEL = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/measurement_panel/states.npz'
OUTCOMES = ROOT / 'docs/iclr27/E21/2026-08-03_results/e21_result_summary.json'
OUTPUT = ROOT / 'docs/odi2026/range_coverage_v1/result.json'
DUMPS = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/dumps/hailo'
EDGETPU_DUMPS = ROOT / 'runs/iclr27/E20/fetchreach_calibration_match_v1/dumps/edgetpu'
# A device action counts as saturated when it equals a calibrated output bound to float32 precision.
BOUND_TOLERANCE = 1e-6
LAYERS = ('conv1', 'conv2', 'conv3')
# Episode phases as the ODI paper defines its phase rules (50-step episodes): steps 0-15, 16-31, 32-49.
PHASES = {'early': [0, 15], 'middle': [16, 31], 'late': [32, 49]}
TOLERANCE = 1e-5


def har_arrays(rule):
    path = COMPILED / rule / 'hailo' / ('aep_e20_%s_optimized.har' % rule)
    with tarfile.open(path) as archive:
        meta = json.load(archive.extractfile('aep_e20_%s.metadata.json' % rule))
        load = lambda key: np.load(io.BytesIO(archive.extractfile(meta[key]).read()))  # noqa: E731
        return path, load('params'), load('params_translated')


def forward(weights, prefix, x):
    """FP32 forward pass through the native graph; returns each layer's output and the final action."""
    out, h = {}, x
    for name, act in (('conv1', 'relu'), ('conv2', 'relu'), ('conv3', 'tanh')):
        h = h @ weights[prefix + name + '/kernel:0'][0, 0] + weights[prefix + name + '/bias:0']
        h = np.maximum(h, 0) if act == 'relu' else np.tanh(h)
        out[name] = h
    for name in ('normalization1', 'normalization2'):
        h = h * weights[prefix + name + '/kernel:0'][0, 0, :, 0] + weights[prefix + name + '/bias:0']
    return out, h


def device_actions(rule, state_ids, root=DUMPS):
    """The device actions recorded for this rule's first repeat, ordered like the panel."""
    rows = {}
    for line in (root / rule / 'repeat0.jsonl').read_text().splitlines():
        record = json.loads(line)
        if not record['valid']:
            raise ValueError('invalid device row for %s' % rule)
        rows[record['state_id']] = record['pi_backend']
    if sorted(rows) != sorted(int(s) for s in state_ids):
        raise ValueError('device dump states do not match the panel for %s' % rule)
    return np.asarray([rows[int(s)] for s in state_ids], dtype=np.float64), sha(root / rule / 'repeat0.jsonl')


def describe():
    panel = np.load(PANEL)
    x, t, reference = panel['actor_input'].astype(np.float64), panel['t'], panel['pi_fp32'].astype(np.float64)
    phase_of = {name: (t >= lo) & (t <= hi) for name, (lo, hi) in PHASES.items()}
    summary = json.loads(OUTCOMES.read_text())
    outcomes = {c['condition']: c for c in summary['condition_results']}
    rules = sorted(p.name for p in COMPILED.iterdir() if (p / 'hailo').is_dir())
    result = {'role': 'Post-outcome description; not registered, decides no claim.', 'panel_sha256': sha(PANEL),
              'outcomes_sha256': sha(OUTCOMES), 'phases': PHASES, 'rules': {}}
    for rule in rules:
        path, weights, translated = har_arrays(rule)
        prefix = 'aep_e20_%s/' % rule
        layers, action = forward(weights, prefix, x)
        error = float(np.abs(action - reference).max())
        if error > TOLERANCE:
            raise ValueError('FP32 rebuild does not reproduce the recorded actions for %s: %g' % (rule, error))
        entry = {'har_sha256': sha(path), 'fp32_max_abs_error': error, 'layers': {}}
        for layer in LAYERS:
            lo, hi = (float(v) for v in translated[prefix + layer + '/limvals_out:0'])
            values = layers[layer]
            outside = (values < lo) | (values > hi)
            entry['layers'][layer] = {
                'range': [lo, hi],
                'element_fraction_outside': {p: float(outside[m].mean()) for p, m in phase_of.items()},
                'state_fraction_any_outside': {p: float(outside[m].any(1).mean()) for p, m in phase_of.items()}}
        lo, hi = entry['layers']['conv3']['range']
        device, dump_sha = device_actions(rule, panel['state_id'])
        pinned = (np.abs(device - lo) < BOUND_TOLERANCE) | (np.abs(device - hi) < BOUND_TOLERANCE)
        entry['device'] = {'dump_sha256': dump_sha,
                           'component_fraction_at_bound': {p: float(pinned[m].mean()) for p, m in phase_of.items()},
                           'state_fraction_any_at_bound': {p: float(pinned[m].any(1).mean()) for p, m in phase_of.items()},
                           'mean_abs_action_error': {p: float(np.abs(device - reference)[m].mean()) for p, m in phase_of.items()}}
        # The Edge TPU artifact for the same rule, for comparison: its ranges are not read (no TFLite reader here),
        # only its recorded actions and outcome.
        edge, edge_sha = device_actions(rule, panel['state_id'], EDGETPU_DUMPS)
        edge_outcome = outcomes['e20_edgetpu_' + rule]
        entry['edgetpu'] = {'dump_sha256': edge_sha, 'action_max': float(edge.max()), 'action_min': float(edge.min()),
                            'mean_abs_action_error': {p: float(np.abs(edge - reference)[m].mean()) for p, m in phase_of.items()},
                            'outcome': {'return_loss': edge_outcome['fp32_minus_condition_return'],
                                        'terminal_success': edge_outcome['terminal_success_rate']}}
        entry['device']['action_max'], entry['device']['action_min'] = float(device.max()), float(device.min())
        condition = outcomes.get('e20_hailo_' + rule)
        entry['outcome'] = None if condition is None else {
            'return_loss': condition['fp32_minus_condition_return'], 'terminal_success': condition['terminal_success_rate']}
        result['rules'][rule] = entry
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = describe()
    if args.check:
        if json.loads(OUTPUT.read_text()) != result:
            raise ValueError('stale range-coverage description')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        save(OUTPUT, result)
    for rule, entry in result['rules'].items():
        c3 = entry['layers']['conv3']
        print(rule, 'range', np.round(c3['range'], 3), 'FP32 outside', {k: round(v, 3) for k, v in c3['state_fraction_any_outside'].items()},
              'device at bound', {k: round(v, 3) for k, v in entry['device']['state_fraction_any_at_bound'].items()},
              'outcome', {k: round(v, 3) for k, v in (entry['outcome'] or {}).items()})
