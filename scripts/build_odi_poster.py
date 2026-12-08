"""Build the ODI 2026 poster (61 cm x 85 cm portrait) as one HTML page and a print PDF.

Every number on the poster is read from the committed audit outputs listed in
SOURCES; nothing is typed in. The reach-trajectory panel reads the per-step
traces of the action-timing follow-up (FP32 arm and device arm on the same 128
starts) and says so on the poster. `--check` rebuilds the HTML and manifest in
memory and fails if they differ from the committed files; `--pdf` renders the
PDF with the headless Chromium that Playwright installed under ~/.cache.

    python scripts/build_odi_poster.py            # write html + manifest
    python scripts/build_odi_poster.py --pdf      # also render the PDF
    python scripts/build_odi_poster.py --check    # guard
"""
import argparse
import base64
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'paper/odi2026/poster'
HTML_PATH = OUT_DIR / 'odi2026_poster.html'
PDF_PATH = OUT_DIR / 'odi2026_poster.pdf'
MANIFEST_PATH = OUT_DIR / 'poster_manifest.json'
ASSETS = OUT_DIR / 'assets'

SOURCES = {
    'e21_condition_results': 'docs/iclr27/E21/2026-08-03_results/e21_condition_results.csv',
    'e21_result_summary': 'docs/iclr27/E21/2026-08-03_results/e21_result_summary.json',
    'e21_scalar_matched': 'docs/iclr27/E21/2026-08-03_results/e21_scalar_matched_pair_results.csv',
    'e21_config': 'configs/iclr27_e21_fetchreach_artifact_family_v1.json',
    'e23_primary_summary': 'docs/iclr27/E23/2026-08-03_outcome_results/e23_primary_summary.json',
    'e23_policy_contrasts': 'docs/iclr27/E23/2026-08-03_outcome_results/e23_primary_policy_contrasts.csv',
    'e23_condition_summary': 'docs/iclr27/E23/2026-08-03_outcome_results/e23_descriptive_condition_summary.csv',
    'm8_result_summary': 'docs/mlforsystems2026/M8/2026-08-23_results/m8_result_summary.json',
    'm10_result_summary': 'docs/mlforsystems2026/M10/2026-08-24_results/m10_result_summary.json',
    'm2_row_order_conditions': 'docs/mlforsystems2026/2026-08-12_m2_dfc_row_order/m2_dfc_row_order_condition_summary.csv',
    'm2_row_order_decision': 'docs/mlforsystems2026/2026-08-12_m2_dfc_row_order/m2_dfc_row_order_decision.json',
    'range_coverage_table': 'paper/odi2026/generated/range_coverage.tex',
    'timing_fp32_result': 'data/iclr27/action_timing_intervention_v1/cohort_v2/0/result.json',
    'timing_fp32_trace': 'data/iclr27/action_timing_intervention_v1/cohort_v2/0/trace.jsonl',
    'timing_device_result': 'data/iclr27/action_timing_intervention_v1/cohort_v2/1/result.json',
    'timing_device_trace': 'data/iclr27/action_timing_intervention_v1/cohort_v2/1/trace.jsonl',
    'font': 'paper/odi2026/poster/assets/inter-latin-variable.woff2',
    'logo_affiliation': 'paper/odi2026/poster/assets/logo_lg_electronics.svg',
    'logo_workshop': 'paper/odi2026/poster/assets/logo_odi.png',
    'qr_svg': 'paper/odi2026/poster/assets/qr.svg',
    'qr_page_svg': 'paper/odi2026/poster/assets/qr_page.svg',
    'qr_page_meta': 'paper/odi2026/poster/assets/qr_page.json',
    'reach_frames_manifest': 'paper/odi2026/poster/assets/reach_frames/reach_frames_manifest.json',
    'qr_meta': 'paper/odi2026/poster/assets/qr.json',
}

RULES = [
    ('even_episodes', 'Even episodes'), ('odd_episodes', 'Odd episodes'),
    ('episode_head', 'Episode head'), ('episode_tail', 'Episode tail'),
    ('phase_early', 'Phase early'), ('phase_middle', 'Phase middle'),
    ('phase_late', 'Phase late'), ('fixed_random', 'Fixed random'),
]
COLORS = {
    'hailo': '#D9480F', 'edgetpu': '#0B7285', 'fp32': '#1C4E80', 'ink': '#14213D',
    'muted': '#5C6B7A', 'line': '#C9D1D9', 'band': '#F2F5F8', 'accent': '#F08C00', 'ok': '#2B8A3E',
}
PAGE_W_MM, PAGE_H_MM = 610, 850


def require(condition, message):
    if not condition:
        raise SystemExit('build_odi_poster: ' + message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(key):
    return json.loads((ROOT / SOURCES[key]).read_text())


def load_csv(key):
    with open(ROOT / SOURCES[key], newline='') as handle:
        return list(csv.DictReader(handle))


def pct(x, digits=1):
    return '%.*f%%' % (digits, 100.0 * x)


def num(x, digits=2):
    return '%.*f' % (digits, x)


def ci(lo, hi, digits=2):
    return '[%s, %s]' % (num(lo, digits), num(hi, digits))


# ----------------------------------------------------------------------------- numbers


def family_numbers():
    rows = {r['condition']: r for r in load_csv('e21_condition_results')}
    summary = load_json('e21_result_summary')
    config = load_json('e21_config')
    fam = {f['backend']: f for f in summary['family_results']}
    require(set(fam) == {'hailo', 'edgetpu'}, 'E21 family results must cover hailo and edgetpu')
    out = {'fp32_mean_return': float(rows['fp32']['mean_return']),
           'starts': int(rows['fp32']['seed_count']),
           'success_distance_m': float(config['environment']['success_distance_m']),
           'threshold': float(fam['hailo']['practical_threshold_return']),
           'artifacts': {}, 'range': {}}
    for backend in ('hailo', 'edgetpu'):
        per_rule = {}
        for rule, label in RULES:
            r = rows['e20_%s_%s' % (backend, rule)]
            require(int(r['seed_count']) == out['starts'], 'unequal start counts in E21')
            per_rule[rule] = {'label': label, 'return_loss': float(r['fp32_minus_condition_return']),
                              'success': float(r['terminal_success_rate']),
                              'mean_return': float(r['mean_return'])}
        out['artifacts'][backend] = per_rule
        f = fam[backend]
        require(f['friedman_holm_p'] < 0.001, 'family heterogeneity p is no longer below 0.001')
        best = max(per_rule.values(), key=lambda a: a['mean_return'])
        worst = min(per_rule.values(), key=lambda a: a['mean_return'])
        require(abs(best['mean_return'] - f['best_mean_return']) < 1e-9, 'best artifact mismatch')
        require(abs(worst['mean_return'] - f['worst_mean_return']) < 1e-9, 'worst artifact mismatch')
        require(abs((best['mean_return'] - worst['mean_return']) - f['fixed_family_return_range']) < 1e-6,
                'family range is not best minus worst')
        out['range'][backend] = {'value': f['fixed_family_return_range'], 'lo': f['range_bootstrap_ci_low'],
                                 'hi': f['range_bootstrap_ci_high'], 'best': best, 'worst': worst}
    return out


def replication_numbers():
    primary = load_json('e23_primary_summary')['primary']
    contrasts = load_csv('e23_policy_contrasts')
    conditions = {r['condition']: r for r in load_csv('e23_condition_summary')}
    policies = [{'seed': r['policy_seed'], 'contrast': float(r['mean_return_contrast']),
                 'starts': int(r['paired_episode_count'])} for r in contrasts]
    require(len(policies) == primary['policy_count'] == 8, 'eight policies expected')
    favor = sum(p['contrast'] > 0 for p in policies)
    mean = sum(p['contrast'] for p in policies) / len(policies)
    require(abs(mean - primary['mean_return_contrast']) < 1e-9, 'policy-mean contrast mismatch')
    starts = {p['starts'] for p in policies}
    require(len(starts) == 1, 'unequal paired start counts across policies')
    return {'policies': policies, 'favor_early': favor, 'mean': mean,
            'lo': primary['policy_bootstrap_95_ci'][0], 'hi': primary['policy_bootstrap_95_ci'][1],
            'p': primary['exact_two_sided_sign_flip_p'], 'starts_per_policy': starts.pop(),
            'pooled_success_middle': float(conditions['hailo_phase_middle']['terminal_success_rate']),
            'pooled_success_early': float(conditions['hailo_phase_early']['terminal_success_rate']),
            'threshold': primary['practical_threshold_return']}


def compiler_numbers(family):
    m8 = load_json('m8_result_summary')['primary']['level1_eight_rule_family']
    m10 = load_json('m10_result_summary')['primary']['results']
    rows = [
        ('Level 0 (auto), 64 rows, stride 4', family['range']['hailo']['value'],
         family['range']['hailo']['lo'], family['range']['hailo']['hi'], 'locked'),
        ('Level 1 (forced), 64 rows, stride 4', m8['best_minus_worst_mean_return_range'],
         m8['selection_aware_range_bootstrap_95_ci'][0], m8['selection_aware_range_bootstrap_95_ci'][1], 'informed'),
        ('Level 0 (forced), all 256 rows used', m10['level0_calibset256']['best_minus_worst_mean_return_range'],
         m10['level0_calibset256']['selection_aware_range_bootstrap_95_ci'][0],
         m10['level0_calibset256']['selection_aware_range_bootstrap_95_ci'][1], 'informed'),
        ('Level 3 AdaRound, all 256 rows used', m10['level3_calibset256']['best_minus_worst_mean_return_range'],
         m10['level3_calibset256']['selection_aware_range_bootstrap_95_ci'][0],
         m10['level3_calibset256']['selection_aware_range_bootstrap_95_ci'][1], 'informed'),
    ]
    return [{'label': a, 'value': b, 'lo': c, 'hi': d, 'status': e} for a, b, c, d, e in rows]


def row_order_numbers():
    rows = {r['condition']: r for r in load_csv('m2_row_order_conditions')}
    decision = load_json('m2_row_order_decision')
    ret = decision['full_original_minus_full_reverse_return']
    original, reverse = rows['full_original'], rows['full_reverse']
    require(decision['first64_identity_checks']['original_full_vs_explicit_first64']['exact_episode_outcome_match'],
            'full-256 build no longer matches its explicit first-64 control')
    gain = float(reverse['mean_return']) - float(original['mean_return'])
    require(abs(gain + ret['mean']) < 1e-9, 'row-order return gain mismatch')
    return {'success_original': float(original['terminal_success_rate']),
            'success_reverse': float(reverse['terminal_success_rate']),
            'gain': gain, 'lo': -ret['bootstrap_95_ci'][1], 'hi': -ret['bootstrap_95_ci'][0],
            'starts': int(original['seed_count'])}


def range_table():
    text = (ROOT / SOURCES['range_coverage_table']).read_text()
    rows = []
    for line in text.splitlines():
        m = re.match(r'^(.+?) & \$\[(-?[\d.]+), (-?[\d.]+)\]\$ & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) \\\\$', line.strip())
        if m:
            rows.append({'rule': m.group(1), 'lo': m.group(2), 'hi': m.group(3), 'outside': m.group(4),
                         'at_bound': m.group(5), 'hailo': m.group(6), 'edgetpu': m.group(7)})
    require(len(rows) == 8, 'range diagnostic table must have eight rows, found %d' % len(rows))
    return rows


def proxy_numbers(family):
    pairs = load_csv('e21_scalar_matched')
    require(len(pairs) == 5, 'five scalar-matched pairs expected')
    gaps, pps = [], []
    for r in pairs:
        gaps.append(abs(float(r['return_a_minus_b_mean'])))
        a_backend, a_rule = r['candidate_a'].split('.')
        b_backend, b_rule = r['candidate_b'].split('.')
        pps.append(abs(family['artifacts'][a_backend][a_rule]['success'] - family['artifacts'][b_backend][b_rule]['success']))
    return {'pairs': len(pairs), 'gap_min': min(gaps), 'gap_max': max(gaps), 'pp_max': 100.0 * max(pps)}


# ----------------------------------------------------------------------------- reach traces


def read_trace(key):
    """Per start: the pre-action gripper offset from the goal, then one offset per step (metres)."""
    episodes = {}
    with open(ROOT / SOURCES[key]) as handle:
        for line in handle:
            r = json.loads(line)
            goal = r['desired_goal']
            ep = episodes.setdefault(r['episode_seed'], {'points': [], 'dist': []})
            if r['step'] == 0:
                start = r['observation'][:3]
                ep['points'].append([start[i] - goal[i] for i in range(3)])
                ep['dist'].append(r['initial_distance'])
            ep['points'].append([r['achieved_goal'][i] - goal[i] for i in range(3)])
            ep['dist'].append(r['distance'])
    return episodes


def reach_data(success_m):
    fp32_result = load_json('timing_fp32_result')
    device_result = load_json('timing_device_result')
    require(fp32_result['arm'] == 'fp32' and device_result['arm'] == 'artifact', 'unexpected timing arms')
    require(fp32_result['cell'] == device_result['cell'], 'timing arms come from different cells')
    require(fp32_result['complete'] and device_result['complete'], 'timing arms incomplete')
    fp32, device = read_trace('timing_fp32_trace'), read_trace('timing_device_trace')
    require(set(fp32) == set(device), 'the two arms do not share their starts')
    seeds = sorted(fp32)
    horizon = {len(e['points']) - 1 for e in list(fp32.values()) + list(device.values())}
    require(horizon == {50}, 'every episode must have 50 steps')
    rows = {arm: {r['episode_seed']: r for r in res['rows']} for arm, res in (('fp32', fp32_result), ('device', device_result))}
    for arm, eps in (('fp32', fp32), ('device', device)):
        for seed, ep in eps.items():
            require((ep['dist'][-1] < success_m) == bool(rows[arm][seed]['terminal_success']),
                    'trace terminal distance disagrees with the recorded terminal success (%s, %d)' % (arm, seed))
    success_fp32 = sum(rows['fp32'][s]['terminal_success'] for s in seeds)
    success_device = sum(rows['device'][s]['terminal_success'] for s in seeds)
    cell = fp32_result['cell']
    m = re.match(r'seed(\d+)__(\w+?)__level(\d)_calibset(\d+)$', cell)
    require(m is not None, 'cannot parse timing cell ' + cell)
    frame_cm = 40.0
    leave = sum(any(max(abs(p[0]), abs(p[1])) * 100 > frame_cm for p in device[s]['points']) for s in seeds)
    return {'seeds': seeds, 'fp32': fp32, 'device': device, 'starts': len(seeds), 'horizon': 50,
            'success_fp32': success_fp32, 'success_device': success_device,
            'policy_seed': m.group(1), 'rule': m.group(2).replace('_', ' '), 'level': m.group(3),
            'rows': m.group(4), 'frame_cm': frame_cm, 'leave_frame': leave,
            'mean_return_fp32': sum(rows['fp32'][s]['return'] for s in seeds) / len(seeds),
            'mean_return_device': sum(rows['device'][s]['return'] for s in seeds) / len(seeds),
            'terminal_success_device': {s: bool(rows['device'][s]['terminal_success']) for s in seeds}}


# ----------------------------------------------------------------------------- svg helpers


def esc(text):
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg_text(x, y, text, size=20, weight=400, anchor='start', fill=None, extra=''):
    if fill is None:
        fill = COLORS['ink']
    return '<text x="%.1f" y="%.1f" font-size="%d" font-weight="%d" text-anchor="%s" fill="%s"%s>%s</text>' % (
        x, y, size, weight, anchor, fill, extra, esc(text))


def family_chart(family):
    """Two panels per calibration rule: terminal success and return loss (log axis)."""
    W, H = 1000, 560
    top, bottom = 60, H - 56
    rows = [r for r, _ in RULES]
    order = sorted(rows, key=lambda r: family['artifacts']['hailo'][r]['return_loss'])
    step = (bottom - top) / len(order)
    left_x0, left_x1 = 230, 560
    right_x0, right_x1 = 640, 925
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart">' % (W, H)]
    parts.append(svg_text(left_x0, 30, 'Terminal success (%)', 24, 700))
    parts.append(svg_text(right_x0, 30, 'Return loss vs FP32 (log axis)', 24, 700))
    # success axis
    for v in (0, 25, 50, 75, 100):
        x = left_x0 + (left_x1 - left_x0) * v / 100
        parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (x, top - 8, x, bottom, COLORS['line']))
        parts.append(svg_text(x, bottom + 30, str(v), 20, 400, 'middle', COLORS['muted']))
    lmin, lmax = 0.1, 20.0

    def lx(v):
        v = min(max(v, lmin), lmax)
        return right_x0 + (right_x1 - right_x0) * (math.log10(v) - math.log10(lmin)) / (math.log10(lmax) - math.log10(lmin))
    for v, lab in ((0.1, '0.1'), (0.5, '0.5'), (1, '1'), (5, '5'), (10, '10'), (20, '20')):
        x = lx(v)
        dash = ' stroke-dasharray="6 5"' if v == family['threshold'] else ''
        color = COLORS['accent'] if v == family['threshold'] else COLORS['line']
        parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="%s"%s/>' % (x, top - 8, x, bottom, color, '2' if dash else '1', dash))
        parts.append(svg_text(x, bottom + 30, lab, 20, 700 if dash else 400, 'middle', COLORS['accent'] if dash else COLORS['muted']))
    parts.append(svg_text(lx(family['threshold']), top - 16, 'reference %.1f' % family['threshold'], 18, 700, 'middle', COLORS['accent']))
    halo = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"'
    for i, rule in enumerate(order):
        yc = top + step * (i + 0.5)
        if i % 2 == 0:
            parts.append('<rect x="0" y="%.1f" width="%d" height="%.1f" fill="%s"/>' % (top + step * i, W, step, COLORS['band']))
        parts.append(svg_text(left_x0 - 14, yc + 7, family['artifacts']['hailo'][rule]['label'], 24, 600, 'end'))
        for backend, dy in (('hailo', -11), ('edgetpu', 11)):
            a = family['artifacts'][backend][rule]
            color = COLORS[backend]
            xs = left_x0 + (left_x1 - left_x0) * a['success']
            parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="9" stroke-linecap="round"/>' % (left_x0, yc + dy, xs, yc + dy, color))
            parts.append(svg_text(xs + 10, yc + dy + 6, '%.1f' % (100 * a['success']), 19, 600, 'start', color))
            xr = lx(a['return_loss'])
            parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="9" stroke-linecap="round"/>' % (right_x0, yc + dy, xr, yc + dy, color))
            parts.append(svg_text(xr + 10, yc + dy + 6, '%.2f' % a['return_loss'], 19, 600, 'start', color, halo))
    parts.append('</svg>')
    return ''.join(parts)


def replication_chart(rep):
    W, H = 1000, 356
    top, bottom = 80, H - 56
    x0, x1 = 170, 960
    vmin = -2.0
    vmax = max(16.0, math.ceil(max(p['contrast'] for p in rep['policies'])) + 2.0)  # every bar and label stays inside the axis
    halo = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="6" stroke-linejoin="round"'

    def px(v):
        return x0 + (x1 - x0) * (v - vmin) / (vmax - vmin)
    policies = sorted(rep['policies'], key=lambda p: p['contrast'])
    step = (bottom - top) / len(policies)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart">' % (W, H)]
    parts.append(svg_text(x0, 30, 'Hailo-8 level 0: early minus middle paired return, per policy seed', 24, 700))
    for v in (0, 5, 10, 15):
        parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="%d"/>' % (px(v), top - 6, px(v), bottom, COLORS['ink'] if v == 0 else COLORS['line'], 2 if v == 0 else 1))
        parts.append(svg_text(px(v), bottom + 30, str(v), 20, 400, 'middle', COLORS['muted']))
    parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="2" stroke-dasharray="6 5"/>' % (px(rep['threshold']), top - 6, px(rep['threshold']), bottom, COLORS['accent']))
    parts.append(svg_text(px(rep['threshold']) + 8, top - 14, 'reference %.1f' % rep['threshold'], 18, 700, 'start', COLORS['accent']))
    parts.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s" opacity="0.18"/>' % (px(rep['lo']), top - 6, px(rep['hi']) - px(rep['lo']), bottom - top + 6, COLORS['hailo']))
    parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="3"/>' % (px(rep['mean']), top - 6, px(rep['mean']), bottom, COLORS['hailo']))
    parts.append(svg_text(px(rep['mean']), top - 14, 'policy mean %.2f %s' % (rep['mean'], ci(rep['lo'], rep['hi'])), 19, 700, 'middle', COLORS['hailo']))
    for i, p in enumerate(policies):
        yc = top + step * (i + 0.5)
        parts.append(svg_text(x0 - 12, yc + 8, 'seed %s' % p['seed'], 22, 500, 'end'))
        color = COLORS['hailo'] if p['contrast'] > 0 else COLORS['muted']
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="14" stroke-linecap="round"/>' % (px(0), yc, px(p['contrast']), yc, color))
        parts.append(svg_text(px(max(p['contrast'], 0)) + 12, yc + 7, '%+.2f' % p['contrast'], 20, 600, 'start', color, halo))
    parts.append('</svg>')
    return ''.join(parts)


def reach_svgs(reach):
    """Top view of the gripper path relative to the goal, and distance to goal per step."""
    S = 530
    frame = reach['frame_cm']
    cx = cy = S / 2
    scale = (S / 2 - 52) / frame

    def tx(dx_cm):
        return cx + dx_cm * scale

    def ty(dy_cm):
        return cy - dy_cm * scale
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart reach-top">' % (S, S)]
    parts.append('<defs><clipPath id="reachclip"><rect x="%.1f" y="%.1f" width="%.1f" height="%.1f"/></clipPath></defs>' % (tx(-frame), ty(frame), 2 * frame * scale, 2 * frame * scale))
    parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#FFFFFF" stroke="%s"/>' % (tx(-frame), ty(frame), 2 * frame * scale, 2 * frame * scale, COLORS['line']))
    for g in (-30, -20, -10, 10, 20, 30):
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>' % (tx(g), ty(frame), tx(g), ty(-frame), COLORS['band']))
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>' % (tx(-frame), ty(g), tx(frame), ty(g), COLORS['band']))
    for g in (-40, -20, 0, 20, 40):
        parts.append(svg_text(tx(g), S - 8, str(g), 20, 400, 'middle', COLORS['muted']))
        parts.append(svg_text(tx(-frame) - 7, ty(g) + 6, str(g), 20, 400, 'end', COLORS['muted']))
    parts.append(svg_text(cx, 26, 'Top view: gripper minus goal, x (cm) by y (cm)', 22, 700, 'middle'))
    parts.append('<g clip-path="url(#reachclip)">')
    r5 = 100 * reach['_success_m'] * scale
    parts.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" opacity="0.15"/>' % (cx, cy, r5, COLORS['ok']))
    parts.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="none" stroke="%s" stroke-width="2"/>' % (cx, cy, r5, COLORS['ok']))
    for arm, color, opacity in (('fp32', COLORS['fp32'], 0.35), ('device', COLORS['hailo'], 0.45)):
        for seed in reach['seeds']:
            pts = ' '.join('%.1f,%.1f' % (tx(100 * p[0]), ty(100 * p[1])) for p in reach[arm][seed]['points'])
            parts.append('<polyline class="path %s" data-seed="%d" fill="none" stroke="%s" stroke-width="1.6" opacity="%.2f" points="%s"/>' % (arm, seed, color, opacity, pts))
    for arm, color in (('fp32', COLORS['fp32']), ('device', COLORS['hailo'])):
        for seed in reach['seeds']:
            p = reach[arm][seed]['points'][-1]
            parts.append('<circle class="head %s" data-seed="%d" cx="%.1f" cy="%.1f" r="3.2" fill="%s"/>' % (arm, seed, tx(100 * p[0]), ty(100 * p[1]), color))
    parts.append('</g>')
    parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="none" stroke="%s"/>' % (tx(-frame), ty(frame), 2 * frame * scale, 2 * frame * scale, COLORS['line']))
    parts.append('<text x="%.1f" y="%.1f" font-size="18" font-weight="600" fill="%s" text-anchor="middle">goal at origin; green disc = %.0f cm success radius</text>' % (cx, S - 32, COLORS['ok'], 100 * reach['_success_m']))
    parts.append('</svg>')
    top_svg = ''.join(parts)

    W, H = 580, 530
    x0, x1, y0, y1 = 80, W - 20, 50, H - 60
    dmax = 40.0

    def sx(step):
        return x0 + (x1 - x0) * step / reach['horizon']

    def sy(d_cm):
        return y1 - (y1 - y0) * min(d_cm, dmax) / dmax
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart reach-dist">' % (W, H)]
    parts.append(svg_text((x0 + x1) / 2, 26, 'Distance to goal (cm) over the 50-step episode', 22, 700, 'middle'))
    for d in (0, 10, 20, 30, 40):
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s"/>' % (x0, sy(d), x1, sy(d), COLORS['band']))
        parts.append(svg_text(x0 - 10, sy(d) + 6, str(d), 20, 400, 'end', COLORS['muted']))
    for s in (0, 10, 20, 30, 40, 50):
        parts.append(svg_text(sx(s), y1 + 26, str(s), 20, 400, 'middle', COLORS['muted']))
    parts.append(svg_text((x0 + x1) / 2, H - 6, 'control step', 20, 400, 'middle', COLORS['muted']))
    sd = 100 * reach['_success_m']
    parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="2" stroke-dasharray="6 5"/>' % (x0, sy(sd), x1, sy(sd), COLORS['ok']))
    parts.append(svg_text(x1, sy(sd) - 7, 'success below %.0f cm' % sd, 19, 700, 'end', COLORS['ok']))
    parts.append('<defs><clipPath id="distclip"><rect x="%d" y="%d" width="%d" height="%d"/></clipPath></defs>' % (x0, y0, x1 - x0, y1 - y0))
    parts.append('<g clip-path="url(#distclip)">')
    for arm, color, opacity in (('fp32', COLORS['fp32'], 0.3), ('device', COLORS['hailo'], 0.35)):
        for seed in reach['seeds']:
            pts = ' '.join('%.1f,%.1f' % (sx(i), sy(100 * d)) for i, d in enumerate(reach[arm][seed]['dist']))
            parts.append('<polyline class="dist %s" data-seed="%d" fill="none" stroke="%s" stroke-width="1.4" opacity="%.2f" points="%s"/>' % (arm, seed, color, opacity, pts))
    for arm, color in (('fp32', COLORS['fp32']), ('device', COLORS['hailo'])):
        med = []
        for i in range(reach['horizon'] + 1):
            vals = sorted(100 * reach[arm][s]['dist'][i] for s in reach['seeds'])
            med.append(vals[len(vals) // 2])
        pts = ' '.join('%.1f,%.1f' % (sx(i), sy(d)) for i, d in enumerate(med))
        parts.append('<polyline class="median %s" fill="none" stroke="%s" stroke-width="5" points="%s"/>' % (arm, color, pts))
    parts.append('</g>')
    parts.append('<line class="cursor" x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="2" opacity="0"/>' % (sx(50), y0, sx(50), y1, COLORS['ink']))
    parts.append('</svg>')
    dist_svg = ''.join(parts)
    return top_svg, dist_svg


def reach_frames(reach):
    """The rendered stills of one paired start, checked against the traces the reach panel already read."""
    manifest = load_json('reach_frames_manifest')
    seed = manifest['selection']['episode_seed']
    require(seed in reach['seeds'], 'rendered start %d is not among the reach-panel starts' % seed)
    require(manifest['horizon'] == reach['horizon'] and manifest['selection']['starts'] == reach['starts'], 'frames manifest disagrees with the traces')
    require(max(manifest['replay_max_abs_error_m'].values()) <= manifest['replay_tolerance_m'], 'frames were rendered from a replay that departed from the trace')
    success_m = reach['_success_m']
    failing = sorted((rows['dist'][-1], s) for s, rows in reach['device'].items() if rows['dist'][-1] >= success_m)
    require(failing and failing[len(failing) // 2][1] == seed, 'rendered start is not the upper-median failing start of the device arm')
    require(manifest['selection']['failing_starts'] == len(failing), 'failing-start count in the frames manifest differs from the traces')
    steps = manifest['poster_steps']
    frames_dir = ROOT / SOURCES['reach_frames_manifest']
    frames_dir = frames_dir.parent
    cells, files = [], {}
    for arm, label, shown in (('fp32', 'FP32 policy', 'FP32<br>policy'), ('device', 'Hailo-8 artifact', 'Hailo-8<br>artifact')):
        trace_cm = [100 * d for d in reach[arm][seed]['dist']]
        cells.append('<div class="film-row %s"><div class="film-label">%s</div>' % (arm, shown))
        for step in steps:
            name = '%s_step%02d.png' % (arm, step)
            info = manifest['files'][name]
            require(abs(info['distance_cm'] - trace_cm[step]) < 0.05, 'frame %s carries a distance the trace does not' % name)
            data = (frames_dir / name).read_bytes()
            require(hashlib.sha256(data).hexdigest() == info['sha256'], 'frame %s differs from its manifest digest' % name)
            files[name] = info['sha256']
            cells.append('<figure><img src="data:image/png;base64,%s" alt="%s, step %d"><figcaption>step %d &middot; %.1f cm</figcaption></figure>' % (
                base64.b64encode(data).decode('ascii'), label, step, step, trace_cm[step]))
        cells.append('</div>')
    final_cm = {arm: '%.1f' % (100 * reach[arm][seed]['dist'][-1]) for arm in ('fp32', 'device')}
    for arm in ('fp32', 'device'):
        require(abs(float(final_cm[arm]) - manifest['final_distance_cm'][arm]) < 0.05, 'final distance in the frames manifest differs from the trace')
    return {'html': ''.join(cells), 'seed': seed, 'steps': steps, 'final_cm': final_cm,
            'failing': manifest['selection']['failing_starts'], 'files': files}


def reach_json(reach):
    data = {'horizon': reach['horizon'], 'frame_cm': reach['frame_cm'], 'success_cm': 100 * reach['_success_m'],
            'seeds': reach['seeds'], 'fp32': {}, 'device': {}, 'device_success': {}}
    for arm in ('fp32', 'device'):
        for seed in reach['seeds']:
            ep = reach[arm][seed]
            data[arm][str(seed)] = {'xy': [[round(100 * p[0], 2), round(100 * p[1], 2)] for p in ep['points']],
                                    'd': [round(100 * d, 2) for d in ep['dist']]}
    for seed, ok in reach['terminal_success_device'].items():
        data['device_success'][str(seed)] = ok
    return json.dumps(data, separators=(',', ':'))


def pipeline_svg():
    W, H = 1000, 266
    boxes = [
        (0, 'FP32 policy', 'checkpoint', False), (1, 'ONNX export', 'one per policy', False),
        (2, 'Calibration rows', 'which rows? how many? in what order?', True),
        (3, 'Compiler', 'which optimization level ran?', True),
        (4, 'Executable', 'the exact file (hash)', False),
        (5, 'Deployment instance', 'runtime · device · runner · I/O processing', False),
        (6, 'Task outcome', 'paired return and success', False),
    ]
    n = len(boxes)
    gap = 14
    bw = (W - gap * (n - 1)) / n
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" class="chart">' % (W, H)]
    for i, title, sub, omitted in boxes:
        x = i * (bw + gap)
        stroke = COLORS['accent'] if omitted else COLORS['line']
        fill = '#FFF4E6' if omitted else COLORS['band']
        parts.append('<rect x="%.1f" y="40" width="%.1f" height="166" rx="10" fill="%s" stroke="%s" stroke-width="%d"/>' % (x, bw, fill, stroke, 4 if omitted else 2))
        words = title.split(' ')
        for k, w in enumerate(words):
            parts.append(svg_text(x + bw / 2, 78 + 26 * k, w, 23, 700, 'middle'))
        line, lines = '', []
        for w in sub.split(' '):
            if len(line + ' ' + w) > 13:
                lines.append(line.strip())
                line = w
            else:
                line += ' ' + w
        lines.append(line.strip())
        for k, l in enumerate(lines[:4]):
            parts.append(svg_text(x + bw / 2, 134 + 22 * k, l, 18, 400, 'middle', COLORS['hailo'] if omitted else COLORS['muted']))
        if i < n - 1:
            parts.append('<path d="M%.1f 123 l%d 0" stroke="%s" stroke-width="3"/>' % (x + bw + 1, gap - 2, COLORS['muted']))
    parts.append(svg_text(0, 22, 'From checkpoint to outcome; orange boxes are what the original build record did not capture', 20, 600, 'start', COLORS['muted']))
    parts.append(svg_text(W, 250, 'Same checkpoint, same path, same INT8 label can still mean different controllers', 20, 600, 'end', COLORS['hailo']))
    parts.append('</svg>')
    return ''.join(parts)


# ----------------------------------------------------------------------------- html


def build_html():
    family = family_numbers()
    rep = replication_numbers()
    comp = compiler_numbers(family)
    order = row_order_numbers()
    ranges = range_table()
    prox = proxy_numbers(family)
    reach = reach_data(family['success_distance_m'])
    reach['_success_m'] = family['success_distance_m']
    hailo_best, hailo_worst = family['range']['hailo']['best'], family['range']['hailo']['worst']
    hr, er = family['range']['hailo'], family['range']['edgetpu']
    spread_cm = hr['value'] / family['threshold']  # 0.5 return = 1 cm mean goal distance over 50 steps
    rep_cm = rep['mean'] / rep['threshold']
    hailo_success = [a['success'] for a in family['artifacts']['hailo'].values()]
    collapsed = [x for x in hailo_success if x < 0.25]
    require(collapsed and all(x > 0.9 for x in hailo_success if x >= 0.25), 'the claim sentence assumes builds either collapse below 25% or stay above 90%')
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
    font_b64 = base64.b64encode((ROOT / SOURCES['font']).read_bytes()).decode('ascii')
    qr_svg = (ROOT / SOURCES['qr_svg']).read_text().strip()
    qr_size = re.search(r'<svg[^>]*\swidth="(\d+)"[^>]*\sheight="(\d+)"', qr_svg)
    require(qr_size is not None, 'QR svg lacks width/height')
    qr_svg = qr_svg.replace('<svg ', '<svg viewBox="0 0 %s %s" ' % qr_size.groups(), 1)
    qr_meta = load_json('qr_meta')
    qr_page_svg = (ROOT / SOURCES['qr_page_svg']).read_text().strip()
    qr_page_size = re.search(r'<svg[^>]*\swidth="(\d+)"[^>]*\sheight="(\d+)"', qr_page_svg)
    require(qr_page_size is not None, 'project-page QR svg lacks width/height')
    qr_page_svg = qr_page_svg.replace('<svg ', '<svg viewBox="0 0 %s %s" ' % qr_page_size.groups(), 1)
    qr_page_meta = load_json('qr_page_meta')
    frames = reach_frames(reach)
    top_svg, dist_svg = reach_svgs(reach)
    range_rows = ''.join(
        '<tr class="%s"><td>%s</td><td class="mono">[%s, %s]</td><td class="num">%s</td><td class="num">%s</td><td class="num hailo">%s</td><td class="num edgetpu">%s</td></tr>' % (
            'bad' if float(r['hailo']) < 50 else '', esc(r['rule']), r['lo'], r['hi'], r['outside'], r['at_bound'], r['hailo'], r['edgetpu'])
        for r in ranges)
    comp_rows = ''.join('<tr><td>%s</td><td class="num">%s</td><td class="mono">%s</td><td class="tag">%s</td></tr>' % (
        esc(c['label']), num(c['value']), ci(c['lo'], c['hi']), c['status']) for c in comp)

    html = HTML_TEMPLATE
    fill = {
        'FONT_B64': font_b64,
        'LOGO_AFFILIATION_B64': base64.b64encode((ROOT / SOURCES['logo_affiliation']).read_bytes()).decode('ascii'),
        'LOGO_WORKSHOP_B64': base64.b64encode((ROOT / SOURCES['logo_workshop']).read_bytes()).decode('ascii'), 'QR_SVG': qr_svg, 'QR_URL': esc(qr_meta['url']),
        'QR_PAGE_SVG': qr_page_svg, 'QR_PAGE_URL': esc(qr_page_meta['url']),
        'FILMSTRIP_HTML': frames['html'], 'FRAMES_SEED': str(frames['seed']),
        'FRAMES_FP32_CM': frames['final_cm']['fp32'], 'FRAMES_DEVICE_CM': frames['final_cm']['device'],
        'FRAMES_FAILING': str(frames['failing']), 'FRAMES_STEPS': ', '.join(str(k) for k in frames['steps']),
        'PIPELINE_SVG': pipeline_svg(), 'FAMILY_SVG': family_chart(family), 'REPL_SVG': replication_chart(rep),
        'REACH_TOP_SVG': top_svg, 'REACH_DIST_SVG': dist_svg, 'REACH_JSON': reach_json(reach),
        'RANGE_ROWS': range_rows, 'COMP_ROWS': comp_rows,
        'STARTS': '{:,}'.format(family['starts']),
        'HAILO_BEST_SUCCESS': pct(hailo_best['success']), 'HAILO_WORST_SUCCESS': pct(hailo_worst['success']),
        'HAILO_BEST_RULE': hailo_best['label'].lower(), 'HAILO_WORST_RULE': hailo_worst['label'].lower(),
        'HAILO_RANGE': num(hr['value']), 'HAILO_RANGE_CI': ci(hr['lo'], hr['hi']),
        'EDGETPU_RANGE': num(er['value']), 'EDGETPU_RANGE_CI': ci(er['lo'], er['hi']),
        'SPREAD_CM': '%.0f' % spread_cm, 'EDGETPU_CM': '%.0f' % (er['value'] / family['threshold']),
        'CLAIM_BUILDS': words[len(hailo_success)], 'CLAIM_COLLAPSED': words[len(collapsed)].capitalize(), 'HORIZON': str(reach['horizon']), 'THRESHOLD': num(family['threshold'], 1),
        'FP32_MEAN': num(family['fp32_mean_return'], 3),
        'REP_FAVOR': '%d/%d' % (rep['favor_early'], len(rep['policies'])), 'REP_N': str(len(rep['policies'])),
        'REP_MEAN': num(rep['mean']), 'REP_CI': ci(rep['lo'], rep['hi']), 'REP_CM': '%.0f' % rep_cm,
        'REP_P': '%.4f' % rep['p'], 'REP_STARTS': str(rep['starts_per_policy']),
        'REP_SUCCESS_MIDDLE': pct(rep['pooled_success_middle']), 'REP_SUCCESS_EARLY': pct(rep['pooled_success_early']),
        'ORDER_SUCCESS_ORIG': pct(order['success_original']), 'ORDER_SUCCESS_REV': pct(order['success_reverse']),
        'ORDER_GAIN': num(order['gain']), 'ORDER_CI': ci(order['lo'], order['hi']), 'ORDER_STARTS': str(order['starts']),
        'PROX_PAIRS': str(prox['pairs']), 'PROX_MIN': num(prox['gap_min']), 'PROX_MAX': num(prox['gap_max']),
        'PROX_PP': num(prox['pp_max'], 1),
        'REACH_STARTS': str(reach['starts']), 'REACH_FP32_SUCCESS': '%d/%d' % (reach['success_fp32'], reach['starts']),
        'REACH_DEVICE_SUCCESS': '%d/%d' % (reach['success_device'], reach['starts']),
        'REACH_POLICY': reach['policy_seed'], 'REACH_RULE': reach['rule'], 'REACH_LEVEL': reach['level'],
        'REACH_ROWS': reach['rows'], 'REACH_FRAME': '%.0f' % reach['frame_cm'], 'REACH_LEAVE': str(reach['leave_frame']),
        'REACH_RET_FP32': num(reach['mean_return_fp32']), 'REACH_RET_DEVICE': num(reach['mean_return_device']),
        'SUCCESS_CM': '%.0f' % (100 * family['success_distance_m']),
    }
    for key, value in fill.items():
        html = html.replace('{{%s}}' % key, value)
    left = re.findall(r'\{\{[A-Z_]+\}\}', html)
    require(not left, 'unfilled placeholders: ' + ', '.join(sorted(set(left))))
    manifest = {
        'poster': 'paper/odi2026/poster/odi2026_poster.html',
        'page_size_mm': [PAGE_W_MM, PAGE_H_MM],
        'sources': {k: {'path': v, 'sha256': sha256(ROOT / v)} for k, v in SOURCES.items()},
        'qr_url': qr_meta['url'],
        'qr_page_url': qr_page_meta['url'],
        'reach_frames': {'episode_seed': frames['seed'], 'steps': frames['steps'], 'files': frames['files']},
        'numbers': {k: v for k, v in fill.items() if not k.endswith('_SVG') and k not in ('FONT_B64', 'LOGO_AFFILIATION_B64', 'LOGO_WORKSHOP_B64', 'REACH_JSON', 'RANGE_ROWS', 'COMP_ROWS', 'FILMSTRIP_HTML')},
        'reach_panel': {'cell': 'seed%s__%s__level%s_calibset%s' % (reach['policy_seed'], reach['rule'].replace(' ', '_'), reach['level'], reach['rows']),
                        'arms': ['fp32', 'artifact'], 'starts': reach['starts'], 'horizon': reach['horizon']},
    }
    return html, json.dumps(manifest, indent=1, sort_keys=True) + '\n'


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Same Policy, Different Artifacts</title>
<style>
@font-face { font-family: "Inter"; font-weight: 100 900; font-style: normal;
  src: url(data:font/woff2;base64,{{FONT_B64}}) format("woff2"); }
@page { size: 610mm 850mm; margin: 0; }
:root {
  --hailo: #D9480F; --edgetpu: #0B7285; --fp32: #1C4E80; --ink: #14213D; --muted: #5C6B7A;
  --line: #C9D1D9; --band: #F2F5F8; --accent: #F08C00; --ok: #2B8A3E; --paper: #FFFFFF;
  --body: 6.6mm; --small: 5.6mm; --h2: 9.8mm; --h1: 19.5mm;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #E9ECEF; color: var(--ink);
  font-family: "Inter", "Liberation Sans", Arial, sans-serif; font-size: var(--body); line-height: 1.32; }
.poster { width: 610mm; height: 850mm; background: var(--paper); margin: 0 auto; padding: 13mm 14mm 10mm;
  display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: auto auto 1fr auto; column-gap: 11mm; row-gap: 5mm;
  overflow: hidden; position: relative; }
@media print { html, body { background: var(--paper); } .poster { margin: 0; } .controls { display: none !important; } }
@media screen { body { padding: 20px 0; } .poster { box-shadow: 0 10px 40px rgba(0,0,0,.25); } }
header { grid-column: 1 / -1; display: grid; grid-template-columns: 1fr 62mm; column-gap: 10mm; align-items: center;
  border-bottom: 1.4mm solid var(--ink); padding-bottom: 6mm; }
header h1 { font-size: var(--h1); line-height: 1.05; margin: 0 0 4mm; font-weight: 800; letter-spacing: -0.01em; }
header .byline { font-size: 7.4mm; font-weight: 600; }
header .venue { font-size: var(--small); color: var(--muted); margin-top: 2mm; }
header .who { display: flex; justify-content: space-between; align-items: flex-end; gap: 10mm; }
header .logos { display: flex; align-items: center; gap: 10mm; margin-right: 12mm; }
header .logos .lg { height: 11mm; } header .logos .odi { height: 16mm; }
header .qr { justify-self: end; text-align: center; font-size: 5mm; color: var(--muted); }
header .qr svg { width: 48mm; height: 48mm; display: block; margin: 0 auto 2mm; shape-rendering: crispEdges; }
.banner { grid-column: 1 / -1; display: grid; grid-template-columns: 1.35fr 1fr 1fr 1fr; column-gap: 8mm; align-items: stretch; }
.banner .claim { background: var(--ink); color: #fff; border-radius: 4mm; padding: 6mm 7mm; font-size: 7mm; line-height: 1.25; font-weight: 600; }
.banner .claim em { color: #FFD8A8; font-style: normal; }
.stat { border: 0.8mm solid var(--line); border-radius: 4mm; padding: 5mm 7mm; display: flex; flex-direction: column; justify-content: center; }
.stat .big { font-size: 16.5mm; font-weight: 800; line-height: 1; letter-spacing: -0.02em; }
.stat .big.hailo { color: var(--hailo); } .stat .big.fp32 { color: var(--fp32); }
.stat .what { font-size: var(--small); color: var(--muted); margin-top: 2.5mm; line-height: 1.25; }
.col { display: flex; flex-direction: column; gap: 3.5mm; min-width: 0; }
section { break-inside: avoid; }
h2 { font-size: var(--h2); margin: 0 0 2.5mm; font-weight: 800; line-height: 1.1; display: flex; align-items: baseline; gap: 4mm; }
h2 .n { display: inline-block; min-width: 11mm; height: 11mm; border-radius: 50%; background: var(--ink); color: #fff; text-align: center; font-size: 6.8mm; line-height: 11mm; font-weight: 700; }
p, li { margin: 0; }
p + p { margin-top: 2mm; }
ul { margin: 0; padding-left: 7mm; } li + li { margin-top: 1.4mm; }
.tight { font-size: var(--small); color: var(--muted); line-height: 1.3; }
.ranges td:first-child { white-space: nowrap; }
.chart { width: 100%; height: auto; display: block; }
figure { margin: 0; }
figcaption { font-size: var(--small); color: var(--muted); margin-top: 1.5mm; line-height: 1.3; }
b.hailo { color: var(--hailo); } b.edgetpu { color: var(--edgetpu); } b.fp32 { color: var(--fp32); } b.ok { color: var(--ok); }
table { border-collapse: collapse; width: 100%; font-size: var(--small); }
th, td { padding: 1.2mm 2mm; text-align: left; border-bottom: 0.3mm solid var(--line); vertical-align: top; }
th { font-weight: 700; background: var(--band); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.mono { font-variant-numeric: tabular-nums; white-space: nowrap; }
td.hailo { color: var(--hailo); font-weight: 700; } td.edgetpu { color: var(--edgetpu); font-weight: 700; }
tr.bad td { background: #FFF4E6; }
td.tag { color: var(--muted); font-size: 5.2mm; }
.rule { background: var(--band); border-left: 2mm solid var(--ink); padding: 3.5mm 5mm; border-radius: 0 3mm 3mm 0; font-size: var(--body); }
.rule .f { font-variant-numeric: tabular-nums; font-weight: 600; }
.terms { display: grid; grid-template-columns: 1fr 1fr; column-gap: 6mm; row-gap: 0.6mm; font-size: var(--small); color: var(--muted); line-height: 1.3; margin: 1mm 0 2.5mm; }
.terms b { color: var(--ink); margin-right: 1.5mm; }
.rule sub { line-height: 0; }
.rule .verdicts { display: grid; grid-template-columns: 1fr 1fr 0.8fr; column-gap: 4mm; margin: 2.5mm 0; }
.rule .verdicts div { background: #fff; border: 0.5mm solid var(--line); border-radius: 2mm; padding: 1.5mm 3mm; white-space: nowrap; }
.rule .verdicts b { display: block; font-size: var(--small); font-weight: 800; }
.rule .verdicts b.ok { color: #2B8A3E; } .rule .verdicts b.bad { color: var(--hailo); }
.two { display: grid; grid-template-columns: 1fr 1fr; column-gap: 6mm; }
.reach { border: 0.8mm solid var(--line); border-radius: 4mm; padding: 4mm 5mm 3mm; }
.reach .grid { display: grid; grid-template-columns: 1.55fr 1fr; column-gap: 5mm; align-items: start; }
.film-row { display: grid; grid-template-columns: 20mm repeat(3, 1fr); column-gap: 2mm; align-items: center; margin-bottom: 1.5mm; }
.film-label { font-size: 4.8mm; font-weight: 700; line-height: 1.15; }
.film-row.fp32 .film-label { color: var(--fp32); } .film-row.device .film-label { color: var(--hailo); }
.film-row figure { margin: 0; }
.film-row img { width: 100%; display: block; border-radius: 1.5mm; border: 0.7mm solid var(--line); }
.film-row.fp32 img { border-color: var(--fp32); } .film-row.device img { border-color: var(--hailo); }
.film-row figcaption { font-size: 4.4mm; color: var(--muted); margin-top: 0.8mm; text-align: center; line-height: 1.1; }
.film-note { font-size: 4.6mm; color: var(--muted); line-height: 1.25; margin-top: 1mm; }
.legend { display: flex; gap: 8mm; font-size: var(--small); margin: 1mm 0 1.5mm; }
.legend span { white-space: nowrap; }
.legend span::before { content: ""; display: inline-block; width: 9mm; height: 2.2mm; border-radius: 1mm; margin-right: 2.5mm; vertical-align: middle; }
.legend .fp32::before { background: var(--fp32); } .legend .device::before, .legend .hailo::before { background: var(--hailo); } .legend .edgetpu::before { background: var(--edgetpu); }
.controls { display: flex; align-items: center; gap: 4mm; margin-top: 2mm; font-size: var(--small); }
.controls button { font: inherit; font-size: var(--small); padding: 1.2mm 4mm; border-radius: 2mm; border: 0.5mm solid var(--ink); background: #fff; cursor: pointer; }
.controls input[type=range] { flex: 1; }
.controls label { display: inline-flex; align-items: center; gap: 1.5mm; }
.more { display: grid; grid-template-columns: 30mm 1fr; column-gap: 6mm; align-items: center; border: 0.8mm solid var(--line); border-radius: 4mm; padding: 3mm 6mm 3mm 4mm; font-size: var(--small); color: var(--muted); line-height: 1.3; }
.more svg { width: 30mm; height: 30mm; display: block; shape-rendering: crispEdges; }
.more b { color: var(--ink); }
.more .url { font-size: 4.6mm; overflow-wrap: anywhere; }
.take { display: grid; grid-template-columns: 1fr 1fr; column-gap: 7mm; }
.take h3 { font-size: 7.6mm; margin: 0 0 1.5mm; }
.take ul { font-size: var(--small); }
</style>
</head>
<body>
<div class="poster">
<header>
  <div>
    <h1>Same Policy, Different Artifacts:<br>Paired Task Audits for On-Device Neural Control</h1>
    <div class="who"><div>
      <div class="byline">Chanseok Kang &middot; LG Electronics &middot; chanseok.kang@lge.com</div>
      <div class="venue">NeurIPS 2026 Workshop on On-Device Intelligence (ODI) &middot; ICC Sydney, 12 December 2026 &middot; non-archival</div>
    </div><div class="logos"><img class="lg" alt="LG Electronics" src="data:image/svg+xml;base64,{{LOGO_AFFILIATION_B64}}"><img class="odi" alt="ODI workshop" src="data:image/png;base64,{{LOGO_WORKSHOP_B64}}"></div></div>
  </div>
  <div class="qr">{{QR_SVG}}<div>Paper and reviews<br>{{QR_URL}}</div></div>
</header>

<div class="banner">
  <div class="claim">One robot controller, compiled for a small chip {{CLAIM_BUILDS}} ways: same network, same <em>&ldquo;INT8&rdquo;</em> label. {{CLAIM_COLLAPSED}} of the {{CLAIM_BUILDS}} reach the target less than a quarter of the time; only the compiler's example data differed. Qualify each compiled file by <em>paired task outcomes</em>, not by its label.</div>
  <div class="stat"><div class="big hailo">{{HAILO_BEST_SUCCESS}} vs {{HAILO_WORST_SUCCESS}}</div><div class="what">how often a simulated robot arm reaches its target, for two Hailo-8 builds of the <b>same</b> policy from the <b>same</b> {{STARTS}} starts; only the calibration rows differ</div></div>
  <div class="stat"><div class="big hailo">&asymp;{{SPREAD_CM}} cm</div><div class="what">best-to-worst return spread {{HAILO_RANGE}} {{HAILO_RANGE_CI}}, as mean goal distance over the episode (Edge TPU: &asymp;{{EDGETPU_CM}} cm)</div></div>
  <div class="stat"><div class="big fp32">{{REP_FAVOR}}</div><div class="what">independently trained policies in which the same calibration change reproduces the gap; policy-mean {{REP_MEAN}} {{REP_CI}}</div></div>
</div>

<div class="col">
  <section>
    <h2><span class="n">1</span>The build record leaves out what set the controller</h2>
    <p>Post-training quantization fixes 8-bit numerical ranges from a few <b>calibration</b> states. On the audited Hailo path the compiler used its default of 64 rows and reported the count but not which rows; a CPU-only build host silently reduced optimization to level 0. Neither fact was in the record.</p>
    <figure>{{PIPELINE_SVG}}</figure>
  </section>

  <section>
    <h2><span class="n">2</span>The audit: vary only the calibration rows</h2>
    <p class="tight">FetchReach is a simulated robot arm that must bring its gripper within {{SUCCESS_CM}} cm of a red target in {{HORIZON}} steps.</p>
    <div class="terms">
      <div><b>Policy</b> the trained neural controller</div><div><b>Artifact</b> the compiled file that runs on the chip</div>
      <div><b>Calibration rows</b> inputs that set the 8-bit ranges</div><div><b>Paired</b> all artifacts start from the same positions</div>
    </div>
    <div class="two">
      <div><p><b>Fixed:</b> one SAC FetchReach policy, one ONNX export, one toolchain and device path, {{STARTS}} paired reset seeds, and the <b>physical accelerator in every control step</b>: the simulator advances only after the device returns an action.</p></div>
      <div><p><b>Varied:</b> which recorded states calibrate, by eight rules fixed before any outcome was read (even/odd episodes, episode head/tail, phase early/middle/late, fixed random).</p>
      <p><b>Compared:</b> paired return (the whole route; FP32 mean {{FP32_MEAN}}) and terminal success (the endpoint) against FP32 from the same starts. {{THRESHOLD}} return &asymp; 1 cm mean goal distance.</p></div>
    </div>
  </section>

  <section>
    <h2><span class="n">3</span>Same policy, same path, eight controllers</h2>
    <div class="legend"><span class="hailo">Hailo-8 (DFC, level 0)</span><span class="edgetpu">Edge TPU (TFLite)</span></div>
    <figure>{{FAMILY_SVG}}
    <figcaption>Eight artifacts per path, {{STARTS}} starts each; within-path heterogeneity p &lt; 0.001 (Holm) on both paths. On Edge TPU the two worst-return rules keep the highest success rates: return and success diverge, so either alone hides part of the behavior. Each comparison is within one path and does not rank the vendors.</figcaption></figure>
  </section>

  <section class="reach">
    <h2><span class="n">4</span>What a failing artifact does to the reach</h2>
    <div class="legend"><span class="fp32">FP32 policy: {{REACH_FP32_SUCCESS}} starts reach the goal</span><span class="device">Hailo-8 {{REACH_RULE}} artifact: {{REACH_DEVICE_SUCCESS}}</span></div>
    <div class="grid"><div class="film">{{FILMSTRIP_HTML}}<div class="film-note">One start (seed {{FRAMES_SEED}}) replayed from the recorded actions; the red dot is the goal. {{FRAMES_FAILING}} of {{REACH_STARTS}} device starts fail; this is their median.</div></div><div>{{REACH_DIST_SVG}}</div></div>
    <div class="controls"><button id="play" type="button">&#9654; Play</button><input id="step" type="range" min="0" max="50" value="50"><span id="stepLabel">step 50</span><label><input type="checkbox" id="failOnly"> failing starts only</label></div>
    <figcaption>This is a follow-up run with the device in the loop: policy seed {{REACH_POLICY}}, a Hailo-8 level-{{REACH_LEVEL}} build calibrated on all {{REACH_ROWS}} {{REACH_RULE}} rows (calibset_size {{REACH_ROWS}}), and {{REACH_STARTS}} new paired starts. Mean return is {{REACH_RET_FP32}} for FP32 and {{REACH_RET_DEVICE}} on the device. Thin lines are single starts and thick lines are medians. The other numbers on this poster come from the paper's cohorts.</figcaption>
  </section>

  <section class="more">{{QR_PAGE_SVG}}<div><b>Project page</b> with this poster's figures, the reach as an animation and the links to paper and reviews: <span class="url">{{QR_PAGE_URL}}</span></div></section>
</div>

<div class="col">
  <section>
    <h2><span class="n">5</span>It recurs across independently trained policies</h2>
    <figure>{{REPL_SVG}}
    <figcaption>This replication was prospective, with three rules, {{REP_STARTS}} paired starts and {{REP_N}} FetchReach SAC seeds. Its one confirmatory test was the Hailo early-minus-middle contrast. Middle did worse than early in {{REP_FAVOR}} policies (mean contrast &asymp;{{REP_CM}} cm, sign-flip p = {{REP_P}}), and pooled success was {{REP_SUCCESS_MIDDLE}} against {{REP_SUCCESS_EARLY}}.</figcaption></figure>
  </section>

  <section>
    <h2><span class="n">6</span>Forcing the compiler harder does not remove it</h2>
    <table><thead><tr><th>Hailo DFC build of the eight-rule family</th><th class="num">Family range</th><th>95% interval</th><th></th></tr></thead><tbody>{{COMP_ROWS}}</tbody></table>
    <p class="tight">Forcing level 1 changes every artifact's action field, yet the best-to-worst range stays. Neither the level-0 fallback nor AdaRound clamping alone explains the spread. The "locked" row was fixed before any outcome was read; the "informed" rows were designed after the first result.</p>
  </section>

  <section>
    <h2><span class="n">7</span><span>The record needs row count, identity <i>and</i> order</span></h2>
    <p>Supplying the same 256 rows in reverse order changed which 64 rows set the ranges. Terminal success went from <b class="hailo">{{ORDER_SUCCESS_ORIG}}</b> to <b class="hailo">{{ORDER_SUCCESS_REV}}</b> and return rose by {{ORDER_GAIN}} {{ORDER_CI}} on {{ORDER_STARTS}} paired starts. The full-256 build matched an explicit first-64 control on every action and outcome, so the count the toolchain reports identifies none of this.</p>
  </section>

  <section>
    <h2><span class="n">8</span>What the failing artifacts change</h2>
    <table class="ranges"><thead><tr><th>Calibration rule</th><th>Hailo output range</th><th class="num">FP32 outside<br>range (%)</th><th class="num">Hailo actions<br>at bound (%)</th><th class="num">Hailo success</th><th class="num">Edge TPU success</th></tr></thead><tbody>{{RANGE_ROWS}}</tbody></table>
    <p class="tight">We inspected this after the outcomes, on a fixed 800-state early-phase panel. Only the two rules with no early-phase rows calibrate the output (tanh) layer to a restricted range; a quarter of early FP32 outputs then fall outside it and Hailo-8 success collapses, while Edge TPU under the same rules stays near 98%, so the restricted range contributes to the failure without explaining it alone.</p>
  </section>

  <section>
    <h2><span class="n">9</span>Local proxies do not qualify a deployment instance</h2>
    <p>{{PROX_PAIRS}} outcome-blind artifact pairs matched within 10% in mean action-error norm and RMSE still differ by {{PROX_MIN}} to {{PROX_MAX}} in paired return and by up to {{PROX_PP}} points in terminal success. A closed-loop amplification diagnostic (CLAE) ranked alerts better than action magnitude in selected windows but missed its pre-specified criterion on fresh data.</p>
  </section>

  <section>
    <h2><span class="n">10</span>Qualify by paired outcomes under a stated contract</h2>
    <div class="rule">
      <p>Pass only if even the worst plausible return loss is within the tolerance &tau; and even the worst plausible success rate is above the floor &rho;.</p>
      <div class="verdicts">
        <div><b class="ok">pass</b><span>U<sub>R</sub> &le; &tau; and L<sub>S</sub> &ge; &rho;</span></div>
        <div><b class="bad">fail</b><span>L<sub>R</sub> &gt; &tau; or U<sub>S</sub> &lt; &rho;</span></div>
        <div><b>indeterminate</b><span>otherwise</span></div>
      </div>
      <p class="tight">[L<sub>R</sub>, U<sub>R</sub>] and [L<sub>S</sub>, U<sub>S</sub>]: interval bounds on return loss and on success. Families need a disjoint start block or simultaneous bounds before shipping.</p>
    </div>
    <p class="tight" style="margin-top:2.5mm"><b>Record per deployment instance:</b> <b>source</b> (policy, ONNX, script hashes) &middot; <b>calibration</b> (pool, rule, seed, order hashes; supplied, reported and inferred counts) &middot; <b>build</b> (compiler, flags, requested and effective level, host, executable hash) &middot; <b>execution</b> (runtime, device, runner, I/O processing, action-dump hash) &middot; <b>audit</b> (task version, seeds, horizon, endpoint) &middot; <b>decision</b> (tolerance, floor, interval, evidence status).</p>
  </section>

  <section class="take">
    <div><h3>Takeaways</h3><ul>
      <li>Two executables can share checkpoint, path and INT8 label and implement different controllers.</li>
      <li>Calibration rows are provenance: count, identity and order all changed outcomes.</li>
      <li>Fixed-state error matched; task outcomes did not. Audit the complete task, paired, on the device.</li>
    </ul></div>
    <div><h3>Limits</h3><ul>
      <li>This shows that it can happen, not how often: three tasks (FetchReach, FetchPush, Ant), eight policy seeds, two accelerators.</li>
      <li>No GPU-host builds, real-time deadlines, physical robots or foundation-model controllers.</li>
      <li>The qualification rule is illustrated retrospectively, not validated end to end.</li>
    </ul></div>
  </section>
</div>

</div>
<script id="reach-data" type="application/json">{{REACH_JSON}}</script>
<script>
(function () {
  var poster = document.querySelector('.poster');
  function fit() {
    if (window.matchMedia && window.matchMedia('print').matches) { poster.style.transform = ''; document.body.style.height = ''; return; }
    var s = Math.min(1, (window.innerWidth - 24) / poster.offsetWidth);
    poster.style.transformOrigin = 'top left';
    poster.style.transform = 'scale(' + s + ')';
    poster.style.marginLeft = Math.max(0, (window.innerWidth - poster.offsetWidth * s) / 2) + 'px';
    document.body.style.height = (poster.offsetHeight * s + 40) + 'px';
  }
  window.addEventListener('resize', fit); window.addEventListener('beforeprint', function () { poster.style.transform = ''; });
  window.addEventListener('afterprint', fit); fit();
})();
(function () {
  var data = JSON.parse(document.getElementById('reach-data').textContent);
  var top = document.querySelector('.reach-top'), dist = document.querySelector('.reach-dist');
  if (!top || !dist) return;
  var frame = data.frame_cm, S = top.viewBox.baseVal.width, scale = (S / 2 - 52) / frame, cx = S / 2;
  var W = dist.viewBox.baseVal.width, H = dist.viewBox.baseVal.height, x0 = 80, x1 = W - 20, y0 = 50, y1 = H - 60, dmax = 40;
  function tx(v) { return cx + v * scale; } function ty(v) { return cx - v * scale; }
  function sx(i) { return x0 + (x1 - x0) * i / data.horizon; } function sy(d) { return y1 - (y1 - y0) * Math.min(d, dmax) / dmax; }
  var paths = {}, heads = {}, dists = {};
  top.querySelectorAll('polyline.path').forEach(function (el) { paths[el.classList[1] + ':' + el.dataset.seed] = el; });
  top.querySelectorAll('circle.head').forEach(function (el) { heads[el.classList[1] + ':' + el.dataset.seed] = el; });
  dist.querySelectorAll('polyline.dist').forEach(function (el) { dists[el.classList[1] + ':' + el.dataset.seed] = el; });
  var cursor = dist.querySelector('.cursor');
  var slider = document.getElementById('step'), label = document.getElementById('stepLabel'), play = document.getElementById('play'), failOnly = document.getElementById('failOnly');
  function render(k) {
    ['fp32', 'device'].forEach(function (arm) {
      data.seeds.forEach(function (seed) {
        var ep = data[arm][seed], key = arm + ':' + seed, hide = failOnly.checked && data.device_success[seed];
        var pts = [];
        for (var i = 0; i <= k; i++) pts.push(tx(ep.xy[i][0]).toFixed(1) + ',' + ty(ep.xy[i][1]).toFixed(1));
        paths[key].setAttribute('points', pts.join(' ')); paths[key].style.display = hide ? 'none' : '';
        heads[key].setAttribute('cx', tx(ep.xy[k][0])); heads[key].setAttribute('cy', ty(ep.xy[k][1])); heads[key].style.display = hide ? 'none' : '';
        var dp = [];
        for (var j = 0; j <= k; j++) dp.push(sx(j).toFixed(1) + ',' + sy(ep.d[j]).toFixed(1));
        dists[key].setAttribute('points', dp.join(' ')); dists[key].style.display = hide ? 'none' : '';
      });
    });
    cursor.setAttribute('x1', sx(k)); cursor.setAttribute('x2', sx(k)); cursor.style.opacity = k < data.horizon ? 1 : 0;
    label.textContent = 'step ' + k;
  }
  var timer = null;
  function stop() { if (timer) { clearInterval(timer); timer = null; } play.innerHTML = '&#9654; Play'; }
  play.addEventListener('click', function () {
    if (timer) { stop(); return; }
    var k = +slider.value >= data.horizon ? 0 : +slider.value;
    play.textContent = 'Pause';
    timer = setInterval(function () { k += 1; slider.value = k; render(k); if (k >= data.horizon) stop(); }, 140);
  });
  slider.addEventListener('input', function () { stop(); render(+slider.value); });
  failOnly.addEventListener('change', function () { render(+slider.value); });
})();
</script>
</body>
</html>
'''


# ----------------------------------------------------------------------------- pdf


def find_chromium():
    env = os.environ.get('ODI_POSTER_CHROMIUM')
    if env:
        return env
    for pattern in ('~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell',
                    '~/.cache/ms-playwright/chromium-*/chrome-linux/chrome'):
        found = sorted(glob.glob(os.path.expanduser(pattern)))
        if found:
            return found[-1]
    raise SystemExit('no headless Chromium found; set ODI_POSTER_CHROMIUM')


def render_pdf():
    chromium = find_chromium()
    cmd = [chromium, '--headless', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
           '--run-all-compositor-stages-before-draw', '--virtual-time-budget=4000',
           '--print-to-pdf=%s' % PDF_PATH, HTML_PATH.as_uri()]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = subprocess.run(['pdfinfo', str(PDF_PATH)], capture_output=True, text=True, check=True).stdout
    pages = int(re.search(r'Pages:\s+(\d+)', info).group(1))
    size = re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', info)
    w_mm, h_mm = float(size.group(1)) * 25.4 / 72, float(size.group(2)) * 25.4 / 72
    require(pages == 1, 'poster overflowed to %d pages; shorten the content' % pages)
    require(abs(w_mm - PAGE_W_MM) < 1 and abs(h_mm - PAGE_H_MM) < 1, 'PDF page is %.1f x %.1f mm' % (w_mm, h_mm))
    print('pdf: %s (%d page, %.0f x %.0f mm)' % (PDF_PATH.relative_to(ROOT), pages, w_mm, h_mm))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='fail if the committed poster differs from a rebuild')
    parser.add_argument('--pdf', action='store_true', help='also render the print PDF with headless Chromium')
    args = parser.parse_args()
    html, manifest = build_html()
    if args.check:
        require(HTML_PATH.exists() and MANIFEST_PATH.exists(), 'poster not built yet')
        require(HTML_PATH.read_text() == html, 'committed poster HTML differs from a rebuild')
        require(MANIFEST_PATH.read_text() == manifest, 'committed poster manifest differs from a rebuild')
        print('poster check passed')
        sys.exit(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html)
    MANIFEST_PATH.write_text(manifest)
    print('wrote %s (%.1f MB) and %s' % (HTML_PATH.relative_to(ROOT), len(html.encode()) / 1e6, MANIFEST_PATH.relative_to(ROOT)))
    if args.pdf:
        render_pdf()
