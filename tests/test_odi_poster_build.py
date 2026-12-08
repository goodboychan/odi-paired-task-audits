"""The ODI poster is generated from committed audit outputs and must match a rebuild.

The success figures on the poster are recomputed here from the per-episode arms,
not read from the condition summary the builder uses.
"""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('build_odi_poster', ROOT / 'scripts/build_odi_poster.py')
poster = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(poster)


def test_committed_poster_matches_a_rebuild():
    html, manifest = poster.build_html()
    assert poster.HTML_PATH.read_text() == html
    assert poster.MANIFEST_PATH.read_text() == manifest
    recorded = json.loads(manifest)['sources']
    for key, path in poster.SOURCES.items():
        assert recorded[key]['sha256'] == poster.sha256(ROOT / path)


def test_hailo_success_figures_recompute_from_the_episode_table():
    counts, totals = {}, {}
    with open(ROOT / 'docs/iclr27/E21/2026-08-03_results/e21_fetchreach_artifact_family_episode_table.csv', newline='') as handle:
        for row in csv.DictReader(handle):
            totals[row['condition']] = totals.get(row['condition'], 0) + 1
            counts[row['condition']] = counts.get(row['condition'], 0) + (row['terminal_success'] == 'True')
    assert totals['e20_hailo_even_episodes'] == totals['e20_hailo_phase_middle'] == 1024
    best = 100.0 * counts['e20_hailo_even_episodes'] / 1024
    worst = 100.0 * counts['e20_hailo_phase_middle'] / 1024
    html = poster.HTML_PATH.read_text()
    assert '%.1f%% vs %.1f%%' % (best, worst) in html


def test_reach_panel_success_counts_recompute_from_the_traces():
    success_m = json.loads((ROOT / 'configs/iclr27_e21_fetchreach_artifact_family_v1.json').read_text())['environment']['success_distance_m']
    final = {}
    for arm, index in (('fp32', 0), ('device', 1)):
        with open(ROOT / ('data/iclr27/action_timing_intervention_v1/cohort_v2/%d/trace.jsonl' % index)) as handle:
            for line in handle:
                r = json.loads(line)
                if r['step'] == 49:
                    final.setdefault(arm, {})[r['episode_seed']] = r['distance']
    assert set(final['fp32']) == set(final['device']) and len(final['fp32']) == 128
    html = poster.HTML_PATH.read_text()
    for arm in ('fp32', 'device'):
        reached = sum(d < success_m for d in final[arm].values())
        assert '%d/128' % reached in html


def test_reach_frames_show_the_median_failing_start_and_match_their_digests():
    """The rendered start is recomputed from the device trace; every embedded still matches the frames manifest."""
    import hashlib
    frames_dir = ROOT / 'paper/odi2026/poster/assets/reach_frames'
    manifest = json.loads((frames_dir / 'reach_frames_manifest.json').read_text())
    success_m = json.loads((ROOT / 'configs/iclr27_e21_fetchreach_artifact_family_v1.json').read_text())['environment']['success_distance_m']
    assert manifest['environment'] == json.loads((ROOT / 'configs/iclr27_e21_fetchreach_artifact_family_v1.json').read_text())['environment']['id']
    final = {}
    with open(ROOT / 'data/iclr27/action_timing_intervention_v1/cohort_v2/1/trace.jsonl') as handle:
        for line in handle:
            r = json.loads(line)
            if r['step'] == 49:
                final[r['episode_seed']] = r['distance']
    failing = sorted((d, s) for s, d in final.items() if d >= success_m)
    assert manifest['selection']['episode_seed'] == failing[len(failing) // 2][1]
    assert manifest['selection']['failing_starts'] == len(failing) and manifest['selection']['starts'] == len(final)
    assert max(manifest['replay_max_abs_error_m'].values()) <= manifest['replay_tolerance_m']
    html = poster.HTML_PATH.read_text()
    poster_manifest = json.loads(poster.MANIFEST_PATH.read_text())
    for name, info in manifest['files'].items():
        data = (frames_dir / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info['sha256'], name
        if name.endswith('.png') and name != 'filmstrip.png':
            assert poster_manifest['reach_frames']['files'][name] == info['sha256']
            import base64
            assert base64.b64encode(data).decode('ascii')[:64] in html, name


def test_plain_language_claim_recomputes_from_the_episode_table():
    """The banner says how many Hailo builds collapse; count them from the per-episode arms."""
    counts, totals = {}, {}
    with open(ROOT / 'docs/iclr27/E21/2026-08-03_results/e21_fetchreach_artifact_family_episode_table.csv', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['condition'].startswith('e20_hailo_'):
                totals[row['condition']] = totals.get(row['condition'], 0) + 1
                counts[row['condition']] = counts.get(row['condition'], 0) + (row['terminal_success'] == 'True')
    rates = [counts[c] / totals[c] for c in totals]
    collapsed = [r for r in rates if r < 0.25]
    assert len(rates) == len(poster.RULES) and all(r > 0.9 for r in rates if r >= 0.25)
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
    html = poster.HTML_PATH.read_text()
    assert '%s of the %s reach the target less than a quarter of the time' % (
        words[len(collapsed)].capitalize(), words[len(rates)]) in html
    assert 'compiled for a small chip %s ways' % words[len(rates)] in html
