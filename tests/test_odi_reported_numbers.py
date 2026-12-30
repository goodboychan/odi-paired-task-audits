"""Numbers on the poster and the project page, recomputed from the per-episode records."""
import csv
import hashlib
import json
from pathlib import Path
import re

from scripts.build_odi_headline_provenance import OUTPUT_JSON, build_manifest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'paper/odi2026/project_page'
MANIFEST = json.loads((PAGE / 'page_manifest.json').read_text())
NUMBERS = MANIFEST['numbers']
EPISODES = ROOT / 'docs/iclr27/E21/2026-08-03_results/e21_fetchreach_artifact_family_episode_table.csv'
SUCCESS_M = json.loads((ROOT / 'configs/iclr27_e21_fetchreach_artifact_family_v1.json').read_text())['environment']['success_distance_m']


def hailo_success():
    counts, totals = {}, {}
    with open(EPISODES, newline='') as handle:
        for row in csv.DictReader(handle):
            if row['condition'].startswith('e20_hailo_'):
                rule = row['condition'][len('e20_hailo_'):]
                totals[rule] = totals.get(rule, 0) + 1
                counts[rule] = counts.get(rule, 0) + (row['terminal_success'] == 'True')
    assert set(totals.values()) == {1024}
    return {rule: counts[rule] / totals[rule] for rule in totals}


def final_distances(index):
    with open(ROOT / ('data/iclr27/action_timing_intervention_v1/cohort_v2/%d/trace.jsonl' % index)) as handle:
        rows = [json.loads(line) for line in handle]
    return {r['episode_seed']: r['distance'] for r in rows if r['step'] == 49}


def test_headline_provenance_record_recomputes():
    assert json.loads(OUTPUT_JSON.read_text()) == build_manifest()


def test_hailo_success_and_the_count_of_collapsed_builds():
    success = hailo_success()
    assert '%.1f%%' % (100 * success['even_episodes']) == NUMBERS['HAILO_BEST_SUCCESS']
    assert '%.1f%%' % (100 * success['phase_middle']) == NUMBERS['HAILO_WORST_SUCCESS']
    collapsed = [s for s in success.values() if s < 0.25]
    assert (len(success), len(collapsed)) == (8, 2)
    assert (NUMBERS['CLAIM_BUILDS'], NUMBERS['CLAIM_COLLAPSED']) == ('eight', 'Two')
    assert all(s > 0.9 for s in success.values() if s >= 0.25)


def test_reach_success_counts_and_the_displayed_start():
    fp32, device = final_distances(0), final_distances(1)
    assert set(fp32) == set(device) and len(fp32) == 128
    assert '%d/128' % sum(d < SUCCESS_M for d in fp32.values()) == NUMBERS['REACH_FP32_SUCCESS']
    assert '%d/128' % sum(d < SUCCESS_M for d in device.values()) == NUMBERS['REACH_DEVICE_SUCCESS']
    failing = sorted((d, seed) for seed, d in device.items() if d >= SUCCESS_M)
    assert str(len(failing)) == NUMBERS['FRAMES_FAILING']
    assert str(failing[len(failing) // 2][1]) == NUMBERS['FRAMES_SEED']


def test_edge_tpu_middle_and_late_builds_are_different_artifacts():
    audit = json.loads((ROOT / 'docs/odi2026/2026-08-13_edgetpu_phase_middle_late_audit.json').read_text())
    for key in ('artifact_sha256', 'action_array_sha256'):
        assert audit['phase_middle'][key] != audit['phase_late'][key]
    assert audit['comparison']['different_state_count'] == 492


def test_page_carries_every_recorded_number_in_both_languages():
    skipped = {'HAILO_BEST_RULE', 'HAILO_WORST_RULE', 'FRAMES_STEPS', 'CLAIM_BUILDS', 'CLAIM_COLLAPSED', 'QR_PAGE_URL'}
    for name in ('index.qmd', 'index.ko.qmd'):
        text = (PAGE / name).read_text()
        for key, value in NUMBERS.items():
            assert key in skipped or str(value) in text, (name, key, value)
        assert not re.findall(r'\{\{[A-Z_]+\}\}', text)


def test_page_files_are_complete():
    present = {str(p.relative_to(PAGE)) for p in PAGE.rglob('*') if p.is_file()} - {'page_manifest.json'}
    assert present == set(MANIFEST['files'])
    for name, info in MANIFEST['binaries'].items():
        assert hashlib.sha256((PAGE / name).read_bytes()).hexdigest() == info['sha256'], name
