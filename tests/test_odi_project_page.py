"""The ODI project page is generated from the poster record and must match a rebuild."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('build_odi_project_page', ROOT / 'scripts/build_odi_project_page.py')
page = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(page)


def test_committed_page_matches_a_rebuild():
    texts, binaries = page.build()
    for rel, content in texts.items():
        assert (page.OUT_DIR / rel).read_text() == content, rel
    for rel, source in binaries.items():
        assert (page.OUT_DIR / rel).read_bytes() == Path(source).read_bytes(), rel
    recorded = json.loads(texts['page_manifest.json'])
    assert recorded['files'] == sorted(list(set(texts) - {'page_manifest.json'}) + list(binaries))
    for rel, info in recorded['binaries'].items():
        assert hashlib.sha256((page.OUT_DIR / rel).read_bytes()).hexdigest() == info['sha256'], rel


def test_every_poster_number_appears_in_both_languages():
    numbers = json.loads(page.POSTER_MANIFEST.read_text())['numbers']
    texts = [(page.OUT_DIR / name).read_text() for name in ('index.qmd', 'index.ko.qmd')]
    # CLAIM_* are the banner's count words; tests/test_odi_poster_build.py recomputes them from the episode table
    skipped = {'QR_URL', 'QR_PAGE_URL', 'HAILO_BEST_RULE', 'HAILO_WORST_RULE', 'FRAMES_STEPS', 'CLAIM_BUILDS', 'CLAIM_COLLAPSED'}
    for key, value in numbers.items():
        if key in skipped:
            continue
        for text in texts:
            assert str(value) in text, (key, value)
    for text in texts:
        assert numbers['QR_URL'] in text
        assert not re.findall(r'\{\{[A-Z_]+\}\}', text)


def test_page_qr_and_location_agree():
    meta = json.loads(page.QR_PAGE_META.read_text())
    poster_manifest = json.loads(page.POSTER_MANIFEST.read_text())
    assert meta['url'] == page.PAGE_URL == poster_manifest['numbers']['QR_PAGE_URL'] == poster_manifest['qr_page_url']
    assert page.PAGE_URL == page.SITE_URL + 'projects/' + page.PAGE_DIR_NAME + '/'
    for name in ('index.qmd', 'index.ko.qmd'):
        head = (page.OUT_DIR / name).read_text().split('---')[1]
        assert 'page-layout: full' in head and 'assets/reach_interactive.html' in head


def test_interactive_page_carries_the_reach_traces_and_script():
    html = (page.OUT_DIR / 'assets/reach_interactive.html').read_text()
    data = json.loads(re.search(r'<script id="reach-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert len(data['seeds']) == 128 and data['horizon'] == 50
    assert all(len(data['fp32'][str(s)]['d']) == 51 for s in data['seeds'])
    assert "document.getElementById('reach-data')" in html and 'id="play"' in html
