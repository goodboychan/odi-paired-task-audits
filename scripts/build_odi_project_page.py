"""Build the ODI 2026 project page (Quarto, English and Korean) from the committed poster record.

Every number on the page is read from `paper/odi2026/poster/poster_manifest.json`, the poster
builder's record of what it read from the audit outputs; the builder recomputes that record
and halts if the committed one differs. The figures are the poster's own SVG charts, the
rendered reach frames (`paper/odi2026/poster/assets/reach_frames/`) and the paper's
qualification-contract figure; the interactive reach panel is the poster's, as its own page.

    python scripts/build_odi_project_page.py                 # write paper/odi2026/project_page/
    python scripts/build_odi_project_page.py --check         # guard: committed files match a rebuild
    python scripts/build_odi_project_page.py --copy-to DIR   # also install the page (and the poster PDF) into a Quarto projects folder
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'paper/odi2026/project_page'
POSTER_MANIFEST = ROOT / 'paper/odi2026/poster/poster_manifest.json'
POSTER_PDF = ROOT / 'paper/odi2026/poster/odi2026_poster.pdf'
QR_PAGE_META = ROOT / 'paper/odi2026/poster/assets/qr_page.json'
FRAMES_DIR = ROOT / 'paper/odi2026/poster/assets/reach_frames'
CONTRACT_FIGURE = ROOT / 'paper/odi2026/figures/figure_odi_qualification_contract.svg'
PAGE_DIR_NAME = 'paired-task-audits-on-device'
SITE_URL = 'https://kcsgoodboy.github.io/'
PAGE_URL = SITE_URL + 'projects/' + PAGE_DIR_NAME + '/'

SPEC = importlib.util.spec_from_file_location('build_odi_poster', ROOT / 'scripts/build_odi_poster.py')
poster = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(poster)


def require(condition, message):
    if not condition:
        raise SystemExit('build_odi_project_page: ' + message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def standalone(svg):
    """A poster chart as its own file: it names its font stack instead of inheriting the page's."""
    return svg.replace('<svg ', '<svg font-family="Inter, Liberation Sans, Arial, sans-serif" ', 1) + '\n'


def reach_page(reach, top_svg, dist_svg, numbers):
    """The poster's reach panel with its play control, as a page the project page embeds in an iframe."""
    js = re.search(r"(\(function \(\) \{\n  var data = JSON\.parse\(document\.getElementById\('reach-data'\)\.textContent\);.*?\n\}\)\(\);)",
                   poster.HTML_TEMPLATE, re.S)
    require(js is not None, 'reach-panel script not found in the poster template')
    c = poster.COLORS
    return '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reach panel: FP32 policy versus a failing Hailo-8 artifact</title>
<style>
:root { --fp32: %(fp32)s; --hailo: %(hailo)s; --ink: %(ink)s; --muted: %(muted)s; --line: %(line)s; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #fff; color: var(--ink); font-family: Inter, "Liberation Sans", Arial, sans-serif; font-size: 14px; }
.panel { padding: 4px 2px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 0 0 6px; }
.legend span { white-space: nowrap; }
.legend span::before { content: ""; display: inline-block; width: 22px; height: 6px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
.legend .fp32::before { background: var(--fp32); } .legend .device::before { background: var(--hailo); }
.grid { display: grid; grid-template-columns: 0.93fr 1fr; column-gap: 10px; align-items: start; }
@media (max-width: 560px) { .grid { grid-template-columns: 1fr; row-gap: 10px; } .controls { flex-wrap: wrap; } .legend span { white-space: normal; } }
.chart { width: 100%%; height: auto; display: block; }
.controls { display: flex; align-items: center; gap: 10px; margin-top: 6px; }
.controls button { font: inherit; padding: 3px 10px; border-radius: 5px; border: 1px solid var(--ink); background: #fff; cursor: pointer; }
.controls input[type=range] { flex: 1; }
.controls label { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.note { color: var(--muted); font-size: 12px; margin-top: 6px; }
</style>
</head>
<body>
<div class="panel">
<div class="legend"><span class="fp32">FP32 policy: %(fp)s starts reach the goal</span><span class="device">Hailo-8 %(rule)s artifact: %(dev)s</span></div>
<div class="grid"><div>%(top)s</div><div>%(dist)s</div></div>
<div class="controls"><button id="play" type="button">&#9654; Play</button><input id="step" type="range" min="0" max="%(horizon)d" value="%(horizon)d"><span id="stepLabel">step %(horizon)d</span><label><input type="checkbox" id="failOnly"> failing starts only</label></div>
<div class="note">Device-in-the-loop traces of the follow-up run: %(starts)s paired starts, FP32 arm and device arm from identical reset states. Thin lines are single starts, thick lines medians.</div>
</div>
<script id="reach-data" type="application/json">%(json)s</script>
<script>
%(js)s
</script>
</body>
</html>
''' % {'fp32': c['fp32'], 'hailo': c['hailo'], 'ink': c['ink'], 'muted': c['muted'], 'line': c['line'],
       'fp': numbers['REACH_FP32_SUCCESS'], 'dev': numbers['REACH_DEVICE_SUCCESS'], 'rule': numbers['REACH_RULE'],
       'top': top_svg, 'dist': dist_svg, 'horizon': reach['horizon'], 'starts': numbers['REACH_STARTS'],
       'json': poster.reach_json(reach), 'js': js.group(1)}


def compiler_table(comp, header):
    rows = ['| %s |' % ' | '.join(header), '|---|---:|---|---|']
    for c in comp:
        rows.append('| %s | %s | %s | %s |' % (c['label'], poster.num(c['value']), poster.ci(c['lo'], c['hi']), c['status']))
    return '\n'.join(rows)


def range_table(ranges, header):
    rows = ['| %s |' % ' | '.join(header), '|---|---|---:|---:|---:|---:|']
    for r in ranges:
        bad = float(r['hailo']) < 50
        cell = (lambda s: '**%s**' % s) if bad else (lambda s: s)
        rows.append('| %s | [%s, %s] | %s | %s | %s | %s |' % (cell(r['rule']), r['lo'], r['hi'], r['outside'], r['at_bound'], cell(r['hailo']), r['edgetpu']))
    return '\n'.join(rows)


def build():
    """Return (text files {relative path: content}, binary files {relative path: source path})."""
    _, manifest_json = poster.build_html()
    fresh = json.loads(manifest_json)
    committed = json.loads(POSTER_MANIFEST.read_text())
    require(fresh['numbers'] == committed['numbers'], 'committed poster manifest numbers differ from a recomputation; rebuild the poster first')
    numbers = dict(committed['numbers'])
    qr_meta = json.loads(QR_PAGE_META.read_text())
    require(qr_meta['url'] == PAGE_URL, 'qr_page.json encodes %s, the page is at %s' % (qr_meta['url'], PAGE_URL))
    require(numbers.get('QR_PAGE_URL') == PAGE_URL, 'poster manifest carries a different page URL; rebuild the poster')
    frames = json.loads((FRAMES_DIR / 'reach_frames_manifest.json').read_text())
    require(str(frames['selection']['episode_seed']) == numbers['FRAMES_SEED'], 'frames manifest and poster manifest name different starts')

    family = poster.family_numbers()
    rep = poster.replication_numbers()
    comp = poster.compiler_numbers(family)
    ranges = poster.range_table()
    reach = poster.reach_data(family['success_distance_m'])
    reach['_success_m'] = family['success_distance_m']
    top_svg, dist_svg = poster.reach_svgs(reach)

    texts = {
        'assets/pipeline.svg': standalone(poster.pipeline_svg()),
        'assets/family.svg': standalone(poster.family_chart(family)),
        'assets/replication.svg': standalone(poster.replication_chart(rep)),
        'assets/reach_top.svg': standalone(top_svg),
        'assets/reach_dist.svg': standalone(dist_svg),
        'assets/figure_odi_qualification_contract.svg': CONTRACT_FIGURE.read_text(),
        'assets/reach_interactive.html': reach_page(reach, top_svg, dist_svg, numbers),
    }
    binaries = {
        'assets/filmstrip.png': FRAMES_DIR / 'filmstrip.png',
        'assets/reach_fp32_vs_artifact.gif': FRAMES_DIR / 'reach_fp32_vs_artifact.gif',
    }
    for rel, source in binaries.items():
        require(sha256(source) == frames['files'][source.name]['sha256'], '%s differs from the frames manifest' % source.name)
    fill = dict(numbers)
    fill.update({
        'PAGE_URL': PAGE_URL, 'OPENREVIEW_URL': numbers['QR_URL'],
        'GIF_FPS': str(frames['gif']['fps']),
        'COMP_TABLE_EN': compiler_table(comp, ('Hailo DFC build of the eight-rule family', 'Family range', '95% interval', 'Status')),
        'COMP_TABLE_KO': compiler_table(comp, ('8개 규칙 family의 Hailo DFC 빌드', 'Family range', '95% 구간', '구분')),
        'RANGE_TABLE_EN': range_table(ranges, ('Calibration rule', 'Hailo output range', 'FP32 outside (%)', 'At bound (%)', 'Hailo success', 'Edge TPU success')),
        'RANGE_TABLE_KO': range_table(ranges, ('Calibration 규칙', 'Hailo 출력 범위', 'FP32 범위 밖 (%)', '경계값 (%)', 'Hailo 성공률', 'Edge TPU 성공률')),
    })
    for name, template in (('index.qmd', PAGE_EN), ('index.ko.qmd', PAGE_KO)):
        text = template
        for key, value in fill.items():
            text = text.replace('{{%s}}' % key, str(value))
        left = re.findall(r'\{\{[A-Z_]+\}\}', text)
        require(not left, '%s: unfilled placeholders: %s' % (name, ', '.join(sorted(set(left)))))
        texts[name] = text
    manifest = {
        'page_dir': PAGE_DIR_NAME, 'url': PAGE_URL,
        'sources': {
            'poster_manifest': {'path': str(POSTER_MANIFEST.relative_to(ROOT)), 'sha256': sha256(POSTER_MANIFEST)},
            'poster_builder': {'path': 'scripts/build_odi_poster.py', 'sha256': sha256(ROOT / 'scripts/build_odi_poster.py')},
            'qr_page_meta': {'path': str(QR_PAGE_META.relative_to(ROOT)), 'sha256': sha256(QR_PAGE_META)},
            'reach_frames_manifest': {'path': str((FRAMES_DIR / 'reach_frames_manifest.json').relative_to(ROOT)), 'sha256': sha256(FRAMES_DIR / 'reach_frames_manifest.json')},
            'contract_figure': {'path': str(CONTRACT_FIGURE.relative_to(ROOT)), 'sha256': sha256(CONTRACT_FIGURE)},
        },
        'numbers': numbers,
        'binaries': {rel: {'source': str(src.relative_to(ROOT)), 'sha256': sha256(src)} for rel, src in binaries.items()},
        'files': sorted(list(texts) + list(binaries)),
    }
    texts['page_manifest.json'] = json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + '\n'
    return texts, binaries


PAGE_EN = r'''---
pagetitle: "Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control"
description: "Project page for a NeurIPS 2026 ODI workshop paper: an INT8 label does not name one controller, so compiled artifacts are qualified by paired task outcomes on physical Edge TPU and Hailo-8 accelerators."
lang: en
page-layout: full
toc: false
comments: false
resources:
  - assets/reach_interactive.html
---

::: {.paper-project}

```{=html}
<style>
.paper-project .paper-result-card { min-width: 0; }
.paper-project .odi-table { overflow-x: auto; }
.paper-project .odi-table table { font-size: 0.92em; margin-bottom: 0.6rem; }
@media (min-width: 761px) { .paper-project .odi-results { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
```

::: {.paper-hero}
<div class="paper-title">Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control</div>

::: {.paper-venue}
NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints (ODI) &middot; Poster &middot; ICC Sydney, 12 December 2026
:::

<div class="paper-authors">
  <a class="paper-author" href="../../about.html">Chanseok Kang</a>
</div>

::: {.paper-affiliation}
LG Electronics
:::

<div class="paper-links">
  <a class="paper-button" href="{{OPENREVIEW_URL}}"><i class="fas fa-file-alt"></i> Paper and reviews (OpenReview)</a>
  <a class="paper-button" href="assets/odi2026_poster.pdf"><i class="fas fa-image"></i> Poster (PDF, 61 &times; 85 cm)</a>
  <span class="paper-button"><i class="fas fa-code"></i> Code and records: later release</span>
</div>
:::

## TL;DR

::: {.paper-tldr}
An "INT8" label does not name one controller. With the same policy, the same Hailo-8 toolchain path and the same {{STARTS}} paired starts, changing only which recorded states set the quantizer ranges gives **{{HAILO_BEST_SUCCESS}} versus {{HAILO_WORST_SUCCESS}}** terminal success. A compiled artifact should be qualified by **paired task outcomes for its exact deployment instance**, not by its checkpoint, its precision label or a local error statistic.
:::

::: {.paper-teaser}
::: {.paper-figure .paper-figure-main}
![The same start, replayed from the recorded actions: the FP32 policy (left) reaches the goal, the Hailo-8 artifact calibrated on {{REACH_RULE}} rows (right) drifts away from it.](assets/reach_fp32_vs_artifact.gif){.paper-image}

::: {.paper-media-caption}
One of the {{REACH_STARTS}} paired starts of the device-in-the-loop follow-up run (episode seed {{FRAMES_SEED}}), replayed in MuJoCo from the recorded reset state and the recorded actions of each arm; the replay reproduces every recorded gripper position exactly. The red dot is the goal. Final distance to the goal: {{FRAMES_FP32_CM}} cm (FP32) versus {{FRAMES_DEVICE_CM}} cm (artifact). {{FRAMES_FAILING}} of the {{REACH_STARTS}} device starts fail; this one is their median.
:::
:::
:::

::: {.paper-metric-strip}
::: {.paper-metric}
<strong>{{HAILO_BEST_SUCCESS}} vs {{HAILO_WORST_SUCCESS}}</strong>
<span>terminal success of two Hailo-8 builds of the same policy on the same {{STARTS}} starts; only the calibration rows differ</span>
:::

::: {.paper-metric}
<strong>&asymp;{{SPREAD_CM}} cm</strong>
<span>best-to-worst return spread {{HAILO_RANGE}} {{HAILO_RANGE_CI}} as mean goal distance over the episode (Edge TPU: {{EDGETPU_RANGE}})</span>
:::

::: {.paper-metric}
<strong>{{REP_FAVOR}}</strong>
<span>independently trained policies in which the same calibration change reproduces the gap; policy-mean contrast {{REP_MEAN}} {{REP_CI}}</span>
:::
:::

## Overview

::: {.paper-summary-grid}
::: {.paper-summary-card}
### Problem

Post-training quantization fixes 8-bit numerical ranges from a few **calibration** states. On the audited Hailo path the compiler used its default of 64 rows and reported the count but not which rows; a CPU-only build host silently reduced optimization to level 0. Neither fact was in the build record.
:::

::: {.paper-summary-card}
### Approach

A *deployment instance* is the exact executable bound to its runtime, device, runner and I/O processing. We qualify it with a provenance record from source to decision and with **paired complete-task audits**: FP32 and the instance run from identical starts, with the physical accelerator in every control step.
:::

::: {.paper-summary-card}
### Outcome

Eight calibration rules on one policy give eight controllers whose task outcomes differ by up to {{HAILO_BEST_SUCCESS}} versus {{HAILO_WORST_SUCCESS}} success on Hailo-8; the effect recurs prospectively in {{REP_FAVOR}} independently trained policies and survives compiler levels 1 and 3. Fixed-state error proxies do not predict it.
:::
:::

## What the build record leaves out

::: {.paper-figure}
![From checkpoint to outcome. The orange boxes are what the original build record did not capture: the same checkpoint, path and INT8 label can still mean different controllers.](assets/pipeline.svg){.paper-image}
:::

## The audit: vary only the calibration rows

::: {.paper-pipeline}
::: {.pipeline-stage}
<span>Fixed</span>
<strong>One policy, one path</strong>
<p>One SAC FetchReach policy, one ONNX export, one toolchain&ndash;device path, {{STARTS}} paired reset seeds, and the physical accelerator in every control step: the simulator advances only after the device returns an action.</p>
:::

::: {.pipeline-arrow}
&rarr;
:::

::: {.pipeline-stage}
<span>Varied</span>
<strong>Which states calibrate</strong>
<p>Eight rules fixed before any outcome was read: even/odd episodes, episode head/tail, phase early/middle/late, fixed random.</p>
:::

::: {.pipeline-arrow}
&rarr;
:::

::: {.pipeline-stage}
<span>Compared</span>
<strong>Paired task outcomes</strong>
<p>Paired return (the whole route; FP32 mean {{FP32_MEAN}}) and terminal success (the endpoint) against FP32 from the same starts. {{THRESHOLD}} return &asymp; 1 cm mean goal distance.</p>
:::
:::

## Results

::: {.paper-result-grid .odi-results}
::: {.paper-result-card .paper-result-wide}
### Same policy, same path, eight controllers

![Terminal success and return loss per calibration rule on Hailo-8 (orange) and Edge TPU (teal).](assets/family.svg){.paper-image}

Eight artifacts per path, {{STARTS}} starts each; within-path heterogeneity p &lt; 0.001 (Holm) on both paths. Hailo-8 range {{HAILO_RANGE}} {{HAILO_RANGE_CI}}; Edge TPU {{EDGETPU_RANGE}} {{EDGETPU_RANGE_CI}}. On Edge TPU the two worst-return rules keep the highest success rates: return and success diverge, so either alone hides part of the behavior. Within-path effects, not a vendor comparison.
:::

::: {.paper-result-card}
### It recurs across independently trained policies

![Early-minus-middle paired return per policy seed, Hailo-8 level 0.](assets/replication.svg){.paper-image}

Prospective replication: three rules and {{REP_STARTS}} paired starts for each of {{REP_N}} FetchReach SAC seeds; the Hailo early-minus-middle contrast was the sole confirmatory test. Middle underperforms early in {{REP_FAVOR}} policies; policy-mean contrast {{REP_MEAN}} {{REP_CI}} (&asymp;{{REP_CM}} cm), sign-flip p = {{REP_P}}; pooled success {{REP_SUCCESS_MIDDLE}} vs {{REP_SUCCESS_EARLY}}.
:::

::: {.paper-result-card}
### Forcing the compiler harder does not remove it

::: {.odi-table}
{{COMP_TABLE_EN}}
:::

Forcing level 1 changes every artifact's action field, yet the best-to-worst range stays. Neither the level-0 fallback nor AdaRound clamping alone explains the spread; the "informed" rows were designed after the first result.
:::

::: {.paper-result-card .paper-result-wide}
### What the failing artifacts change

::: {.odi-table}
{{RANGE_TABLE_EN}}
:::

Post-outcome inspection on a fixed 800-state early-phase panel. Only the two rules with no early-phase rows calibrate the output (tanh) layer to a restricted range; a quarter of early FP32 outputs then fall outside it and Hailo-8 success collapses, while Edge TPU under the same rules stays near 98%. A contributor, not an isolated cause.
:::

::: {.paper-result-card}
### The record needs row count, identity *and* order

Supplying the same 256 rows in reverse order changed which 64 rows set the ranges: terminal success **{{ORDER_SUCCESS_ORIG}} &rarr; {{ORDER_SUCCESS_REV}}** and return +{{ORDER_GAIN}} {{ORDER_CI}} on {{ORDER_STARTS}} paired starts, while the full-256 build matched an explicit first-64 control on every action and outcome. The toolchain-reported count identifies none of this.
:::

::: {.paper-result-card}
### Local proxies do not qualify a deployment instance

{{PROX_PAIRS}} outcome-blind artifact pairs matched within 10% in mean action-error norm and RMSE still differ by {{PROX_MIN}}&ndash;{{PROX_MAX}} in paired return and by up to {{PROX_PP}} points in terminal success. A closed-loop amplification diagnostic (CLAE) ranked alerts better than action magnitude in selected windows but missed its pre-specified criterion on fresh data.
:::
:::

## What a failing artifact does to the reach

::: {.paper-figure}
![Three moments of the start shown above. Top row: FP32 policy; bottom row: the Hailo-8 artifact. Each frame states the step and the distance to the goal.](assets/filmstrip.png){.paper-image}

::: {.paper-media-caption}
Device-in-the-loop follow-up run on this paper's pipeline: policy seed {{REACH_POLICY}}, Hailo-8 level-{{REACH_LEVEL}} build calibrated on all {{REACH_ROWS}} {{REACH_RULE}} rows (calibset_size {{REACH_ROWS}}), {{REACH_STARTS}} new paired starts, FP32 arm and device arm from identical reset states. The FP32 policy reaches the goal in {{REACH_FP32_SUCCESS}} starts, the artifact in {{REACH_DEVICE_SUCCESS}}; mean return {{REACH_RET_FP32}} (FP32) versus {{REACH_RET_DEVICE}} (device). This run illustrates the mechanism; the numbers elsewhere on this page come from the paper's own cohorts.
:::
:::

::: {.paper-figure}
### All {{REACH_STARTS}} starts, step by step

```{=html}
<iframe src="assets/reach_interactive.html" title="Interactive reach panel: FP32 policy versus the failing Hailo-8 artifact" id="odi-reach" style="width:100%;height:520px;border:0"></iframe>
<script>(function(){var f=document.getElementById("odi-reach");function fit(){try{f.style.height=(f.contentDocument.documentElement.scrollHeight+4)+"px";}catch(e){}}f.addEventListener("load",fit);window.addEventListener("resize",fit);if(f.contentDocument&&f.contentDocument.readyState==="complete")fit();})();</script>
```

::: {.paper-media-caption}
Left: gripper position relative to the goal (cm), seen from above; the green disc is the {{SUCCESS_CM}} cm success radius and {{REACH_LEAVE}} device paths leave the &plusmn;{{REACH_FRAME}} cm frame. Right: distance to the goal over the 50-step episode. Thin lines are single starts, thick lines medians. Press play to replay the episode; the checkbox keeps only the failing starts.
:::
:::

## Qualify by paired outcomes, under the application's contract

::: {.paper-method}
::: {.paper-method-steps}
1. The task owner fixes the contract before building: a tolerance &tau; on paired return loss and a success floor &rho;.
2. Construction fields are recorded at build time; execution, audit and decision fields during qualification.
3. FP32 and the instance run from start blocks not used to choose the artifact, with the physical accelerator in every control step.
4. With return-loss bounds [L~R~, U~R~] and success bounds [L~S~, U~S~]: **pass** if U~R~ &le; &tau; and L~S~ &ge; &rho;; **fail** if L~R~ &gt; &tau; or U~S~ &lt; &rho;; otherwise **indeterminate**. Families need a disjoint start block or simultaneous bounds before shipping.
5. Changes to construction or execution conditions require renewed qualification; contract changes require reassessing the decision against the available evidence.
:::

::: {.paper-figure}
### Record per deployment instance

| Category | Fields |
|---|---|
| Source | policy, ONNX, script hashes |
| Calibration | pool, rule, seed, order hashes; supplied, reported and inferred counts |
| Build | compiler, flags, requested and effective level, host, executable hash |
| Execution | runtime, device, runner, I/O processing, action-dump hash |
| Audit | task version, seeds, horizon, endpoint |
| Decision | tolerance, floor, interval, evidence status |
:::
:::

::: {.paper-figure}
![Illustrative classification of calibration artifacts under a fixed application contract.](assets/figure_odi_qualification_contract.svg){.paper-image}

::: {.paper-media-caption}
Each rectangle is the product of the 95% intervals for paired return loss and deployment success of one artifact; the contract's tolerance and floor cut the plane into pass, fail and indeterminate regions. A retrospective illustration, not a prospective shipping decision.
:::
:::

## Takeaways and limits

::: {.paper-summary-grid}
::: {.paper-summary-card}
### Takeaways

- Two executables can share checkpoint, path and INT8 label and implement different controllers.
- Calibration rows are provenance: count, identity and order all changed outcomes.
- Fixed-state error matched; task outcomes did not. Audit the complete task, paired, on the device.
:::

::: {.paper-summary-card}
### Limits

- The study shows that this can happen, not how often: three tasks (FetchReach, FetchPush, Ant), eight policy seeds, two accelerators.
- No GPU-host builds, real-time deadlines, physical robots or foundation-model controllers.
- The qualification rule is illustrated retrospectively, not validated end to end.
:::

::: {.paper-summary-card}
### Provenance

The numbers in the result cards are generated from the committed audit outputs of the paper's experiments by the scripts that build the poster; the poster manifest lists each source file and its hash. The reach animation, the filmstrip and the distance chart come from a separate device-in-the-loop follow-up run on the same pipeline, not from the paper's cohorts; its traces are committed, and the frames are replayed from them. Hailo artifacts were built on a CPU-only host with DFC 3.33.1; Edge TPU artifacts with TFLite full-integer PTQ. Scripts, build configurations and per-run records will be released with the paper.
:::
:::

## Citation

::: {.paper-citation}
```bibtex
@inproceedings{kang2026pairedtaskaudits,
  title     = {Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control},
  author    = {Kang, Chanseok},
  booktitle = {NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints},
  year      = {2026},
  url       = {{{OPENREVIEW_URL}}}
}
```
:::

:::
'''

PAGE_KO = r'''---
pagetitle: "Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control"
description: "NeurIPS 2026 ODI 워크숍 논문의 프로젝트 페이지입니다. INT8 label은 controller 하나를 가리키지 않으므로, 컴파일된 artifact를 실제 Edge TPU와 Hailo-8 가속기 위의 paired task outcome으로 판정합니다."
lang: ko
page-layout: full
toc: false
comments: false
resources:
  - assets/reach_interactive.html
---

::: {.paper-project}

```{=html}
<style>
.paper-project .paper-result-card { min-width: 0; }
.paper-project .odi-table { overflow-x: auto; }
.paper-project .odi-table table { font-size: 0.92em; margin-bottom: 0.6rem; }
@media (min-width: 761px) { .paper-project .odi-results { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
```

::: {.paper-hero}
<div class="paper-title">Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control</div>

::: {.paper-venue}
NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints (ODI) &middot; Poster &middot; ICC Sydney, 2026년 12월 12일
:::

<div class="paper-authors">
  <a class="paper-author" href="../../about.html">Chanseok Kang</a>
</div>

::: {.paper-affiliation}
LG Electronics
:::

<div class="paper-links">
  <a class="paper-button" href="{{OPENREVIEW_URL}}"><i class="fas fa-file-alt"></i> 논문과 리뷰 (OpenReview)</a>
  <a class="paper-button" href="assets/odi2026_poster.pdf"><i class="fas fa-image"></i> 포스터 (PDF, 61 &times; 85 cm)</a>
  <span class="paper-button"><i class="fas fa-code"></i> 코드와 기록: 추후 공개</span>
</div>
:::

## 요약

::: {.paper-tldr}
"INT8"이라는 label은 controller 하나를 가리키지 않습니다. 같은 policy, 같은 Hailo-8 toolchain 경로, 같은 {{STARTS}}개의 paired 시작 상태에서 quantizer 범위를 정하는 기록 state만 바꿔도 terminal success가 **{{HAILO_BEST_SUCCESS}}와 {{HAILO_WORST_SUCCESS}}**로 갈립니다. 컴파일된 artifact는 checkpoint나 precision label, local error 통계가 아니라 **실제로 배포되는 그 instance의 paired task outcome**으로 판정해야 합니다.
:::

::: {.paper-teaser}
::: {.paper-figure .paper-figure-main}
![같은 시작 상태를 기록된 action으로 재생한 장면. FP32 policy(왼쪽)는 goal에 도달하고, {{REACH_RULE}} row로 calibration한 Hailo-8 artifact(오른쪽)는 goal에서 멀어집니다.](assets/reach_fp32_vs_artifact.gif){.paper-image}

::: {.paper-media-caption}
device-in-the-loop 후속 실행의 {{REACH_STARTS}}개 paired 시작 상태 중 하나(episode seed {{FRAMES_SEED}})를, 기록된 reset state와 각 arm의 기록된 action으로 MuJoCo에서 재생했습니다. 재생된 gripper 위치는 기록과 모든 step에서 정확히 일치합니다. 빨간 점이 goal입니다. 최종 goal 거리: FP32 {{FRAMES_FP32_CM}} cm, artifact {{FRAMES_DEVICE_CM}} cm. device 시작 상태 {{REACH_STARTS}}개 중 {{FRAMES_FAILING}}개가 실패하며, 이 장면은 그 중앙값입니다.
:::
:::
:::

::: {.paper-metric-strip}
::: {.paper-metric}
<strong>{{HAILO_BEST_SUCCESS}} vs {{HAILO_WORST_SUCCESS}}</strong>
<span>같은 policy를 같은 {{STARTS}}개 시작 상태에서 실행한 두 Hailo-8 빌드의 terminal success. 다른 것은 calibration row뿐입니다</span>
:::

::: {.paper-metric}
<strong>&asymp;{{SPREAD_CM}} cm</strong>
<span>최선과 최악 artifact 사이의 return 차이 {{HAILO_RANGE}} {{HAILO_RANGE_CI}}를 episode 평균 goal 거리로 환산한 값 (Edge TPU: {{EDGETPU_RANGE}})</span>
:::

::: {.paper-metric}
<strong>{{REP_FAVOR}}</strong>
<span>독립적으로 학습한 policy 중 같은 calibration 변경이 같은 격차를 재현한 수. policy 평균 차이 {{REP_MEAN}} {{REP_CI}}</span>
:::
:::

## 개요

::: {.paper-summary-grid}
::: {.paper-summary-card}
### 문제

Post-training quantization은 소수의 **calibration** state로 8-bit 수치 범위를 고정합니다. 감사한 Hailo 경로에서 compiler는 기본값인 64개 row를 썼고 개수는 보고했지만 어떤 row인지는 남기지 않았습니다. CPU만 있는 빌드 호스트는 최적화 수준을 조용히 level 0으로 낮췄습니다. 두 사실 모두 빌드 기록에 없었습니다.
:::

::: {.paper-summary-card}
### 접근

*deployment instance*는 runtime, device, runner, I/O 처리에 묶인 바로 그 실행 파일입니다. 이를 source에서 decision까지의 provenance 기록과 **paired complete-task audit**으로 판정합니다. FP32와 instance를 동일한 시작 상태에서, 매 control step마다 실제 가속기를 써서 실행합니다.
:::

::: {.paper-summary-card}
### 결과

policy 하나에 calibration 규칙 여덟 개를 적용하면 여덟 개의 controller가 나오고, Hailo-8에서는 성공률이 {{HAILO_BEST_SUCCESS}}에서 {{HAILO_WORST_SUCCESS}}까지 벌어집니다. 이 효과는 독립적으로 학습한 policy {{REP_FAVOR}}에서 prospective 조건으로 재현되고, compiler level 1과 3에서도 남습니다. 고정 state의 오차 proxy는 이를 예측하지 못합니다.
:::
:::

## 빌드 기록에 빠진 것

::: {.paper-figure}
![checkpoint에서 outcome까지. 주황색 상자가 원래 빌드 기록이 담지 않은 것들입니다. 같은 checkpoint, 같은 경로, 같은 INT8 label이어도 서로 다른 controller일 수 있습니다.](assets/pipeline.svg){.paper-image}
:::

## 감사 설계: calibration row만 바꾼다

::: {.paper-pipeline}
::: {.pipeline-stage}
<span>고정</span>
<strong>policy 하나, 경로 하나</strong>
<p>SAC FetchReach policy 하나, ONNX export 하나, toolchain&ndash;device 경로 하나, {{STARTS}}개의 paired reset seed, 그리고 매 control step의 실제 가속기. 시뮬레이터는 디바이스가 action을 돌려준 뒤에만 진행합니다.</p>
:::

::: {.pipeline-arrow}
&rarr;
:::

::: {.pipeline-stage}
<span>변경</span>
<strong>어떤 state로 calibration하는가</strong>
<p>결과를 보기 전에 고정한 여덟 규칙: 짝수/홀수 episode, episode 앞/뒤, phase early/middle/late, fixed random.</p>
:::

::: {.pipeline-arrow}
&rarr;
:::

::: {.pipeline-stage}
<span>비교</span>
<strong>paired task outcome</strong>
<p>같은 시작 상태에서 FP32와 비교한 paired return(경로 전체; FP32 평균 {{FP32_MEAN}})과 terminal success(종점). return {{THRESHOLD}}은 평균 goal 거리 약 1 cm입니다.</p>
:::
:::

## 결과

::: {.paper-result-grid .odi-results}
::: {.paper-result-card .paper-result-wide}
### 같은 policy, 같은 경로, 여덟 개의 controller

![calibration 규칙별 terminal success와 return loss. Hailo-8(주황)과 Edge TPU(청록).](assets/family.svg){.paper-image}

경로당 artifact 8개, 각 {{STARTS}}개 시작 상태. 경로 내부 이질성은 두 경로 모두 p &lt; 0.001 (Holm). Hailo-8 범위 {{HAILO_RANGE}} {{HAILO_RANGE_CI}}, Edge TPU {{EDGETPU_RANGE}} {{EDGETPU_RANGE_CI}}. Edge TPU에서는 return이 가장 나쁜 두 규칙이 성공률은 가장 높습니다. return과 success가 갈라지므로 하나만 보면 행동의 일부를 놓칩니다. 경로 내부 효과이지 vendor 비교가 아닙니다.
:::

::: {.paper-result-card}
### 독립적으로 학습한 policy에서도 반복된다

![policy seed별 early 빼기 middle paired return, Hailo-8 level 0.](assets/replication.svg){.paper-image}

Prospective replication(규칙과 검정을 결과보다 먼저 고정): FetchReach SAC seed {{REP_N}}개 각각에 세 규칙과 {{REP_STARTS}}개 paired 시작 상태. Hailo의 early 빼기 middle 대비가 유일한 확증 검정이었습니다. {{REP_FAVOR}} policy에서 middle이 early보다 나빴고, policy 평균 차이 {{REP_MEAN}} {{REP_CI}} (&asymp;{{REP_CM}} cm), sign-flip p = {{REP_P}}, 통합 성공률 {{REP_SUCCESS_MIDDLE}} 대 {{REP_SUCCESS_EARLY}}.
:::

::: {.paper-result-card}
### compiler를 더 세게 돌려도 사라지지 않는다

::: {.odi-table}
{{COMP_TABLE_KO}}
:::

level 1을 강제하면 모든 artifact의 action field가 바뀌지만 최선-최악 범위는 그대로입니다. level-0 fallback도 AdaRound clamping도 단독으로는 이 폭을 설명하지 못합니다. "informed" 행은 첫 결과를 본 뒤에 설계했습니다.
:::

::: {.paper-result-card .paper-result-wide}
### 실패한 artifact는 무엇이 달라졌나

::: {.odi-table}
{{RANGE_TABLE_KO}}
:::

결과를 본 뒤, 고정된 800개 early-phase state 패널로 조사했습니다. early-phase row가 하나도 없는 두 규칙만 출력(tanh) layer를 좁은 범위로 calibration했고, 그 결과 early FP32 출력의 4분의 1이 범위 밖으로 떨어지며 Hailo-8 성공률이 무너집니다. 같은 규칙의 Edge TPU는 98% 근처를 유지합니다. 기여 요인이지 단독 원인은 아닙니다.
:::

::: {.paper-result-card}
### 기록에는 row의 개수, 정체성, *그리고 순서*가 필요하다

같은 256개 row를 역순으로 공급하자 범위를 정하는 64개 row가 달라졌습니다. {{ORDER_STARTS}}개 paired 시작 상태에서 terminal success **{{ORDER_SUCCESS_ORIG}} &rarr; {{ORDER_SUCCESS_REV}}**, return +{{ORDER_GAIN}} {{ORDER_CI}}. 256개 전체를 쓴 빌드는 명시적인 first-64 대조군과 모든 action과 outcome에서 일치했습니다. toolchain이 보고하는 개수로는 이 중 아무것도 구별할 수 없습니다.
:::

::: {.paper-result-card}
### local proxy로는 deployment instance를 판정할 수 없다

평균 action-error norm과 RMSE가 10% 이내로 일치하는, 결과를 보지 않고 고른 artifact 쌍 {{PROX_PAIRS}}개가 paired return에서 {{PROX_MIN}}&ndash;{{PROX_MAX}}, terminal success에서 최대 {{PROX_PP}} 포인트 차이를 보입니다. closed-loop amplification 진단(CLAE)은 선택된 구간에서는 action 크기보다 경보 순위를 잘 매겼지만, 새 데이터에서 사전 지정한 기준을 넘지 못했습니다.
:::
:::

## 실패한 artifact는 reach를 어떻게 바꾸는가

::: {.paper-figure}
![위 장면의 세 순간. 윗줄은 FP32 policy, 아랫줄은 Hailo-8 artifact. 각 프레임에 step과 goal까지의 거리를 적었습니다.](assets/filmstrip.png){.paper-image}

::: {.paper-media-caption}
논문의 파이프라인을 그대로 재사용한 device-in-the-loop 후속 실행: policy seed {{REACH_POLICY}}, {{REACH_RULE}} row {{REACH_ROWS}}개를 모두 calibration에 사용한(calibset_size {{REACH_ROWS}}) Hailo-8 level-{{REACH_LEVEL}} 빌드, 새 paired 시작 상태 {{REACH_STARTS}}개, FP32 arm과 device arm은 동일한 reset state에서 출발합니다. FP32 policy는 {{REACH_FP32_SUCCESS}}에서 goal에 도달하고 artifact는 {{REACH_DEVICE_SUCCESS}}입니다. 평균 return은 {{REACH_RET_FP32}} (FP32) 대 {{REACH_RET_DEVICE}} (device). 이 실행은 메커니즘을 보여주기 위한 것이고, 이 페이지의 다른 숫자는 모두 논문의 cohort에서 나왔습니다.
:::
:::

::: {.paper-figure}
### {{REACH_STARTS}}개 시작 상태 전체, step 단위로

```{=html}
<iframe src="assets/reach_interactive.html" title="인터랙티브 reach 패널: FP32 policy와 실패한 Hailo-8 artifact" id="odi-reach" style="width:100%;height:520px;border:0"></iframe>
<script>(function(){var f=document.getElementById("odi-reach");function fit(){try{f.style.height=(f.contentDocument.documentElement.scrollHeight+4)+"px";}catch(e){}}f.addEventListener("load",fit);window.addEventListener("resize",fit);if(f.contentDocument&&f.contentDocument.readyState==="complete")fit();})();</script>
```

::: {.paper-media-caption}
왼쪽: goal 기준 gripper 위치(cm)를 위에서 본 그림. 초록 원은 {{SUCCESS_CM}} cm 성공 반경이고, device 경로 {{REACH_LEAVE}}개는 &plusmn;{{REACH_FRAME}} cm 프레임을 벗어납니다. 오른쪽: 50 step episode 동안의 goal 거리. 가는 선은 개별 시작 상태, 굵은 선은 중앙값입니다. 재생 버튼으로 episode를 다시 볼 수 있고, 체크박스는 실패한 시작 상태만 남깁니다.
:::
:::

## 응용의 계약 아래에서 paired outcome으로 판정한다

::: {.paper-method}
::: {.paper-method-steps}
1. task 소유자가 빌드 전에 계약을 정합니다. paired return loss의 허용치 &tau;와 success 하한 &rho;입니다.
2. construction 항목은 빌드 시점에, execution·audit·decision 항목은 판정 시점에 기록합니다.
3. FP32와 instance를, artifact 선택에 쓰지 않은 시작 블록에서, 매 control step마다 실제 가속기로 실행합니다.
4. return-loss 구간 [L~R~, U~R~]과 success 구간 [L~S~, U~S~]에 대해 U~R~ &le; &tau;이고 L~S~ &ge; &rho;이면 **pass**, L~R~ &gt; &tau;이거나 U~S~ &lt; &rho;이면 **fail**, 그 외에는 **indeterminate**. family 단위로는 출하 전에 분리된 시작 블록이나 동시 구간이 필요합니다.
5. construction이나 execution 조건이 바뀌면 다시 판정하고, 계약이 바뀌면 있는 증거로 결정을 재평가합니다.
:::

::: {.paper-figure}
### deployment instance별 기록

| 구분 | 항목 |
|---|---|
| Source | policy, ONNX, script 해시 |
| Calibration | pool, 규칙, seed, 순서 해시; 공급·보고·추론된 개수 |
| Build | compiler, flag, 요청 및 실제 level, host, 실행 파일 해시 |
| Execution | runtime, device, runner, I/O 처리, action-dump 해시 |
| Audit | task 버전, seed, horizon, 종점 |
| Decision | 허용치, 하한, 구간, 증거 상태 |
:::
:::

::: {.paper-figure}
![고정된 응용 계약 아래에서 calibration artifact를 분류한 예시.](assets/figure_odi_qualification_contract.svg){.paper-image}

::: {.paper-media-caption}
각 사각형은 artifact 하나의 paired return loss와 deployment success 95% 구간의 곱이고, 계약의 허용치와 하한이 평면을 pass, fail, indeterminate 영역으로 나눕니다. 사후적인 예시이지 출하 결정이 아닙니다.
:::
:::

## 정리와 한계

::: {.paper-summary-grid}
::: {.paper-summary-card}
### 정리

- 두 실행 파일이 checkpoint, 경로, INT8 label을 공유하면서도 서로 다른 controller일 수 있습니다.
- calibration row는 provenance입니다. 개수, 정체성, 순서 모두가 결과를 바꿨습니다.
- 고정 state의 오차는 일치했지만 task outcome은 달랐습니다. 디바이스 위에서, paired로, task 전체를 감사해야 합니다.
:::

::: {.paper-summary-card}
### 한계

- 이런 일이 일어날 수 있음을 보였을 뿐 얼마나 자주인지는 모릅니다. task 3개(FetchReach, FetchPush, Ant), policy seed 8개, 가속기 2종입니다.
- GPU 호스트 빌드, 실시간 마감, 실제 로봇, foundation-model controller는 다루지 않았습니다.
- 판정 규칙은 사후적으로 예시했을 뿐 end to end로 검증하지 않았습니다.
:::

::: {.paper-summary-card}
### 출처

결과 카드의 숫자는 포스터를 만드는 스크립트가 논문 실험의 커밋된 감사 출력에서 생성한 것이며, 포스터 manifest에 각 원본 파일과 해시가 적혀 있습니다. reach 애니메이션, 필름스트립, 거리 곡선은 논문의 cohort가 아니라 같은 파이프라인으로 따로 수행한 device-in-the-loop 후속 실행에서 나왔습니다. 그 trace는 커밋돼 있고 프레임은 그 trace에서 재생한 것입니다. Hailo artifact는 CPU 전용 호스트에서 DFC 3.33.1로, Edge TPU artifact는 TFLite full-integer PTQ로 빌드했습니다. 스크립트, 빌드 설정, 실행 기록은 논문과 함께 공개합니다.
:::
:::

## 인용

::: {.paper-citation}
```bibtex
@inproceedings{kang2026pairedtaskaudits,
  title     = {Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control},
  author    = {Kang, Chanseok},
  booktitle = {NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints},
  year      = {2026},
  url       = {{{OPENREVIEW_URL}}}
}
```
:::

:::
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='fail if the committed page differs from a rebuild')
    parser.add_argument('--copy-to', metavar='DIR', help='install the page, its assets and the poster PDF into this Quarto projects folder (its assets/ is replaced)')
    args = parser.parse_args()
    texts, binaries = build()
    if args.check:
        for rel, content in texts.items():
            path = OUT_DIR / rel
            require(path.exists(), 'missing %s' % path.relative_to(ROOT))
            require(path.read_text() == content, '%s differs from a rebuild' % path.relative_to(ROOT))
        for rel, source in binaries.items():
            require((OUT_DIR / rel).read_bytes() == source.read_bytes(), '%s differs from %s' % (rel, source.relative_to(ROOT)))
        print('project page check passed')
        return
    for rel, content in texts.items():
        path = OUT_DIR / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for rel, source in binaries.items():
        shutil.copyfile(source, OUT_DIR / rel)
    print('wrote %d files under %s' % (len(texts) + len(binaries), OUT_DIR.relative_to(ROOT)))
    if args.copy_to:
        dest = Path(args.copy_to).expanduser()
        require(dest.name == PAGE_DIR_NAME, 'the projects folder must be named %s so that the QR code URL resolves' % PAGE_DIR_NAME)
        if (dest / 'assets').exists():
            shutil.rmtree(dest / 'assets')
        for rel in list(texts) + list(binaries):
            if rel == 'page_manifest.json':
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(OUT_DIR / rel, target)
        shutil.copyfile(POSTER_PDF, dest / 'assets/odi2026_poster.pdf')
        print('installed the page and %s in %s' % (POSTER_PDF.name, dest))


if __name__ == '__main__':
    main()
