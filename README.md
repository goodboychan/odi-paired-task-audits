# Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control

Code, records and paper sources for the NeurIPS 2026 Workshop on On-Device Intelligence (ODI) poster.

- Paper and reviews: https://openreview.net/forum?id=gvQyNdXzRc
- Project page: https://kcsgoodboy.github.io/projects/paired-task-audits-on-device/

> **Draft, not released.** This repository is a local extraction from the private AEP research repository.
> It has no licence yet and must not be pushed or shared until the release is approved. See
> [Before release](#before-release).

## What is here

Every file except the release scaffolding is a byte-identical copy from AEP commit `a28c3341`, or, for
files under `runs/`, from that repository's ignored run outputs. `PROVENANCE.json` lists each file with its
SHA-256, size, origin and git blob id, and `tools/verify_provenance.py` checks the tree against it.

| Path | Contents |
|---|---|
| `paper/odi2026/` | Camera-ready LaTeX sources and PDF, figures, poster (61 × 85 cm) and project-page sources |
| `configs/` | The locked experiment configurations the paper's results come from |
| `docs/` | Committed result summaries, episode tables and audit reports |
| `data/`, `runs/` | Device action dumps, calibration inputs, Hailo optimized archives and ONNX policies that the checks below read |
| `scripts/`, `src/aep/` | Analysis, build and device-runner code, including the runners for steps that need hardware |
| `tests/` | The guards that recompute the reported numbers from the committed records |

## Reproduce the reported numbers (tier 1, CPU only)

Python 3.12. From a clean checkout:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.4.6 pandas==3.0.3 pyyaml==6.0.3 scipy==1.17.1 \
  pytest==9.1.0 gymnasium==1.2.3
reproduce/tier1.sh
```

The script:

1. checks every file against `PROVENANCE.json`;
2. runs the guard tests, which recompute the paper's results from the episode tables and summaries;
3. runs the provenance, range-coverage, poster and project-page checks;
4. regenerates the Hailo range-coverage result from the action dumps and the ODI figures from the result
   summaries, and fails if any byte differs from the committed copy.

Two tests are deselected. Both replay a recorded run under the original interpreter build and compare the
full installed-package list, so they can only pass in the source environment.

## Steps that need hardware or licensed tools

- **Rebuilding the INT8 artifacts** needs the Hailo Dataflow Compiler (licensed, not included) and the Edge TPU
  compiler. The build scripts and their locked inputs are under `scripts/compile_*` and `configs/`.
- **Task outcomes with the device in the loop** need a Hailo-8 and an Edge TPU attached to the host that runs
  the simulator. The runners (`scripts/run_iclr27_e21_*`, `scripts/run_mlforsystems_*`, `scripts/run_iclr27_e23_*`)
  are included as the record of how each episode was produced.
- **Re-running the original analyzers end to end** (`scripts/analyze_*` with `--config`) verifies the full chain of
  earlier locked experiments, about 5,500 files including roughly 1 GB of run outputs that are not in this
  repository. Tier 1 recomputes the reported numbers from the committed records instead.

## Before release

Remove this section when the release is approved.

- Company approval for releasing the code, and the licence that follows from it.
- Whether the Hailo optimized archives (`runs/iclr27/E20/.../*.har`) may be redistributed.
- Private strings in the records: 45 files contain home-directory paths, private LAN addresses or host
  names. The hashes of 35 of them are recorded in other files here, and 8 are binary Hailo archives, so
  editing them breaks the provenance chain. Decide between publishing them unchanged and
  replacing them under a documented rule with a second manifest.
- A fresh-history push to a new public remote; AEP's history is not part of this repository.
