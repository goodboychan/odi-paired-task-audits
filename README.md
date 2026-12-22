# Same Policy, Different Artifacts: Paired Task Audits for On-Device Neural Control

Code, records and paper sources for the NeurIPS 2026 Workshop on On-Device Intelligence (ODI) poster.

- Paper and reviews: https://openreview.net/forum?id=gvQyNdXzRc
- Project page: https://kcsgoodboy.github.io/projects/paired-task-audits-on-device/

Policy checkpoints, ONNX actors and compiled INT8 artifacts are also on Hugging Face:
https://huggingface.co/chans/odi-paired-task-audits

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

## Notes on the records

The records are published unchanged so that the hashes in `PROVENANCE.json` and in the locked
configurations still match. Some of them contain the build machines' home-directory paths and private
LAN addresses.

## Licence

Apache License 2.0, see `LICENSE`. `paper/odi2026/neurips_2026.sty` is the workshop's style file and keeps
its own terms. The Hailo `.hef` and `.har` files were produced with the Hailo Dataflow Compiler, which is
not included.
