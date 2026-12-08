"""Run retained numerical replay in the separately pinned simulator interpreter."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def replay(mode):
    contract=json.loads((ROOT/'configs/amendments/iclr27_action_timing_replay_environment_20261005.json').read_text())
    original=json.loads((ROOT/contract['original_plan']).read_text())
    source=original['environment']
    run=subprocess.run([source['executable'],'-B',str(ROOT/'scripts/replay_action_timing_environment_v1.py'),mode],
                       cwd=ROOT,text=True,capture_output=True,check=True,
                       timeout=original['timeouts']['worker_seconds']['holdout'])
    receipt=json.loads(run.stdout)
    assert receipt['matches'] and receipt['recomputed']==receipt['published']
    assert receipt['original_execution_authorized'] is False
    return receipt['recomputed']
