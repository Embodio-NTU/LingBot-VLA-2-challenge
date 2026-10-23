"""Preserve failed receipts and prevent post-start failures becoming new seeds.

A small parent process also catches native child crashes. No changes to policy,
randomness, simulator parameters or successful episode outcomes.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CHILD_FLAG = 'PRISM_C2R_REVIEW_GUARDED_CHILD'
PRE_POLICY = {'simulator_setup', 'expert_precheck'}

def atomic(path, value):
    temporary = path.with_suffix('.guard-tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)

def finalize(out, code):
    out = Path(out)
    def read(name):
        try:
            return json.loads((out / name).read_text())
        except (OSError, ValueError):
            return {}
    report, stage = read('rollout.json'), read('stage.json')
    if code == 0 and report.get('status') in {'EPISODE_COMPLETE', 'ENVIRONMENT_PREFLIGHT_PASS'}:
        return 0
    current_stage = report.get('failure_stage') or stage.get('stage')
    actions = max(report.get('actions_executed', 0), stage.get('actions_executed', 0))
    # Pre-policy setup/expert failures retain the existing replacement protocol.
    if current_stage in PRE_POLICY and actions == 0:
        return code if code >= 0 else 128 - code
    out.mkdir(parents=True, exist_ok=True)
    raw = out / 'rollout.before_causal_review.json'
    if not raw.exists():
        atomic(raw, report)
    review = {'required': True, 'original_stage': current_stage, 'child_exit_code': code,
              'actions_executed': actions, 'reason': 'Failure outside proven pre-policy setup/expert check; no automatic replacement.'}
    atomic(out / 'causal_review.json', review)
    report.update(status='FAILED', failure_stage='causal_review',
                  original_failure_stage=current_stage, actions_executed=actions,
                  causal_review_required=True, original_child_exit_code=code)
    report.setdefault('error', 'Child failed without a complete failure receipt')
    atomic(out / 'rollout.json', report)
    return 1  # Existing running controller maps this to runtime_error and halts this worker.

def guarded_main(script, args):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', type=Path, required=True)
    parsed, _ = parser.parse_known_args(args)
    env = dict(os.environ, **{CHILD_FLAG: '1'})
    child = subprocess.run([sys.executable, str(script), *args], env=env)
    return finalize(parsed.out, child.returncode)
