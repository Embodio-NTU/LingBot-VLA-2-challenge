"""Preserve the source-pinned pre-policy review from Calibrated100 recovery2."""
import hashlib
from pathlib import Path

SOURCE_HASHES = {
    'put_bottles_dustbin.py': '1c03a4b227daa7d285fa366944f1f75773e32dc6a7b73ab693217a13fcd42795',
    '_base_task.py': '76a12a3ce2254c019e5c291e29c99b421dabbb0c6e0b9ec24db9155b2dcf81f5',
}


def reviewed_empty_grasp(task, stage, actions, plan_success, error, frames):
    return (task == 'put_bottles_dustbin' and stage == 'expert_precheck'
            and actions == 0 and plan_success is False and type(error) is IndexError
            and str(error) == 'list index out of range' and bool(frames)
            and Path(frames[-1].filename).name == 'put_bottles_dustbin.py'
            and frames[-1].name == 'play_once' and frames[-1].lineno in (97, 116))


def verify_expert_source(root):
    for name, expected in SOURCE_HASHES.items():
        if hashlib.sha256((Path(root)/'envs'/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Reviewed expert source changed: '+name)
