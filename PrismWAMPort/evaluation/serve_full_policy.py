"""Bounded full-checkpoint policy service. Loopback only; one episode per process."""
import argparse
import json
from pathlib import Path
import socket
import traceback
import sys

sys.dont_write_bytecode = True

import numpy as np

from eval_rpc import receive, send
from full_policy import load_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--frozen-base', type=Path, help='Full parent500 dependency for VLM-only export')
    p.add_argument('--expected-run-id', required=True)
    p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--depth-mode', choices=('gt', 'predicted-calibrated'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--port', type=int, default=18716)
    p.add_argument('--max-chunks', type=int, default=100)
    a = p.parse_args()
    if a.depth_mode != 'gt':
        p.error('Calibrated predicted depth requires camera-pose integration; no fallback')
    if a.max_chunks < 1:
        p.error('max-chunks must be positive')
    a.out.mkdir(parents=True, exist_ok=False)
    report = dict(status='LOADING', depth_mode=a.depth_mode, expert_attempts=0,
                  policy_episodes=0, infrastructure_errors=[], policy_errors=[], chunks=[])
    def save():
        tmp = a.out / 'policy_receipt.pending.json'
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(a.out / 'policy_receipt.json')
    save()
    conn = None
    stage = 'policy_load'
    try:
        policy = load_policy(a.checkpoint, expected_run_id=a.expected_run_id, expected_step=a.expected_step,
                             depth_mode=a.depth_mode, device=a.device, frozen_base=a.frozen_base)
        report.update(status='READY', load=policy.receipt)
        save()
        with socket.socket() as server:
            server.bind(('127.0.0.1', a.port))
            server.listen(1)
            server.settimeout(1200)
            print('POLICY_READY', flush=True)
            stage = 'connection'
            conn, _ = server.accept()
            with conn:
                conn.settimeout(1200)
                reset_done = False
                while True:
                    stage = 'receive'
                    data = receive(conn)
                    op = str(data.pop('op'))
                    stage = 'policy_' + op
                    if op == 'reset':
                        if reset_done or data:
                            raise ValueError('Exactly one reset per policy episode')
                        policy.reset()
                        reset_done = True
                        report['policy_episodes'] = 1
                        send(conn, status=np.array('ok'))
                    elif op == 'observe':
                        if not reset_done or set(data) != {'rgb', 'intrinsics', 'state', 'instruction', 'step', 'depth_m'}:
                            raise ValueError('Unexpected observation contract')
                        policy.observe(data['rgb'], data['intrinsics'], data['state'], str(data['instruction']),
                                       int(data['step']), data['depth_m'])
                        send(conn, status=np.array('ok'))
                    elif op == 'predict':
                        if not reset_done or set(data) != {'seed'} or len(report['chunks']) >= a.max_chunks:
                            raise ValueError('Invalid predict request or bounded chunk limit')
                        actions, metric = policy.predict(seed=int(data['seed']))
                        np.save(a.out / f'actions_{len(report["chunks"]):04d}.npy', actions, allow_pickle=False)
                        report['chunks'].append(metric)
                        send(conn, status=np.array('ok'), actions=actions, metric=np.array(json.dumps(metric)))
                    elif op == 'finish':
                        if not reset_done or data:
                            raise ValueError('Invalid finish request')
                        report['status'] = 'POLICY_SERVICE_COMPLETE_NOT_SUCCESS_METRIC'
                        send(conn, status=np.array('ok'))
                        save()
                        break
                    else:
                        raise ValueError('Unknown operation')
                    save()
    except BaseException as error:
        category = 'infrastructure_errors' if stage in ('connection', 'receive') else 'policy_errors'
        report[category].append(dict(stage=stage, error=repr(error), traceback=traceback.format_exc()))
        report['status'] = 'STOPPED_NO_RETRY'
        save()
        if conn:
            try:
                send(conn, status=np.array('error'), error=np.array(repr(error)))
            except (OSError, EOFError):
                pass
        raise


if __name__ == '__main__':
    main()
