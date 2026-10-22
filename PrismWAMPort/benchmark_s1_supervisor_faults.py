"""Bounded real-GPU synthetic fault test; inject BUSY only, never fake IDLE.

A test-owned CPU peer is reported as a foreign GPU PID to exercise preemption.
It remains alive. After a two-GPU checkpoint, the injected occupancy is removed
to exercise checkpoint-triggered expansion to three. No foreign process is run
on a GPU, signalled, or reserved by this test.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import s1_supervisor as supervisor
from s1_elastic import atomic_json


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'out', 'lock-root', 'config'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--gpus', nargs=3, required=True)
    a = p.parse_args()
    out = Path(a.out)
    peer = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],
                            env={k: v for k, v in os.environ.items() if k != 'S1_ATTEMPT_TOKEN'}, start_new_session=True)
    real_inventory = supervisor.inventory
    state = {'injected': False, 'released': False, 'peer_pid': peer.pid}

    def fault_inventory():
        devices = real_inventory()
        attempts = list(out.glob('attempt_*')) if out.exists() else []
        attempts.sort(key=lambda path: (path / 'launch.json').stat().st_mtime)
        if attempts:
            phase = supervisor.read_json(attempts[-1] / 'phase.json', {})
            if not state['injected'] and phase.get('phase') == 'training':
                state['injected'] = True
                state['interrupted_phase'] = phase
            if state['injected'] and phase.get('phase') == 'checkpoint_ready' and phase.get('step', 0) >= 5:
                state['released'] = True
        if state['injected'] and not state['released']:
            devices[a.gpus[0]]['pids'].append(peer.pid)
        return devices

    try:
        supervisor.inventory = fault_inventory
        sys.argv = ['s1_supervisor', '--root', a.root, '--manifest', 'synthetic', '--prefix-export', 'synthetic',
                    '--out', a.out, '--lock-root', a.lock_root, '--config', a.config, '--updates', '10',
                    '--max-gpus', '3', '--gpus', *a.gpus, '--poll-seconds', '.3', '--debounce-seconds', '1',
                    '--max-seconds', '240', '--max-restarts', '4', '--smoke']
        supervisor.main()
        events = [json.loads(line) for line in (out / 'supervisor.jsonl').read_text().splitlines()]
        launched = [event for event in events if event['event'] == 'launched']
        state['worlds'] = [len(event['gpus']) for event in launched]
        state['resume_checkpoints'] = [event['resume'] for event in launched]
        state['peer_survived'] = peer.poll() is None
        state['foreign_stop_observed'] = any(e['event'] == 'stopping_owned_group' and e['reason'] == 'foreign-process' for e in events)
        state['checkpoint_expansion_observed'] = any(e['event'] == 'checkpoint_decision' and e['step'] == 5 and e['action'] == 'restart' for e in events)
        state['stop_reached'] = any(e['event'] == 'stop_reached' and e['step'] == 10 for e in events)
        assert state['worlds'] == [3, 2, 3], state
        assert all(state[k] for k in ('peer_survived', 'foreign_stop_observed', 'checkpoint_expansion_observed', 'stop_reached'))
        state['status'] = 'PASS_SYNTHETIC_GPU_FOREIGN_PREEMPT_AND_EXPAND'
        atomic_json(out / 'fault_receipt.json', state)
    finally:
        supervisor.inventory = real_inventory
        if peer.poll() is None:
            peer.terminate()
        peer.wait(timeout=10)


if __name__ == '__main__':
    main()
