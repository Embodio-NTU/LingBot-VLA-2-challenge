"""Minimal control plane for a static multi-node S1 run (no GPU ownership logic).

s1_supervisor.py owns at most one node. For a fixed multi-node torchrun group the
caller has already checked the GPUs; this process only answers rank0's
checkpoint handshake with 'continue', so the worker protocol is unchanged.
Writing <attempt>/stop.json makes the next checkpoint end the run cleanly.
"""
import argparse
import json
import time
from pathlib import Path

from s1_elastic import atomic_json
from s1_supervisor import gate, read_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--attempt', required=True)
    p.add_argument('--max-seconds', type=float, required=True)
    a = p.parse_args()
    attempt = Path(a.attempt)
    deadline = time.monotonic() + a.max_seconds
    answered = None
    while time.monotonic() < deadline:
        phase = read_json(attempt / 'phase.json', {})
        if phase.get('phase') == 'finished':
            break
        if phase.get('phase') == 'checkpoint_ready' and phase.get('step') != answered:
            with gate(attempt):
                action = 'restart' if (attempt / 'stop.json').exists() else 'continue'
                atomic_json(attempt / 'decision.json', {'step': phase['step'], 'action': action, 'time': time.time()})
            answered = phase['step']
            with (attempt / 'control.jsonl').open('a') as f:
                f.write(json.dumps({'step': answered, 'action': action, 'time': time.time()}) + '\n')
        time.sleep(.5)


if __name__ == '__main__':
    main()
