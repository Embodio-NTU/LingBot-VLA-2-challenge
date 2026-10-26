"""Publish a new FP32 compact export with the submission loader's completion marker.

CPU-only. Input is the verified compact directory produced by
PrismWAMPort/evaluation/segment_checkpoint.py --precision masters, not a .pt snapshot.
"""
import argparse
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent/'PrismWAMPort/evaluation'
sys.path.insert(0, str(TOOLS))
from single_compact_file import export, verify


def verify_export(path, expected_run=None, expected_step=None):
    path = Path(path)
    marker = json.loads((path.parent/'SINGLE_COMPLETE.json').read_text())
    if path.name != marker['model']:
        raise ValueError('Completion marker names another model')
    if expected_run is not None and marker['run_id'] != expected_run:
        raise ValueError('Unexpected run identity')
    if expected_step is not None and marker['step'] != expected_step:
        raise ValueError('Unexpected checkpoint step')
    result = verify(path, run_id=marker['run_id'], step=marker['step'])
    if result['storage_precision'] != 'masters':
        raise ValueError('Submission requires FP32 masters, not a forward-only export')
    if any(marker[k] != result[k] for k in ('run_id', 'step', 'bytes', 'sha256', 'storage_precision')):
        raise ValueError('Completion marker differs from verified file')
    return result


def publish(source, output, run_id, step):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    path = output/'model.safetensors'
    result = export(source, path, run_id=run_id, step=step)
    # Publish the marker only after the tool's independent exact-source reload.
    with (output/'SINGLE_COMPLETE.json').open('x') as f:
        json.dump(dict(result, model=path.name), f, indent=2)
    verify_export(path, run_id, step)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for mode in ('export', 'verify'):
        a = sub.add_parser(mode)
        a.add_argument('--expected-run-id', required=True)
        a.add_argument('--expected-step', type=int, required=True)
        if mode == 'export':
            a.add_argument('--compact-source', type=Path, required=True)
            a.add_argument('--out', type=Path, required=True)
        else:
            a.add_argument('--checkpoint', type=Path, required=True)
    a = p.parse_args()
    result = (publish(a.compact_source, a.out, a.expected_run_id, a.expected_step) if a.command == 'export'
              else verify_export(a.checkpoint, a.expected_run_id, a.expected_step))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
