"""Native fusion rollout adapter for the shared, seed-disjoint evaluation ledger."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2)


def main(a):
    cfg = json.loads(Path(os.environ['FUSION_CONFIG']).read_text())
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    skip = set(a.skip_seed)
    seeds = json.loads(Path(a.seed_file).read_text()) if a.seed_file else None
    if seeds is not None and (skip or len(seeds) != a.target or len(set(seeds)) != a.target
                              or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('Replay requires exactly target distinct nonnegative seeds and no skips')
    seed_index = 0
    candidate = a.seed_start
    valid = 0
    invalid = 0
    started = time.time()
    while valid < a.target:
        if seeds is None and candidate >= a.seed_end:
            raise RuntimeError('Candidate seed window exhausted')
        if seeds is not None:
            seed = seeds[seed_index]
            seed_index += 1
        else:
            seed = candidate
            candidate += 1
        if seed in skip:
            continue
        trial = out / 'trials' / f'seed-{seed:07d}'
        trial.parent.mkdir(exist_ok=True)
        # The existing reviewed rollout preserves native action execution and
        # one RGB/depth observation per action, with H32 and k24.
        command = [sys.executable, '-B', '-u', str(Path(__file__).parent/'rollout.py'),
                   '--robotwin', cfg['sim_root'], '--out', str(trial), '--task', a.task,
                   '--config', 'demo_'+a.setting, '--seed', str(seed),
                   '--max-expert-attempts', '1', '--port', str(a.port)]
        env = dict(os.environ)
        with trial.with_suffix('.log').open('x') as log:
            child = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=float(cfg.get('episode_timeout_s', 3600)))
        receipt = json.loads((trial/'rollout.json').read_text()) if (trial/'rollout.json').exists() else {}
        if child.returncode == 0 and receipt.get('status') == 'EPISODE_COMPLETE':
            result = dict(status='valid', task=a.task, setting=a.setting, seed=seed,
                          episode_index=a.episode_offset+valid, success=int(receipt['success']),
                          checkpoint='fusion_port_v3_step500', checkpoint_sha256=cfg['checkpoint_sha256'],
                          H=32, k=24, flow_steps=10, precision='checkpoint_native_mixed_precision',
                          depth_source='simulator_ground_truth', policy_seed_rule='candidate_seed+chunk_index',
                          scene_sha256=receipt.get('scene_sha256'), instruction=receipt.get('instruction'),
                          expert_success=True, receipt=str(trial/'rollout.json'),
                          episode_steps=receipt.get('actions_executed'),
                          step_limit=receipt.get('native_step_limit'),
                          screen_invalid_before=invalid, wall_time_s=receipt.get('elapsed_s'))
            write(out/f'{valid:05d}.json', result)
            valid += 1
        elif ('Bounded expert precheck found no feasible episode' in receipt.get('error', '')
              and not receipt.get('actions_executed')):
            write(out/'screening'/f'{seed:05d}.json', dict(status='invalid_env', seed=seed,
                  receipt=str(trial/'rollout.json'), expert_attempts=receipt.get('expert_attempts')))
            invalid += 1
            if seeds is not None:
                raise RuntimeError('Archived accepted seed is no longer feasible; preserve and inspect, do not replace it')
        else:
            write(out/'runtime-errors'/f'{seed:05d}.json', dict(status='runtime_error', seed=seed,
                  returncode=child.returncode, receipt=str(trial/'rollout.json'), error=receipt.get('error')))
            raise RuntimeError(f'Fusion runtime failure on seed {seed}; preserved for review')
    write(out/'complete.json', dict(status='complete', valid=valid, target=a.target,
          invalid=invalid, runtime_errors=0, seconds=time.time()-started))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('task', 'setting', 'output'):
        p.add_argument('--'+key, required=True)
    for key in ('port', 'target', 'seed-start', 'seed-end'):
        p.add_argument('--'+key, type=int, required=True)
    p.add_argument('--max-seed', type=int)
    p.add_argument('--episode-offset', type=int, default=0)
    p.add_argument('--skip-seed', type=int, action='append', default=[])
    p.add_argument('--seed-file', help='Exact accepted seed list for archived-result replay')
    main(p.parse_args())
