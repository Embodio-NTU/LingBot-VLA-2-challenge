"""Freeze complete real consecutive pairs before any RTC outcome is observed."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(a):
    run = Path(a.run).resolve()
    runs = [run]+[Path(p).resolve() for p in a.supplement]
    expected = json.loads((run/'jobs.json').read_text())
    identity = lambda r: (r['task'], r['setting'], r['seed'])
    planned = {identity(r) for r in expected}
    jobdirs = {}
    for source in runs:
        complete = json.loads((source/'complete.json').read_text())
        for jobdir in sorted((source/'jobs').iterdir()):
            result = json.loads((jobdir/'result.json').read_text())
            key = identity(result)
            if key not in planned or key in jobdirs:
                raise ValueError('Unexpected or duplicate fixture episode')
            jobdirs[key] = jobdir
    if set(jobdirs) != planned:
        raise ValueError('Capture incomplete across drained and supplemental runs')
    episodes, pairs = [], []
    for key, jobdir in sorted(jobdirs.items()):
        r = json.loads((jobdir/'result.json').read_text())
        if r['status'] != 'valid' or r['condition'] != 'original' or not r['capture_rgb']:
            raise ValueError(f'Fixture episode not complete original baseline: {jobdir}')
        raw = json.loads((jobdir/'pairs.json').read_text())
        # Uniform index quantiles including both ends, selected without seeing
        # RTC errors or success/failure. Preserve every pair as provenance.
        if not raw:
            raise ValueError('Episode contains no real consecutive pair')
        n = min(a.max_pairs, len(raw))
        indices = (list(range(len(raw))) if n == len(raw) else
                   [round(i*(len(raw)-1)/(n-1)) for i in range(n)] if n > 1 else [0])
        eid = '/'.join(map(str, key))
        episode = dict(episode_id=eid, task=r['task'], setting=r['setting'], seed=r['seed'],
            job_dir=str(jobdir), result_sha256=sha(jobdir/'result.json'),
            instruction=r['instruction'], metadata=r['metadata'],
            case_sha256=r['case_sha256'], seed_manifest_sha256=r['seed_manifest_sha256'],
            available_pairs=len(raw), selected_indices=indices)
        episodes.append(episode)
        for index in indices:
            p = raw[index]
            files = {}
            for which in ('first', 'second'):
                path = jobdir/'artifacts/inference'/f'{p[which]:04d}.npz'
                meta = path.with_suffix('.json')
                m = json.loads(meta.read_text())
                if not m['raw_rgb']:
                    raise ValueError('Missing exact inference RGB')
                files[which] = dict(path=str(path), sha256=sha(path),
                    metadata_path=str(meta), metadata_sha256=sha(meta))
            pairs.append(dict(episode_id=eid, pair_index=index, task=r['task'],
                setting=r['setting'], seed=r['seed'], instruction=r['instruction'],
                executed=p['executed'], files=files))
    output = Path(a.output)
    with output.open('x') as f:
        json.dump(dict(version=1, frozen_utc=time.strftime('%FT%TZ', time.gmtime()),
            selection=f'All valid original capture episodes; up to {a.max_pairs} uniform pair-index quantiles per episode; no RTC outcomes used',
            episodes=episodes, pairs=pairs), f, indent=2)
    with output.with_suffix('.sha256').open('x') as f:
        f.write(f'{sha(output)}  {output.name}\n')
    output.chmod(0o444)
    output.with_suffix('.sha256').chmod(0o444)
    print('FIXTURES_FROZEN', len(episodes), len(pairs), sha(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--supplement', nargs='*', default=[])
    p.add_argument('--max-pairs', type=int, default=5)
    main(p.parse_args())
