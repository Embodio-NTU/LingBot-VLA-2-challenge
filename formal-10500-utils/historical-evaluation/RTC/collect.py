"""Fetch small immutable metadata exports; videos and model assets stay on workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess


def collect(dispatch, output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    info = json.loads((Path(dispatch)/'dispatch.json').read_text())
    def fetch(record):
        host, run = record['host'], record['run']
        config = json.loads((Path(dispatch)/host/'node.json').read_text())
        python = str(Path(config['model_env'])/'bin/python')
        # Use the export implementation shipped with the immutable worker code.
        script = ('import sys,json,os;sys.path.insert(0,'+repr(run)+');'
                  'from RTC.report import export_node;'
                  'from pathlib import Path;'
                  'data=export_node('+repr(run)+');'
                  'c=json.loads((Path('+repr(run)+')/"controller.json").read_text());'
                  'cmd=Path("/proc/"+str(c["pid"])+"/cmdline");'
                  'data.update(controller_alive=cmd.exists() and '+repr(run)+' in '
                  'cmd.read_bytes().decode(errors="replace"),'
                  'stop_requested=(Path('+repr(run)+')/"STOP").exists(),'
                  'local_free_bytes=os.statvfs("/var/tmp").f_bavail*os.statvfs("/var/tmp").f_frsize);'
                  'print(json.dumps(data))')
        raw = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', host,
                                      shlex.quote(python)+' -B -c '+shlex.quote(script)], timeout=120)
        data = json.loads(raw)
        if data['run'] != run or data['expected'] != record['jobs']:
            raise ValueError('Export run or planned count changed')
        data.update(ssh_host=host, worker_hostname=record['hostname'])
        path = root/(host+'.json')
        with path.open('x') as f:
            json.dump(data, f)
        return path
    with ThreadPoolExecutor(max_workers=len(info['nodes'])) as pool:
        paths = list(pool.map(fetch, info['nodes']))
    return paths


def job_key(row):
    return tuple(row[k] for k in ('checkpoint','condition','k','beta','alpha','d',
                                  'task','setting','seed'))


def validate_plan(plan, exports, require_complete=True):
    """Check global coverage independently of worker-local completion markers."""
    expected = {job_key(j): j for j in plan}
    if len(expected) != len(plan):
        raise ValueError('Duplicate global planned identity')
    actual = {}
    rows = []
    for path in exports:
        data = json.loads(Path(path).read_text())
        for row in data['rows']:
            key = job_key(row)
            if key in actual or key not in expected:
                raise ValueError('Duplicate or unplanned completed job')
            job = expected[key]
            if any(row[k] != job[k] for k in ('stage','episode_index','case_sha256',
                                              'seed_manifest_sha256')):
                raise ValueError('Completed job differs from frozen global plan')
            actual[key] = row
            rows.append(row)
    missing = sorted(set(expected)-set(actual))
    if require_complete and missing:
        raise ValueError(f'Incomplete global stage: {len(missing)} missing')
    return rows, [expected[k] for k in missing]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dispatch', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    print(json.dumps([str(x) for x in collect(a.dispatch, a.output)]))
