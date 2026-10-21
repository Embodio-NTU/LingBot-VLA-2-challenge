"""Execute a registered owned job and preserve its exit evidence independently."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def run(path):
    spec=json.loads(Path(path).read_text())
    if socket.gethostname()!=spec['hostname']:raise ValueError('Job hostname mismatch')
    if os.getuid()!=spec['uid']:raise ValueError('Job account mismatch')
    for gpu in spec.get('gpus',[]):
        while subprocess.check_output(['nvidia-smi','--id',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            print('WAIT_REGISTERED_GPU',gpu,flush=True);time.sleep(30)
    start=datetime.now(timezone.utc).isoformat()
    with Path(spec['log']).open('xb') as stream:
        process=subprocess.Popen(spec['command'],cwd=spec['cwd'],env=dict(os.environ,**spec.get('env',{})),
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        exit_code=process.wait()
    record=dict(spec.get('metadata',{}),exit_code=exit_code,started_utc=start,
        finished_utc=datetime.now(timezone.utc).isoformat(),pid=process.pid,log=spec['log'],command=spec['command'])
    with Path(spec['result']).open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)
    if exit_code:raise SystemExit(exit_code)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True)
    run(parser.parse_args().spec)
