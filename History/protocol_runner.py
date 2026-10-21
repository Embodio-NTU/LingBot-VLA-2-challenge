"""Own-process-only launch/cleanup of the actual dual-injection server test."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def main(args):
    root=Path(args.stage_a);repo=Path(args.repo)
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
    weights=root/'history8050_export'
    command=[sys.executable,'-m','History.evaluation.server','--work-dir',str(root/'protocol_server'),
        '--config',args.config,'--robot-config',str(repo/'Training/data/robotwin.yaml'),
        '--norm',str(repo/'Training/data/normalization.json'),'--weights',str(weights),
        '--history',str(weights/'history.pt'),'--label','history8050','--port',str(port)]
    with (root/'protocol_server.log').open('xb') as stream:
        server=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for attempt in range(180):
            if server.poll() is not None:raise RuntimeError('Acceptance server exited before readiness')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.status==200:break
            except Exception:pass
            time.sleep(5)
        else:raise TimeoutError('Acceptance server readiness timeout')
        subprocess.run([sys.executable,'-m','History.evaluation.smoke_protocol','--port',str(port),
            '--cache',args.cache,'--output',str(root/'protocol'),'--kind','target_v2'],check=True)
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('stage-a','repo','config','cache'):parser.add_argument('--'+name,required=True)
    main(parser.parse_args())
