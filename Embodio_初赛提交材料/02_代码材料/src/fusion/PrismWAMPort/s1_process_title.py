"""Courtesy process title; PID/run-token ownership is independent of this name."""
import os
from pathlib import Path

TITLE = 'Flexible training (stops upon any other process)'


def set_training_title():
    # setproctitle normally borrows environment storage; preserve the run token
    # in /proc/PID/environ used by the supervisor. argv has ample title space.
    os.environ['SPT_NOENV'] = '1'
    receipt = {'requested': TITLE, 'pid': os.getpid(), 'backend': None, 'exact': False}
    try:
        import setproctitle
        setproctitle.setproctitle(TITLE)
        receipt.update(backend='setproctitle', version=setproctitle.__version__,
                       actual=setproctitle.getproctitle())
        receipt['exact'] = receipt['actual'] == TITLE
    except ImportError:
        receipt['limitation'] = 'setproctitle unavailable; original process name retained'
    token = os.environ.get('S1_ATTEMPT_TOKEN')
    if token:
        receipt['ownership_token_preserved'] = ('S1_ATTEMPT_TOKEN='+token).encode() in (
            Path('/proc')/str(os.getpid())/'environ').read_bytes().split(b'\0')
        if not receipt['ownership_token_preserved']:
            raise RuntimeError('Process title damaged ownership environment; refusing training')
    return receipt
