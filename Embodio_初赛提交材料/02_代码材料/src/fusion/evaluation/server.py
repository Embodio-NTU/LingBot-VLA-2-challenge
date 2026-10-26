"""One fusion policy per GPU, one active simulator session, native H32/k24 inference."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback


def bind_fusion_runtime(policy):
    """Supply the declaration used by the checkpoint's shared prefix preprocessor."""
    topology = policy.receipt['topology']
    if topology != 'segment_residual_v3' or policy.adapter.topology != topology:
        raise ValueError('Loaded fusion topology does not match the adapter')
    if hasattr(policy, 'topology') and policy.topology != topology:
        raise ValueError('Existing evaluation topology differs from the checkpoint')
    policy.topology = topology
    policy.receipt['eval_runtime_bindings'] = dict(topology=topology,
        source='verified checkpoint and loaded adapter; S1Runtime.prefix_inputs declaration')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--port', type=int, required=True)
    a = p.parse_args()
    root = Path(a.runtime).resolve()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cache = Path(os.environ.get('XDG_CACHE_HOME', str(out/'cache')))
    (cache/'torch/kernels').mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(Path(__file__).parent), str(root/'PrismWAMPort/evaluation/c2r500_gt'),
                   str(root/'PrismWAMPort'), str(root/'PrismWAM/src')]
    import numpy as np
    import torch
    from eval_rpc import receive, send
    from s1_eval_policy import S1EvalPolicy
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    policy = S1EvalPolicy(root, Path(a.checkpoint))
    bind_fusion_runtime(policy)
    receipt = dict(policy.receipt, status='READY', load_seconds=time.time()-started,
                   load_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   load_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   action_horizon=32, execute_steps=24, flow_steps=10, max_sim_workers=1)
    (out/'load.json').write_text(json.dumps(receipt, indent=2))
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('127.0.0.1', a.port))
        server.listen(1)
        (out/'ready.json').write_text(json.dumps(receipt, indent=2))
        print('FUSION_SERVER_READY', flush=True)
        episode = 0
        with (out/'inference.jsonl').open('x', buffering=1) as trace:
            while True:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(1200)
                    reset = False
                    try:
                        while True:
                            data = receive(conn)
                            op = str(data.pop('op'))
                            if op == 'reset':
                                if reset:
                                    raise ValueError('Repeated reset within one episode')
                                policy.reset(); reset = True
                                send(conn, status=np.array('ok'))
                            elif op == 'observe':
                                if not reset:
                                    raise ValueError('Episode reset required')
                                policy.observe(data['rgb'], data['intrinsics'], data['state'],
                                               str(data['instruction']), int(data['step']), data['depth_m'])
                                send(conn, status=np.array('ok'))
                            elif op == 'predict':
                                if not reset:
                                    raise ValueError('Episode reset required')
                                actions, metric = policy.predict(seed=int(data['seed']))
                                trace.write(json.dumps(dict(metric, episode=episode))+'\n')
                                send(conn, status=np.array('ok'), actions=actions, metric=np.array(json.dumps(metric)))
                            elif op == 'finish':
                                send(conn, status=np.array('ok')); break
                            else:
                                raise ValueError('Unexpected RPC operation')
                    except EOFError:
                        pass
                    except Exception as exc:
                        trace.write(json.dumps(dict(event='runtime_error', episode=episode, error=repr(exc)))+'\n')
                        traceback.print_exc()
                        try:
                            send(conn, status=np.array('error'), error=np.array(repr(exc)))
                        except OSError:
                            pass
                    finally:
                        policy.reset(); episode += 1


if __name__ == '__main__':
    main()
