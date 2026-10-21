"""Gate the sparse-memory continuation using immutable real-model evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from History.train_watchdog import complete_checkpoint, read_metrics


def batch_fingerprints(log):
    return {(int(rank),int(step)):(digest,rng) for rank,step,digest,rng in re.findall(
        r'FULL_BATCH_FINGERPRINT rank=(\d+) step=(\d+) sha256=([a-f0-9]+) cuda_rng=([a-f0-9]+)',log)}


def verify(root):
    root=Path(root)
    proof={}
    for precision in ('bf16','fp32'):
        result=json.loads((root/f'identity_{precision}/result.json').read_text())
        if not result['passed'] or result['history_spec']['kind']!='target_v2':
            raise ValueError('Real8k sparse identity failed')
        if not result.get('gates_forced_zero'):raise ValueError('Dual injection identity requires zero gates')
        proof['identity_'+precision]=result
    arms={}
    for arm in ('history','control'):
        attempt=json.loads((root/f'{arm}_attempt.json').read_text())
        run=Path(attempt['run'])
        log=Path(attempt['log']).read_text()
        metrics=read_metrics(run)
        if set(metrics)!=set(range(8001,8051)) or attempt['exit_code']!=0:
            raise ValueError('Need exactly50 successful initial updates per arm')
        checkpoint=run/'output/checkpoints/global_step_8050'
        if not complete_checkpoint(checkpoint):
            raise ValueError('Initial8050 checkpoint incomplete')
        fingerprints=batch_fingerprints(log)
        if set(fingerprints)!={(rank,step) for rank in range(8) for step in (8001,8002,8003)}:
            raise ValueError('Missing bootstrap full-batch/RNG fingerprints')
        probes=[]
        for repeat in (1,2):
            log=(root/f'{arm}_restore{repeat}.log').read_text()
            if 'RESUME_PROBE_ONLY_PASSED' not in log:
                raise ValueError('Full checkpoint restore probe failed')
            if len(re.findall(r'STRICT_RNG_CONTENT_RESTORED rank=\d',log))!=8:
                raise ValueError('Missing rank RNG restore evidence')
            if arm=='history' and len(re.findall(r'STRICT_HISTORY_CONTENT_RESTORED rank=\d',log))!=8:
                raise ValueError('Missing history optimizer/weights/RNG restore evidence')
            observed=batch_fingerprints(log)
            if set(observed)!={(rank,step) for rank in range(8) for step in (8051,8052,8053)}:
                raise ValueError('Missing restore full-batch fingerprints')
            probes.append(observed)
        if probes[0]!=probes[1]:
            raise ValueError('Restore probes differ in batch or CUDA RNG')
        arms[arm]=dict(fingerprints=fingerprints,probes=probes[0],checkpoint=str(checkpoint))
        if arm=='history':
            gradients=[]
            for rank in range(8):
                rows=[json.loads(line) for line in (run/f'output/history_rank{rank}.jsonl').read_text().splitlines()]
                final=rows[-1]
                if len(rows)!=50 or final['step']!=8050 or final['output_weight_norm']<=0:
                    raise ValueError('History output failed to start')
                if not all(value>0 for value in final['grad_norms'].values()):
                    raise ValueError('History gradient failed to start')
                if not all(value>0 for value in final['parameter_update_norms'].values()):
                    raise ValueError('History gates/projections did not update')
                ratios=[micro['history/residual_ratio_mean'] for micro in final['micro_batches']]
                gradients.append(dict(rank=rank,grad_norms=final['grad_norms'],output_weight_norm=final['output_weight_norm'],gates=final['gates'],
                    residual_ratio_mean=sum(ratios)/len(ratios)))
            proof['gradient50']=gradients
    if arms['history']['fingerprints']!=arms['control']['fingerprints']:
        raise ValueError('History/control bootstrap batches or RNG differ')
    if arms['history']['probes']!=arms['control']['probes']:
        raise ValueError('History/control resumed batches or RNG differ')
    protocol=json.loads((root/'protocol/result.json').read_text())
    if not protocol['passed']:raise ValueError('Live server protocol failed')
    for name in ('fk','information_probe','compiled_metrics'):
        evidence=json.loads((root/f'{name}_evidence.json').read_text())
        if not evidence['passed']:raise ValueError(f'{name} acceptance failed')
        proof[name]=evidence
    proof.update(passed=True,bootstrap_pairs=24,restore_pairs=24,probe_updates=0,accepted_training_updates=50,
        protocol=protocol,checkpoints={arm:values['checkpoint'] for arm,values in arms.items()})
    proof['evidence_sha256']={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.glob('*.log')}
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=verify(args.root)
    with Path(args.output).open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))
