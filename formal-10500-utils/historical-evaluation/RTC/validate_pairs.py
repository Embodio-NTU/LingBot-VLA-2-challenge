"""Real-network gate using frozen consecutive observations, never synthetic pairs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from RTC.chunks import ActionCodec, align_remaining, block_hash
from RTC.recording import INPUT_KEYS
from RTC.runtime import load_baseline, model_inputs, sha
from RTC.sampler import RTCConfig, overlap_weights, sample_actions, sample_original


def main(a):
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    fixtures = Path(a.fixtures)
    if sha(fixtures) != a.fixture_sha256:
        raise ValueError('Fixture manifest mismatch')
    frozen = json.loads(fixtures.read_text())
    base = load_baseline(a.deployment, a.source)
    codec = ActionCodec(base.vla.feature_transform, sha(Path(a.deployment)/'configs/robotwin_norm.json'))
    active = codec.active_mask.to('cuda')
    cfg = RTCConfig(beta=a.beta, alpha=1, d=0)
    rows = (output/'pairs.jsonl').open('x', buffering=1)
    log = (output/'steps.jsonl').open('x', buffering=1)
    count = 0
    for index, pair in enumerate(frozen['pairs']):
        if index % a.shards != a.shard:
            continue
        if (output.parent/'STOP').exists():
            raise RuntimeError('Another shard encountered nonfinite guidance')
        arrays, metadata = {}, {}
        for which, info in pair['files'].items():
            if sha(info['path']) != info['sha256'] or sha(info['metadata_path']) != info['metadata_sha256']:
                raise ValueError('Frozen captured array changed')
            with np.load(info['path'], allow_pickle=False) as f:
                arrays[which] = {k:f[k] for k in f.files}
            metadata[which] = json.loads(Path(info['metadata_path']).read_text())
        first, second = arrays['first'], arrays['second']
        e = pair['executed']
        if int(second['step'])-int(first['step']) != e:
            raise ValueError('Consecutive inference step alignment failed')
        if block_hash(first['actions']) != metadata['first']['block']['sent_sha256']:
            raise ValueError('First block was not the exact dispatched block')
        if block_hash(second['noise']) != metadata['second']['noise_sha256']:
            raise ValueError('Noise hash mismatch')
        previous = codec.normalize(first['actions'])
        roundtrip = float((previous[:, codec.active_mask]-torch.from_numpy(first['normalized'])[:, codec.active_mask]).abs().max())
        if roundtrip > 2e-6:
            raise ValueError('Cached normalized target not reversible')
        target, length = align_remaining(previous.unsqueeze(0).cuda(), e)
        weights = overlap_weights(50, e, active, cfg)
        request = {key:second[key] for key in INPUT_KEYS}
        request.update({'observation.state':second['state'], 'task':pair['instruction']})
        applied = base._prepare_model_input(request)
        inputs = model_inputs(base, applied)
        noise = torch.from_numpy(second['noise']).cuda().bfloat16()
        result = dict(pair_index=index, episode_id=pair['episode_id'], task=pair['task'],
            setting=pair['setting'], seed=pair['seed'], executed=e, beta=a.beta,
            roundtrip_max=roundtrip, metrics={})
        for kind in ('original', 'grad_zero', 'rtc'):
            records = []
            start = time.monotonic()
            try:
                if kind == 'original':
                    z = sample_original(base.vla.model, inputs, noise, active, records)
                else:
                    z = sample_actions(base.vla.model, **inputs, noise=noise, target=target,
                        weights=weights, beta=a.beta if kind == 'rtc' else 0.,
                        grad_kernel=True, active_mask=active, records=records)
            except Exception as exc:
                log.write(json.dumps(dict(pair_index=index, kind=kind, error=repr(exc),
                    failed_step=getattr(exc, 'record', None)))+'\n')
                if isinstance(exc, FloatingPointError):
                    (output.parent/'STOP').touch(exist_ok=True)
                raise
            diff = (z-target).float().squeeze(0)
            squared = diff.square()
            physical = base._unapply_batched_actions([applied], z.float().cpu())[codec.key][0]
            physical_diff = physical[:length]-first['actions'][e:]
            result['metrics'][kind] = dict(
                weighted_mse=float((weights*squared).sum()/weights.sum()),
                unweighted_mse=float(squared[:length, active].mean()),
                boundary_rmse=float(squared[0, active].mean().sqrt()),
                arm_mse=float(squared[:length, :12].mean()),
                gripper_mse=float(squared[:length, 28:30].mean()),
                physical_arm_boundary_rmse=float(np.sqrt(np.mean(physical_diff[0, [*range(6), *range(7, 13)]]**2))),
                physical_gripper_boundary_rmse=float(np.sqrt(np.mean(physical_diff[0, [6,13]]**2))),
                seconds=time.monotonic()-start)
            log.write(json.dumps(dict(pair_index=index, kind=kind, steps=records))+'\n')
        rows.write(json.dumps(result)+'\n')
        count += 1
        print('PAIR', index, pair['task'], pair['setting'], result['metrics']['rtc']['weighted_mse'], flush=True)
    rows.close()
    log.close()
    (output/'complete.json').write_text(json.dumps(dict(pairs=count, beta=a.beta,
        fixture_sha256=a.fixture_sha256, shard=a.shard, shards=a.shards)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('deployment', 'source', 'fixtures', 'fixture-sha256', 'output'):
        p.add_argument('--'+k, required=True)
    p.add_argument('--beta', type=float, default=5)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    main(p.parse_args())
