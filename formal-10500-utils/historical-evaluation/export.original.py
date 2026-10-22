"""Export one full hard-stage DCP to the reviewed deployment safetensors layout.

The training-only input perturbation vectors (A null state, B mask embeddings)
are identity in eval mode and absent from the native inference model, whose
strict loader rejects extra keys. They are excluded and recorded separately;
every remaining tensor must match the base model's 1708 keys and shapes.
"""
import argparse, gc, hashlib, json, re, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from lingbotvla.checkpoint.format_utils import dcp_to_torch_state_dict

BASE = Path('/media/home/chenyuhong/lingbot/models/lingbot-vla-v2-6b')
PERTURBATION = re.compile(r'(.+\.)?input_perturbation\.(null_state|mask_embedding|deepstack_masks\.\d+)')


def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda: s.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main(a):
    source, dest = Path(a.source).resolve(), Path(a.dest)
    expected = {}
    for f in BASE.glob('*.safetensors'):
        with safe_open(f, framework='pt', device='cpu') as h:
            expected.update({k: list(h.get_slice(k).get_shape()) for k in h.keys()})
    assert len(expected) == 1708, len(expected)
    dest.mkdir(parents=True, exist_ok=False)
    t = time.time()
    proof = {}
    for part in ['model', 'optimizer']:
        files = list((source / part).glob('*.distcp'))
        assert len(files) == 128 and (source / part / '.metadata').is_file(), part
        proof[part] = dict(shards=len(files), bytes=sum(f.stat().st_size for f in files),
                           metadata_sha256=digest(source / part / '.metadata'))
    extra = sorted((source / 'extra_state').glob('*.pt'))
    assert len(extra) == 8
    proof['extra_state'] = []
    for f in extra:
        x = torch.load(f, map_location='cpu', weights_only=False)
        recorded = x.get('global_step', x.get('step'))
        assert recorded == a.step, (f, recorded)
        assert x['lr_scheduler']['last_epoch'] == a.step, f
        proof['extra_state'].append(dict(file=f.name, step=recorded, keys=sorted(x),
                                         data_epoch=x.get('data_epoch'), data_epoch_step=x.get('data_epoch_step'),
                                         sha256=digest(f)))
    (dest / 'SOURCE_STRUCTURE.json').write_text(json.dumps(proof, indent=2))
    print('EXPORT_START', source, flush=True)

    sd = dcp_to_torch_state_dict(str(source))
    excluded = sorted(k for k in sd if PERTURBATION.fullmatch(k))
    kept = {k: v for k, v in sd.items() if k not in excluded}
    assert excluded, 'No input perturbation vectors found; wrong checkpoint?'
    assert {k: list(v.shape) for k, v in kept.items()} == expected, \
        sorted(set(kept) ^ set(expected))[:20]
    perturbation = {k: dict(shape=list(sd[k].shape), dtype=str(sd[k].dtype),
                            l2=float(sd[k].float().norm()), finite=bool(torch.isfinite(sd[k]).all()))
                    for k in excluded}
    assert all(v['finite'] for v in perturbation.values())
    (dest / 'EXCLUDED_INPUT_PERTURBATION.json').write_text(json.dumps(dict(
        reason='training-only; identity when module.training is False; not in native inference model',
        tensors=perturbation), indent=2))
    del sd

    chunks, cur, size = [], [], 0
    for k in sorted(kept):
        assert torch.isfinite(kept[k]).all(), k
        n = kept[k].numel() * kept[k].element_size()
        if cur and size + n > 4_000_000_000:
            chunks.append(cur); cur, size = [], 0
        cur.append(k); size += n
    if cur:
        chunks.append(cur)
    mapping, checks = {}, []
    for i, keys in enumerate(chunks, 1):
        name = f'model-{i:05d}-of-{len(chunks):05d}.safetensors'
        save_file({k: kept[k].contiguous() for k in keys}, str(dest / name), metadata={'format': 'pt'})
        with safe_open(dest / name, framework='pt', device='cpu') as f:
            assert set(f.keys()) == set(keys), name
            for k in keys:
                assert torch.equal(f.get_tensor(k), kept[k]), k
        mapping.update({k: name for k in keys})
        checks.append(dict(file=name, bytes=(dest / name).stat().st_size, sha256=digest(dest / name)))
    (dest / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': mapping}))
    r = dict(label=dest.name, source=str(source), step=a.step, tensors=len(kept),
             excluded_input_perturbation=len(excluded), shards=checks, keys_shapes_match=True,
             all_finite=True, export_tensor_exact_match=True, seconds=time.time() - t)
    (dest / 'VERIFIED.json').write_text(json.dumps(r, indent=2))
    (dest / 'SOURCE_MATCH.json').write_text(json.dumps(r))
    print('EXPORT_READY', dest, r['tensors'], r['excluded_input_perturbation'], round(r['seconds']), flush=True)
    gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--dest', required=True, help='New deployment/models/<label> directory')
    p.add_argument('--step', type=int, required=True)
    main(p.parse_args())
