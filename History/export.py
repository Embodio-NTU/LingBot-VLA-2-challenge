"""Export a complete, locally trusted DCP into a new verified inference bundle."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from History.state_audit import fingerprint


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main(a):
    from lingbotvla.checkpoint.format_utils import dcp_to_torch_state_dict
    source, out = Path(a.checkpoint), Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    step = int(source.name.split('_')[-1])
    expected = {}
    for f in Path(a.base_weights).glob('*.safetensors'):
        with safe_open(f, framework='pt', device='cpu') as sf:
            expected.update({k:list(sf.get_slice(k).get_shape()) for k in sf.keys()})
    if len(expected) != 1708:
        raise ValueError('Unexpected official weight schema')
    proof = dict(source=str(source),step=step,parts={},extra_state=[])
    for part in ['model','optimizer']:
        files = list((source/part).glob('*.distcp'))
        if len(files)!=128 or not (source/part/'.metadata').is_file():
            raise ValueError(f'Incomplete DCP: {part}')
        proof['parts'][part] = dict(shards=len(files),bytes=sum(f.stat().st_size for f in files),
                                  metadata_sha256=digest(source/part/'.metadata'))
    extras = sorted((source/'extra_state').glob('*.pt'))
    if len(extras)!=8:
        raise ValueError('Complete checkpoint requires all 8 rank extra_states')
    history = None
    history_hash = None
    for f in extras:
        x=torch.load(f,map_location='cpu',weights_only=False)
        if x['global_step']!=step or x['lr_scheduler']['last_epoch']!=step:
            raise ValueError('Checkpoint step/scheduler mismatch')
        h=x.get('history')
        if h and h.get('policy') == 'visual10500_unramped_global_clean_subset_v1':
            h = h['history']
        if a.history != (h is not None):
            raise ValueError('History/control checkpoint mismatch')
        if h:
            if h['kind'] not in ('target','target_sparse96','target_v2') or h['updates']!=step-h.get('bootstrap_step',8000):
                raise ValueError('Wrong history kind/updates')
            common={k:h[k] for k in ['encoder','optimizer','updates','normalization_sha256','dropout','lr_multiplier','kind']}
            if h['kind']=='target_v2':
                common.update({key:h[key] for key in ('kinematics','warmup_steps','perturbation_version','injection_version')})
            hh=fingerprint(common)
            if history_hash is not None and hh!=history_hash:
                raise ValueError('History parameters/optimizer diverge between ranks')
            history_hash=hh;history=h
        proof['extra_state'].append(dict(file=f.name,sha256=digest(f),step=step))
    (out/'SOURCE_STRUCTURE.json').write_text(json.dumps(proof,indent=2)+'\n')
    sd=dcp_to_torch_state_dict(str(source))
    added = {key: list(value.shape) for key, value in sd.items() if '.input_perturbation.' in key}
    if added:
        suffixes = {key.split('.input_perturbation.', 1)[1]: shape for key, shape in added.items()}
        if suffixes != {'null_state': [55], 'mask_embedding': [2560],
                        'deepstack_masks.0': [2560], 'deepstack_masks.1': [2560], 'deepstack_masks.2': [2560]}:
            raise ValueError('Unexpected learned input perturbation schema')
        for key in added:
            sd.pop(key)
        proof['excluded_training_only_input_embeddings'] = added
    if {k:list(v.shape) for k,v in sd.items()}!=expected:
        raise ValueError('Export differs from complete base tensor schema')
    chunks=[];cur=[];size=0
    for k in sorted(sd):
        if not torch.isfinite(sd[k]).all():raise ValueError(f'Nonfinite checkpoint tensor {k}')
        n=sd[k].numel()*sd[k].element_size()
        if cur and size+n>4_000_000_000:chunks.append(cur);cur=[];size=0
        cur.append(k);size+=n
    if cur:chunks.append(cur)
    mapping={};checks=[]
    for i,keys in enumerate(chunks,1):
        name=f'model-{i:05d}-of-{len(chunks):05d}.safetensors'
        save_file({k:sd[k].contiguous() for k in keys},str(out/name),metadata={'format':'pt'})
        with safe_open(out/name,framework='pt',device='cpu') as f:
            for k in keys:
                if not torch.equal(f.get_tensor(k),sd[k]):raise ValueError(f'Export changed {k}')
        mapping.update({k:name for k in keys});checks.append(dict(file=name,sha256=digest(out/name),bytes=(out/name).stat().st_size))
    (out/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={},weight_map=mapping)))
    if history:
        # Keep outside *.safetensors so the strict base loader cannot confuse it.
        torch.save(history,out/'history.pt')
        proof['history'] = dict(sha256=digest(out/'history.pt'),common_rank_fingerprint=history_hash,
                               normalization_sha256=history['normalization_sha256'])
    proof.update(tensors=len(sd),shards=checks,export_tensor_exact_match=True,seconds=time.time()-start)
    (out/'VERIFIED.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('EXPORT_READY',json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['checkpoint','base-weights','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--history',action='store_true')
    main(p.parse_args())
