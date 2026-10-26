"""Exact name/slice sharding for full-prefix local resume checkpoints.

Model shards are independently transferable for inference. Optimizer shards and
runtime/RNG are additionally mandatory for exact training resume. No frozen
weights are serialized, no quantization/delta approximation is used.
"""
import json
from pathlib import Path
import torch

FORMAT = 'port_v3_split_resume_v1'
INDEX = 'state_index.json'
SHARD_BYTES = 256 * 1024**2


def write_shards(write, pending, kind, tensors, limit=SHARD_BYTES):
    inventory, files, payload, used = {}, {}, {}, 0
    def flush():
        nonlocal payload, used
        if not payload:
            return
        name = f'{kind}_{len(files):05d}.pt'
        write(pending, name, payload)
        files[name] = list(payload)
        payload, used = {}, 0
    for name, tensor in tensors.items():
        value = tensor.detach()
        if value.is_meta or not value.is_floating_point():
            raise ValueError('Expected materialized floating checkpoint tensor: '+name)
        if value.dtype not in (torch.float32, torch.float64):
            raise ValueError('Checkpoint tensor precision changed: '+name)
        flat = value.reshape(-1)
        item = inventory[name] = {'shape': list(value.shape), 'dtype': str(value.dtype), 'pieces': []}
        offset = 0
        while offset < flat.numel():
            capacity = (limit-used)//value.element_size()
            if not capacity:
                flush(); continue
            end = min(flat.numel(), offset+capacity)
            piece = flat[offset:end].cpu().clone()
            if not bool(torch.isfinite(piece).all()):
                raise ValueError('Nonfinite checkpoint tensor: '+name)
            key = str(len(payload)); file = f'{kind}_{len(files):05d}.pt'
            payload[key] = piece
            item['pieces'].append({'file': file, 'key': key, 'start': offset, 'end': end})
            used += piece.numel()*piece.element_size(); offset=end
    flush()
    return {'tensors': inventory, 'files': files}


def read_shards(path, index):
    result = {}
    expected = {}
    for name, item in index['tensors'].items():
        if item['dtype'] not in ('torch.float32','torch.float64'):
            raise ValueError('Unknown shard dtype')
        dtype = torch.float32 if item['dtype']=='torch.float32' else torch.float64
        value = result[name] = torch.empty(item['shape'],dtype=dtype)
        offset = 0
        for part in item['pieces']:
            if part['start']!=offset or not offset < part['end'] <= value.numel():
                raise ValueError('Overlapping/missing tensor slice: '+name)
            expected.setdefault(part['file'],{})[part['key']] = (name,part)
            offset = part['end']
        if offset != value.numel():raise ValueError('Incomplete tensor: '+name)
    if set(expected)!=set(index['files']):raise ValueError('Shard inventory differs')
    for file, parts in expected.items():
        if Path(file).name!=file or set(parts)!=set(index['files'][file]):
            raise ValueError('Invalid shard names/keys')
        payload=torch.load(Path(path)/file,map_location='cpu',weights_only=True)
        if set(payload)!=set(parts):raise ValueError('Unexpected shard payload')
        for key,(name,part) in parts.items():
            value=payload[key];out=result[name].view(-1)
            if value.dtype!=out.dtype or value.shape!=(part['end']-part['start'],) or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid shard tensor')
            out[part['start']:part['end']].copy_(value)
    return result


def required_files(path):
    index=json.loads((Path(path)/INDEX).read_text())
    if index['format']!=FORMAT:raise ValueError('Wrong sharded state format')
    files=[INDEX,'runtime.pt',*index['model']['files'],*index['adam']['files']]
    if len(set(files))!=len(files) or any(Path(x).name!=x for x in files):
        raise ValueError('Invalid sharded checkpoint inventory')
    return files


def write_state(write,pending,state):
    from s1_split import inference_state
    optim=state['optim'];step=optim['update'];master=optim['master'];adam=optim['optimizer']
    if optim['microstep'] or state['sampler']['cursor']!=step*1024:
        raise ValueError('Incomplete global update')
    names=list(master)
    ids=[i for g in adam['param_groups'] for i in g['params']]
    # Master ordering groups adapters before prefix, matching the optimizer.
    if len(ids)!=len(names) or len(set(ids))!=len(ids):raise ValueError('Adam mapping mismatch')
    unused=set(optim.get('unused') or [])
    if not unused<=set(names) or any(not n.startswith('prefix.') for n in unused):
        raise ValueError('Unexpected unused trainables')
    expected={ident for name,ident in zip(names,ids) if name not in unused} if step else set()
    if set(adam['state'])!=expected:raise ValueError('Missing/foreign Adam state')
    model=write_shards(write,pending,'model',master)
    tensors={}
    for name,ident in zip(names,ids):
        if ident not in adam['state']:continue
        item=adam['state'][ident]
        if set(item)!={'step','exp_avg','exp_avg_sq'} or float(item['step'])!=step:
            raise ValueError('Invalid Adam step/fields')
        for field in ('exp_avg','exp_avg_sq'):
            if item[field].shape!=master[name].shape or item[field].dtype!=torch.float32:
                raise ValueError('Invalid Adam moment: '+name)
        for field,value in item.items():tensors[f'{ident}/{field}']=value
    adam_index=write_shards(write,pending,'adam',tensors)
    inference=inference_state(optim['config'],step)
    write(pending,'runtime.pt',{'format':FORMAT,'optim_metadata':{k:v for k,v in optim.items() if k not in ('master','optimizer')},
        'parameter_names':names,'param_groups':adam['param_groups'],'sampler':state['sampler'],
        'augmentation':state['augmentation'],'inference':inference})
    index={'format':FORMAT,'model':model,'adam':adam_index}
    # Metadata itself is included in the owning checkpoint SHA256 manifest.
    from s1_elastic import atomic_json
    atomic_json(Path(pending)/INDEX,index)


def read_state(path,manifest,*,model_only=False):
    path=Path(path);index=json.loads((path/INDEX).read_text())
    runtime=torch.load(path/'runtime.pt',map_location='cpu',weights_only=False)
    if index['format']!=FORMAT or runtime['format']!=FORMAT or manifest['format']!=FORMAT:
        raise ValueError('Sharded state format mismatch')
    master=read_shards(path,index['model']);meta=runtime['optim_metadata']
    if list(master)!=runtime['parameter_names']:
        # JSON indexes are sorted atomically, so restore canonical optimizer order.
        if set(master)!=set(runtime['parameter_names']):raise ValueError('Model names differ')
        master={name:master[name] for name in runtime['parameter_names']}
    from s1_split import inference_state
    if meta['microstep'] or meta['update']!=manifest['step'] or runtime['sampler']['cursor']!=manifest['step']*1024:
        raise ValueError('Sharded update/cursor mismatch')
    if runtime['inference']!=inference_state(meta['config'],manifest['step']):raise ValueError('Gain/anchor schedule mismatch')
    state={'optim':dict(meta,master=master),'sampler':runtime['sampler'],'augmentation':runtime['augmentation'],'inference':runtime['inference']}
    if model_only:return state
    tensors=read_shards(path,index['adam']);adam={}
    for key,value in tensors.items():
        ident,field=key.split('/');adam.setdefault(int(ident),{})[field]=value
    ids=[i for g in runtime['param_groups'] for i in g['params']]
    unused=set(meta.get('unused') or [])
    expected={i for n,i in zip(runtime['parameter_names'],ids) if n not in unused} if manifest['step'] else set()
    if len(ids)!=len(master) or len(set(ids))!=len(ids) or set(adam)!=expected:raise ValueError('Adam inventory mismatch')
    for name,ident in zip(runtime['parameter_names'],ids):
        if ident not in adam:continue
        item=adam[ident]
        if set(item)!={'step','exp_avg','exp_avg_sq'} or float(item['step'])!=manifest['step']:
            raise ValueError('Adam step/fields differ')
        if any(item[k].shape!=master[name].shape or item[k].dtype!=torch.float32 for k in ('exp_avg','exp_avg_sq')):
            raise ValueError('Adam moment shape/dtype differs')
    state['optim']['optimizer']={'param_groups':runtime['param_groups'],'state':adam}
    return state
