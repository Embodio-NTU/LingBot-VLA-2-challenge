"""Bounded-memory DCP extraction with explicit retained/excluded tensor manifest.

FP32 originals are preserved in the DCP. Each saved BF16 runtime tensor is
verified against an explicit BF16 conversion, with source and runtime hashes.
This is NOT numerical prefix-parity evidence; the runtime test is separate.
"""
import argparse, hashlib, json, math
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict


def included(key):
    key=key.removeprefix('state.model.model.')
    return (key.startswith('qwenvl_with_expert.qwenvl.') or
            key.startswith('input_perturbation.') or
            key.startswith('current_shared_task_proj.') or
            key.startswith('future_shared_task_proj.') or
            key in {'depth_align_embs','future_depth_align_embs','current_video_align_embs','future_video_align_embs'})


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True)
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    reader=FileSystemReader(Path(args.checkpoint)/'model'); metadata=reader.read_metadata()
    manifest={'format':'lingbot10500_prefix_bf16_v1','checkpoint':args.checkpoint,
              'source_tensor_count':len(metadata.state_dict_metadata),'retained':[],'excluded':[]}
    for index,(key,meta) in enumerate(metadata.state_dict_metadata.items()):
        name=key.removeprefix('state.model.')
        if not included(key):
            manifest['excluded'].append({'key':name,'shape':list(meta.size),
                'reason':'outside prefix: action expert/projection or auxiliary prediction head'})
            continue
        tensor=torch.empty(meta.size,dtype=meta.properties.dtype)
        nested={'state':{'model':{name:tensor}}}
        _load_state_dict(nested,storage_reader=reader,planner=DefaultLoadPlanner(),no_dist=True)
        assert torch.isfinite(tensor).all(),name
        converted=tensor.to(torch.bfloat16)
        filename=f'tensor_{index:04d}.safetensors'
        save_file({name:converted},str(out/filename))
        assert torch.equal(load_file(str(out/filename))[name],converted)
        record={'key':name,'shape':list(tensor.shape),'source_dtype':str(tensor.dtype),
                'source_sha256':digest(tensor),'runtime_dtype':'torch.bfloat16',
                'runtime_sha256':digest(converted),'file':filename,
                'conversion_exact_in_fp32':torch.equal(converted.float(),tensor)}
        manifest['retained'].append(record)
        del tensor, converted, nested
        if index%25==0: print(index,name,flush=True)
        (out/'manifest.partial.json').write_text(json.dumps(manifest,indent=2))
    assert len(manifest['retained'])+len(manifest['excluded'])==1713
    assert sum('input_perturbation' in x['key'] for x in manifest['retained'])==5
    manifest['status']='extracted; numerical prefix parity pending'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('DONE',len(manifest['retained']),len(manifest['excluded']),flush=True)


if __name__=='__main__': main()
