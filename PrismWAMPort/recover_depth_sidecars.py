"""Recover fully published raw sidecars whose receipt write was interrupted."""
import json,os,time
from pathlib import Path
import torch
from s1_logic import sha256


def recover_sidecars(out,release_manifest):
    out=Path(out);manifest=json.loads(Path(release_manifest).read_text())
    expected={(x['task'],x['episode']):x['sha256'] for x in manifest['episodes']}
    recipe_hash=sha256(out/'recipe.json');recovered=[]
    for final in out.glob('*/episode*.pt'):
        task=final.parent.name;episode=int(final.stem.removeprefix('episode'));receipt=final.with_suffix('.json')
        if receipt.exists():continue
        payload=torch.load(final,weights_only=True,map_location='cpu',mmap=True)
        if payload['source_sha256']!=expected[(task,episode)] or payload['recipe_sha256']!=recipe_hash or payload['units']!='meters' or payload['target_kind']!='raw_rgb_teacher_metric_depth':
            raise ValueError('Unreceipted sidecar provenance differs; preserved: '+str(final))
        depth=payload['depth_m'];frames=payload['frames']
        if depth.shape!=(3,len(frames),240,320) or frames!=list(range(len(frames))) or depth.dtype!=torch.float16:
            raise ValueError('Unreceipted sidecar shape/dtype differs; preserved')
        if not torch.isfinite(depth).all() or (depth<=0).any():raise ValueError('Invalid unreceipted depth; preserved')
        quantiles=[float(depth.min()),*torch.quantile(depth.flatten()[::64].float(),torch.tensor([.01,.5,.99])).tolist(),float(depth.max())]
        item={'task':task,'episode':episode,'frames':len(frames),'views':len(frames)*3,'output':str(final),
              'output_sha256':sha256(final),'source_sha256':payload['source_sha256'],'recipe_sha256':recipe_hash,
              'depth_quantiles_m':quantiles,'middle_quantiles_sampling_stride':64,'sensible_depth_median':.05<quantiles[2]<10,
              'output_bytes':final.stat().st_size,'recovered_after_receipt_interruption':True}
        pending=receipt.with_name(receipt.name+f'.recover.{time.time_ns()}')
        with open(pending,'x') as f:json.dump(item,f,indent=2);f.flush();os.fsync(f.fileno())
        os.rename(pending,receipt);fd=os.open(final.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd);recovered.append(str(final))
    return recovered
