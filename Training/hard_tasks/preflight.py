"""Read-only hard-stage checkpoint/space check; never starts training."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from torch.distributed.checkpoint import FileSystemReader


def check(checkpoint, output_parent, expected_step=9500):
    size=0;parts={}
    for name in ('model','optimizer'):
        root=checkpoint/name;md=FileSystemReader(root).read_metadata()
        files={x.relative_path for x in md.storage_data.values()}
        if not files: raise ValueError('No DCP shards')
        for name2 in files:
            p=root/name2
            if not p.is_file() or not p.stat().st_size:raise ValueError('Missing/empty DCP shard: '+str(p))
            size+=p.stat().st_size
        parts[name]=len(files)
    for rank in range(8):
        state=torch.load(checkpoint/'extra_state'/f'extra_state_rank_{rank}.pt',map_location='cpu',weights_only=False)
        if state['global_step']!=expected_step or state['lr_scheduler']['last_epoch']!=expected_step:
            raise ValueError('Wrong checkpoint step')
        if state.get('scheduler_steps')!=50000:raise ValueError('Wrong scheduler horizon')
        for key in ('train_dataloader','torch_rng_state','cuda_rng_state','python_rng_state','numpy_rng_state'):
            if key not in state:raise ValueError('Expected V6 full state is missing '+key)
        if expected_step>9500 and not {'data_epoch','data_epoch_step'}<=state.keys():
            raise ValueError('Hard-stage continuation requires a saved data cursor')
    remaining_saves=sum(step>expected_step for step in (10000,10500,11000,11500))
    free=shutil.disk_usage(output_parent).free
    required=remaining_saves*size+210*1024**3
    report=dict(step=expected_step,shards=parts,checkpoint_bytes=size,remaining_saves=remaining_saves,
                output_free_bytes=free,conservative_required_bytes=required,space_ok=free>required)
    print(json.dumps(report,indent=2))
    if free<=required:raise ValueError('Choose a disk with space for new DCPs plus the 200 GiB training guard; retain old artifacts')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-parent',type=Path,required=True);p.add_argument('--expected-step',type=int,default=9500)
    a=p.parse_args();check(a.checkpoint,a.output_parent,a.expected_step)
