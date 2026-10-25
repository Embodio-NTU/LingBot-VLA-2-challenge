#!/usr/bin/env python3
"""Build immutable clean-only memory sidecars and their normalization."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import h5py
import pyarrow.parquet as pq
from History.target_memory import ARM_INDICES, target_spec, target_windows
from History.memory import OFFSETS


def main(a):
    spec=target_spec(a.kind)
    manifest_bytes=Path(a.manifest).read_bytes();m=json.loads(manifest_bytes)
    if len(m['episodes'])!=2500 or not m['complete_2500']:raise ValueError('Require original2500 clean')
    out=Path(a.output);out.mkdir(exist_ok=False)
    sums=np.zeros(12);squares=np.zeros(12);count=0;rows=[]
    for task in m['tasks']:
        table=pq.read_table(Path(a.processed)/task/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action']).to_pydict()
        ei=np.asarray(table['episode_index']);fi=np.asarray(table['frame_index']);state=np.asarray(table['observation.state']);action=np.asarray(table['action'])
        side=np.zeros((len(ei),11,12),dtype=np.float32)
        valid=np.zeros((len(ei),10) if a.kind=='target_sparse96' else (len(ei),),bool)
        for episode in range(50):
            p=Path(a.raw)/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
            with h5py.File(p) as f:
                if f.attrs.get('validation_only',False):raise ValueError('Validation data forbidden')
                q=f['joint_action/vector'][:]
            indices=np.where(ei==episode)[0];t=fi[indices]
            if not np.array_equal(t,np.arange(len(q)-1)):raise ValueError('Unexpected clean frame indices')
            e=max(np.max(np.abs(state[indices]-q[t])),np.max(np.abs(action[indices]-q[t+1])))
            if e>1e-6:raise ValueError(f'Raw/processed mismatch {task}/{episode}: {e}')
            if a.kind=='target_sparse96':
                raw_tensor,frame_valid=target_windows(q[:,ARM_INDICES],t,kind=a.kind)
                raw=raw_tensor.numpy();frame_valid=frame_valid.numpy()
                side[indices]=raw;valid[indices]=frame_valid
                features=(raw[:,1:]-raw[:,:1])[frame_valid].astype(np.float64)
                eligible_count=int((frame_valid.sum(1)>=spec['min_valid']).sum())
            else:
                eligible=indices[t>=30];tt=t[t>=30]
                raw=q[np.concatenate([tt[:,None],tt[:,None]-np.array(OFFSETS)[None]],1)][...,ARM_INDICES]
                side[eligible]=raw;valid[eligible]=True
                features=(raw[:,1:]-raw[:,:1]).reshape(-1,12).astype(np.float64)
                eligible_count=len(tt)
            sums+=features.sum(0);squares+=(features**2).sum(0);count+=len(features)
            rows.append(dict(task=task,episode=episode,frames=len(t),valid=eligible_count,alignment_max_error=float(e),joint_array_sha256=hashlib.sha256(q.tobytes()).hexdigest()))
        np.save(out/f'{task}.npy',side);np.save(out/f'{task}.valid.npy',valid)
    mean=sums/count;std=np.sqrt(np.maximum(0,squares/count-mean**2)).clip(1e-6)
    stats=dict(kind=a.kind,meaning='relative commanded arm-joint trajectory memory; not measured motion',
        mean=np.r_[mean,np.zeros(6)].tolist(),std=np.r_[std,np.ones(6)].tolist(),padding_dims=list(range(12,18)),
        active_dims=12,arm_indices=list(ARM_INDICES),offsets=list(spec['offsets']),noise_std_rad=.002,
        age_scale=spec['age_scale'],input_dim=spec['input_dim'],min_valid=spec['min_valid'],
        normalization_valid_frame_slots=count,normalization_sampling='all_clean_frames_unweighted_valid_slots_only',
        total_training_frames=sum(x['frames'] for x in rows),eligible_training_frames=sum(row['valid'] for row in rows),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),episodes=rows)
    (out/'normalization.json').write_text(json.dumps(stats,indent=2)+'\n')
    print({k:v for k,v in stats.items() if k!='episodes'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--processed',required=True);p.add_argument('--raw',required=True);p.add_argument('--output',required=True)
    p.add_argument('--kind',choices=['target','target_sparse96'],default='target')
    main(p.parse_args())
