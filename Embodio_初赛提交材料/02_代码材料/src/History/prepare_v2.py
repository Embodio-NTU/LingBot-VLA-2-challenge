"""Generate immutable v2 context, normalization and shared ambiguity weights."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from History.ambiguity import ambiguity_masks
from History.perturbations import DENSE_LENGTH
from History.target_memory import target_spec,target_windows,target_features
from History.kinematics import DualArmFK,urdf_kinematics
from History.gripper import switch_features


def main(args):
    manifest_bytes=Path(args.manifest).read_bytes()
    manifest=json.loads(manifest_bytes)
    if len(manifest['episodes'])!=2500 or not manifest['complete_2500']:
        raise ValueError('Require exactly2500 original clean demonstrations')
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    kinematics=urdf_kinematics(args.urdf,yaml.safe_load(Path(args.robot_config).read_text()))
    fk=DualArmFK(kinematics).eval()
    max_prefix_length=2+max(int(np.asarray(pq.read_table(Path(args.processed)/task/'data/chunk-000/file-000.parquet',
        columns=['frame_index'])['frame_index']).max()) for task in manifest['tasks'])
    sums=np.zeros((10,26));squares=np.zeros((10,26));slots=np.zeros(10,dtype=np.int64)
    minimum=np.full((10,26),np.inf);maximum=np.full((10,26),-np.inf)
    episodes=[];tasks=[];probe_rows=[];ambiguous_probes=[];closure_reference=[]
    probe_rng=np.random.default_rng(190042)
    probe_tasks={'click_bell','click_alarmclock','lift_pot','move_can_pot','press_stapler','stamp_seal'}
    global_start=0
    for task in manifest['tasks']:
        table=pq.read_table(Path(args.processed)/task/'data/chunk-000/file-000.parquet',
            columns=['episode_index','frame_index','observation.state','action']).to_pydict()
        episode_indices=np.asarray(table['episode_index']);frames=np.asarray(table['frame_index'])
        states=np.asarray(table['observation.state']);actions=np.asarray(table['action'])
        raw=np.zeros((len(frames),11,14),dtype=np.float32)
        valid=np.zeros((len(frames),10),dtype=bool)
        dense=np.lib.format.open_memmap(output/f'{task}.dense.npy',mode='w+',dtype=np.float32,shape=(len(frames),DENSE_LENGTH,14))
        marked=np.zeros((len(frames),4),dtype=bool)
        grippers=np.zeros((50,max_prefix_length,2),dtype=np.float32)
        global_features=np.zeros((len(frames),4),dtype=np.float32)
        for episode in range(50):
            path=Path(args.raw)/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
            with h5py.File(path) as stream:
                if stream.attrs.get('validation_only',False):raise ValueError('Validation targets cannot train')
                targets=stream['joint_action/vector'][:]
            indices=np.flatnonzero(episode_indices==episode);steps=frames[indices]
            if not np.array_equal(steps,np.arange(len(targets)-1)):
                raise ValueError('Unexpected clean episode indices')
            error=max(float(np.abs(states[indices]-targets[steps]).max()),float(np.abs(actions[indices]-targets[steps+1]).max()))
            if error>1e-6:raise ValueError('Target/state/action index alignment failed')
            window,mask=target_windows(targets,steps,kind='target_v2')
            raw[indices]=window.numpy();valid[indices]=mask.numpy()
            grippers[episode,:len(targets)]=targets[:,[6,13]]
            prefix=torch.tensor(targets[:,[6,13]],dtype=torch.float32)[None].expand(len(steps),-1,-1)
            prefix_valid=torch.arange(len(targets))[None]<=torch.tensor(steps)[:,None]
            global_features[indices]=switch_features(prefix,prefix_valid).numpy()
            with torch.no_grad():features=target_features(window,valid=mask,kind='target_v2',fk=fk)[...,:26].numpy().astype(np.float64)
            for slot in range(10):
                selected=features[mask[:,slot].numpy(),slot]
                if not len(selected):continue
                sums[slot]+=selected.sum(0);squares[slot]+=(selected**2).sum(0);slots[slot]+=len(selected)
                minimum[slot]=np.minimum(minimum[slot],selected.min(0))
                maximum[slot]=np.maximum(maximum[slot],selected.max(0))
            past_indices=steps[:,None]-np.arange(DENSE_LENGTH)[None]
            context=targets[past_indices.clip(0)].astype(np.float32)
            context[past_indices<0]=0
            dense[indices]=context
            labels=ambiguity_masks(targets)
            for column,name in enumerate(('reversal','pause','gripper','any')):
                marked[indices,column]=labels[name][steps]
            episodes.append(dict(task=task,episode=episode,frames=len(steps),alignment_max_error=error,
                marked=int(labels['any'][steps].sum()),joint_array_sha256=hashlib.sha256(targets.tobytes()).hexdigest()))
            for side,column in (('left',6),('right',13)):
                closes=np.flatnonzero((targets[:-1,column]>=.5)&(targets[1:,column]<.5))+1
                closure_reference.append(dict(task=task,episode=episode,side=side,steps=len(targets)-1,
                    closure_steps=closes.tolist(),first_closure_step=int(closes[0]) if len(closes) else None))
        dense.flush();del dense
        weights=np.where(marked[:,-1],2.5,1.).astype(np.float64)
        for suffix,value in (('',raw),('.valid',valid),('.step',frames),('.weight',weights),('.ambiguity',marked),
                             ('.episode',episode_indices),('.grippers',grippers),('.global',global_features)):
            np.save(output/f'{task}{suffix}.npy',value)
        tasks.append(dict(task=task,frames=len(frames),marked=int(marked[:,-1].sum()),
            marked_fraction=float(marked[:,-1].mean()),weight_sum=float(weights.sum()),
            counts={name:int(marked[:,column].sum()) for column,name in enumerate(('reversal','pause','gripper','any'))},
            weight_sha256=hashlib.sha256((output/f'{task}.weight.npy').read_bytes()).hexdigest()))
        task_rows=[]
        for local in range(len(frames)):
            task_rows.append(dict(index=global_start+local,task=task,episode=int(episode_indices[local]),step=int(frames[local])))
        if task in probe_tasks:
            eligible=np.flatnonzero(marked[:,-1] & (valid.sum(-1)>=2))
            for local in probe_rng.choice(eligible,size=16,replace=False):
                sample=dict(task_rows[local])
                donors=np.flatnonzero((episode_indices!=episode_indices[local]) & (valid.sum(-1)>=2))
                distances=np.abs(frames[donors]-frames[local])
                donor=int(probe_rng.choice(donors[distances==distances.min()]))
                sample['donor_index']=global_start+donor
                ambiguous_probes.append(sample)
        probe_rows.extend(task_rows);global_start+=len(frames)
    total=sum(task['frames'] for task in tasks);total_weight=sum(task['weight_sum'] for task in tasks)
    for task in tasks:
        task['original_sampling_fraction']=task['frames']/total
        task['weighted_sampling_fraction']=task['weight_sum']/total_weight
    if (slots==0).any():raise ValueError('Every offset needs clean normalization samples')
    mean=sums/slots[:,None]
    raw_std=np.sqrt(np.maximum(0,squares/slots[:,None]-mean**2))
    standard=raw_std.clip(1e-6)
    spec=target_spec('target_v2')
    stats=dict(spec,mean=mean.tolist(),std=standard.tolist(),raw_std=raw_std.tolist(),total_training_frames=total,
        kinematics=kinematics,normalization_valid_frame_slots=slots.tolist(),
        max_prefix_length=max_prefix_length,gripper_clock_order=['left_age','left_has_switched','right_age','right_has_switched'],
        gripper_threshold=.5,gripper_age_cap=200,gripper_commands='absolute_per_frame; only clean normalization',
        normalization_sampling='per_offset_per_dimension_all_clean_frames_valid_slots_only',
        normalized_min=((minimum-mean)/standard).tolist(),normalized_max=((maximum-mean)/standard).tolist(),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),episodes=episodes)
    (output/'normalization.json').write_text(json.dumps(stats,indent=2)+'\n')
    sampling=dict(version=2,policy='ambiguity_frame_weighted',sidecars=str(output.resolve()),marked_weight=2.5,
        total_frames=total,marked_frames=sum(task['marked'] for task in tasks),total_weight=total_weight,tasks=tasks,
        rules=dict(primary_joints=[0,1,2,7,8,9],reversal_mean_window=3,reversal_min_rad=.002,event_radius=10,
                   pause_arm_l2_rad_per_step=.002,pause_min_steps=3,gripper_normalized_threshold=.5),
        manifest_sha256=stats['manifest_sha256'])
    (output/'sampling.json').write_text(json.dumps(sampling,indent=2)+'\n')
    uniform=[probe_rows[index] for index in probe_rng.choice(total,size=128,replace=False)]
    (output/'probes.json').write_text(json.dumps(dict(version=2,sidecars=str(output.resolve()),
        uniform=uniform,ambiguous=ambiguous_probes,seed=190042,normalization_sha256=hashlib.sha256((output/'normalization.json').read_bytes()).hexdigest()),indent=2)+'\n')
    (output/'gripper_closure_reference.json').write_text(json.dumps(dict(threshold=.5,source='2500 official clean demonstrations',
        interpretation='task-level reference distribution; evaluation seeds are not matching demonstrations',episodes=closure_reference),indent=2)+'\n')
    print(json.dumps(dict(frames=total,valid_slots=slots.tolist(),marked_frames=sampling['marked_frames'],
        marked_fraction=sampling['marked_frames']/total,normalization_sha256=hashlib.sha256((output/'normalization.json').read_bytes()).hexdigest())),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('manifest','raw','processed','output','urdf','robot-config'):parser.add_argument('--'+name,required=True)
    main(parser.parse_args())
