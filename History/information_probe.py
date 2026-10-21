"""Episode-held-out classifiers using only the actual new history inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from History.features import normalize_features
from History.gripper import switch_features
from History.kinematics import DualArmFK
from History.target_memory import target_features,target_spec

HEADS=(('left_vertical_sign',3),('right_vertical_sign',3),
       ('left_gripper_switch20',2),('right_gripper_switch20',2),('either_gripper_switch20',2))


def labels(targets,left_pose,right_pose):
    velocity=np.stack([np.diff(pose[:,2],prepend=pose[0,2]) for pose in (left_pose,right_pose)],axis=1)
    signs=np.where(velocity < -1e-4,0,np.where(velocity > 1e-4,2,1))
    state=targets[:,[6,13]]>=.5
    events=np.zeros_like(state,dtype=bool);events[1:]=state[1:]!=state[:-1]
    recent=np.zeros_like(events)
    for step in range(len(targets)):recent[step]=events[max(1,step-19):step+1].any(0)
    return np.c_[signs,recent,recent.any(1)].astype(np.int64)


def metrics(prediction,target,training_target):
    results=[]
    for column,(name,classes) in enumerate(HEADS):
        counts=np.bincount(training_target[:,column],minlength=classes)
        majority=int(counts.argmax())
        correct=prediction[:,column]==target[:,column]
        accuracy=float(correct.mean());baseline=float((target[:,column]==majority).mean())
        recall=[float(correct[target[:,column]==value].mean()) if (target[:,column]==value).any() else None for value in range(classes)]
        results.append(dict(name=name,accuracy=accuracy,majority_accuracy=baseline,accuracy_gain=accuracy-baseline,
            balanced_accuracy=float(np.mean([value for value in recall if value is not None])),recall=recall,
            train_class_counts=counts.tolist(),test_class_counts=np.bincount(target[:,column],minlength=classes).tolist(),
            near_majority=accuracy-baseline<=.02))
    return results


def main(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    sidecars=Path(args.sidecars);content=(sidecars/'normalization.json').read_bytes();stats=json.loads(content)
    spec=target_spec('target_v2');device=torch.device('cuda')
    fk=DualArmFK(stats['kinematics']).to(device).eval()
    mean=torch.tensor(stats['mean'],device=device);std=torch.tensor(stats['std'],device=device)
    features=[];targets=[];train_mask=[];episodes=[]
    task_names=[line.split()[-1] for line in Path(args.tasks).read_text().splitlines()]
    with torch.no_grad():
        for task in task_names:
            raw=np.load(sidecars/f'{task}.npy',mmap_mode='r')
            valid=np.load(sidecars/f'{task}.valid.npy',mmap_mode='r')
            globals=np.load(sidecars/f'{task}.global.npy',mmap_mode='r')
            indices=np.load(sidecars/f'{task}.episode.npy',mmap_mode='r')
            steps=np.load(sidecars/f'{task}.step.npy',mmap_mode='r')
            task_targets=np.zeros((len(raw),5),dtype=np.int64)
            for episode in range(50):
                path=Path(args.raw)/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
                with h5py.File(path) as stream:
                    target=stream['joint_action/vector'][:]
                    left=stream['endpose/left_endpose'][:];right=stream['endpose/right_endpose'][:]
                selected=np.flatnonzero(indices==episode)
                task_targets[selected]=labels(target,left,right)[steps[selected]]
                expected=switch_features(torch.tensor(target[None,:,[6,13]],dtype=torch.float32))[0].numpy()
                if not np.isfinite(expected).all():raise ValueError('Invalid complete gripper reference')
            selected=np.flatnonzero(valid.sum(-1)>=2)
            for start in range(0,len(selected),512):
                block=selected[start:start+512]
                raw_tensor=torch.tensor(np.array(raw[block]),device=device)
                mask=torch.tensor(np.array(valid[block]),device=device)
                feature=target_features(raw_tensor,valid=mask,kind='target_v2',fk=fk)
                normalized=normalize_features(feature,mean,std,spec).flatten(1)
                features.append(torch.cat((normalized,torch.tensor(np.array(globals[block]),device=device)),1))
            targets.append(torch.tensor(task_targets[selected],device=device))
            train_mask.extend((indices[selected]<40).tolist())
            episodes.extend([f'{task}/{episode}' for episode in indices[selected]])
            print(json.dumps(dict(task=task,eligible=len(selected))),flush=True)
    inputs=torch.cat(features);target=torch.cat(targets)
    split=torch.tensor(train_mask,device=device);train_indices=split.nonzero().flatten();test_indices=(~split).nonzero().flatten()
    if not torch.isfinite(inputs).all():raise ValueError('Nonfinite normalized history probe inputs')
    torch.manual_seed(190042)
    classifier=nn.Sequential(nn.Linear(inputs.shape[1],64),nn.SiLU(),nn.Linear(64,sum(size for _,size in HEADS))).to(device)
    optimizer=torch.optim.AdamW(classifier.parameters(),lr=.001,weight_decay=.0001)
    generator=torch.Generator(device=device).manual_seed(190043)
    curve=[]
    for update in range(args.steps):
        selected=train_indices[torch.randint(len(train_indices),(1024,),device=device,generator=generator)]
        logits=classifier(inputs[selected]);parts=logits.split([size for _,size in HEADS],dim=-1)
        loss=sum(nn.functional.cross_entropy(part,target[selected,column]) for column,part in enumerate(parts))
        optimizer.zero_grad();loss.backward();optimizer.step()
        if not torch.isfinite(loss):raise FloatingPointError('Information probe nonfinite loss')
        if update%100==0:curve.append(dict(step=update,loss=float(loss.detach())))
    predictions=[]
    with torch.no_grad():
        for selected in test_indices.split(2048):
            predictions.append(torch.stack([part.argmax(-1) for part in classifier(inputs[selected]).split([size for _,size in HEADS],-1)],-1))
    prediction=torch.cat(predictions).cpu().numpy();truth=target[test_indices].cpu().numpy()
    scores=metrics(prediction,truth,target[train_indices].cpu().numpy())
    report=dict(passed=not any(row['near_majority'] for row in scores),heads=scores,curve=curve,
        train_frames=len(train_indices),test_frames=len(test_indices),train_episodes=2000,test_episodes=500,
        split='each task episodes0–39 training,40–49 held out; fixed before labels',
        normalization_sha256=hashlib.sha256(content).hexdigest(),inputs='same28x10+4 normalized inputs; no images/state/task IDs',
        vertical_label='measured HDF5 endpose z[t]-z[t-1],deadband1e-4m/recorded outer step',
        gripper_label='any threshold0.5 switch on transitions t-19..t, per side and either',
        warning_rule='held-out accuracy gain <=2pp over training-majority prediction triggers feature investigation',
        limitation='normalization uses all2500 clean episodes as predefined for policy; gripper clock exposes recent-switch information by construction')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'heldout_predictions.npz').open('xb') as stream:
        np.savez_compressed(stream,prediction=prediction,target=truth,episode=np.asarray(episodes)[(~split).cpu().numpy()])
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('sidecars','raw','tasks','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--steps',type=int,default=2000)
    main(parser.parse_args())
