"""Frozen action-loss probes isolated from all training RNG and data cursors."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

from History.dataset import HistoryDataset
from History.perturbations import oscillate
from History.target_memory import target_features, SPARSE_OFFSETS


@contextmanager
def isolated_rng(seed):
    python_state=random.getstate();numpy_state=np.random.get_state()
    devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state);np.random.set_state(numpy_state)


def history_residual(batch, history, mode, donor=None, seed=190042):
    if not history.enabled or mode=='off':return None,None,None
    raw=batch['history_raw'].float()
    valid=batch['history_valid'].bool()
    global_features=batch['history_gripper_global'].float()
    if mode=='other_episode':
        raw=donor['history_raw'].float()
        valid=valid & donor['history_valid'].bool()
        global_features=donor['history_gripper_global'].float()
    elif mode=='oscillation':
        generator=torch.Generator(device=raw.device).manual_seed(seed)
        offsets=torch.tensor(SPARSE_OFFSETS,device=raw.device)[None].expand(len(raw),-1)
        past,_=oscillate(raw[:,1:],valid,offsets,generator,probability=1.)
        raw=torch.cat((raw[:,:1],past),1)
    elif mode!='normal':raise ValueError('Unknown frozen probe history mode')
    features=target_features(raw,valid=valid,kind='target_v2',fk=history.encoder.fk)
    active=valid.sum(-1)>=2
    _,residual,action=history.encoder(features,active,torch.zeros(len(raw),768,device=raw.device),global_features,return_action=True)
    return residual,action,active


class FixedProbes:
    def __init__(self,path,dataset,collator,output):
        self.enabled=bool(path)
        if not self.enabled:return
        content=Path(path).read_bytes();self.manifest=json.loads(content)
        self.digest=hashlib.sha256(content).hexdigest()
        self.rank=dist.get_rank() if dist.is_initialized() else 0
        self.world=dist.get_world_size() if dist.is_initialized() else 1
        self.dataset=HistoryDataset(dataset.original,self.manifest['sidecars'])
        self.collator=collator
        self.path=Path(output)/f'fixed_probes_rank{self.rank}.jsonl'
        self.batches={}
        for cohort in ('uniform','ambiguous'):
            if len(self.manifest[cohort])%self.world:raise ValueError('Probe counts must divide rank count')

    def batch(self,cohort):
        if cohort in self.batches:return self.batches[cohort]
        records=self.manifest[cohort][self.rank::self.world]
        with isolated_rng(190042+self.rank):
            batch=self.collator([self.dataset[record['index']] for record in records])
            donor=self.collator([self.dataset[record['donor_index']] for record in records]) if cohort=='ambiguous' else None
        def move(values):
            if values is None:return None
            return {key:value.cuda() for key,value in values.items() if isinstance(value,torch.Tensor)}
        batch,donor=move(batch),move(donor)
        generator=torch.Generator(device='cuda').manual_seed(219042+self.rank+(1000 if cohort=='ambiguous' else 0))
        batch['noise']=torch.randn(batch['actions'].shape,device='cuda',generator=generator)
        batch['time']=torch.rand(len(records),device='cuda',generator=generator)*.9+.05
        self.batches[cohort]=(records,batch,donor)
        return self.batches[cohort]

    def run(self,model,history,step,forward_context):
        if not self.enabled or (step%100 and step!=8050):return
        from History.state_audit import fingerprint
        before=fingerprint(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
            python=random.getstate(),numpy=np.random.get_state()))
        modes={module:module.training for module in model.modules()}
        buffer_snapshot={name:buffer.detach().clone() for name,buffer in model.named_buffers()
            if any(part in name for part in ('tokens_per_expert','expert_bias','bias_update','num_batches_tracked'))}
        try:
            with isolated_rng(390042),torch.no_grad():
                model.eval()
                cohorts=['uniform']+(['ambiguous'] if step in (8050,8500,9000,10500,12000) else [])
                for cohort in cohorts:
                    records,batch,donor=self.batch(cohort)
                    conditions=('normal','off','other_episode','oscillation') if cohort=='ambiguous' and history.enabled else ('normal',)
                    for condition in conditions:
                        residual,action_residual,active=history_residual(batch,history,condition,donor,seed=190042+self.rank)
                        inputs={key:value for key,value in batch.items() if not key.startswith('history_')}
                        with forward_context:
                            result=model(**inputs,state_residual=residual,action_residual=action_residual,history_active=active,probe_action_only=True)
                        losses=result[6]['batch_mean_losses'].detach().float().cpu().tolist()
                        if not np.isfinite(losses).all():raise FloatingPointError('Nonfinite fixed action probe')
                        row=dict(step=step,cohort=cohort,condition=condition,rank=self.rank,
                            manifest_sha256=self.digest,samples=records,action_losses=losses,
                            mean_action_loss=float(np.mean(losses)),noise_sha256=fingerprint(batch['noise']),
                            time_sha256=fingerprint(batch['time']))
                        with self.path.open('a') as stream:stream.write(json.dumps(row)+'\n')
        finally:
            for module,training in modes.items():module.training=training
            with torch.no_grad():
                for name,buffer in model.named_buffers():
                    if name in buffer_snapshot:buffer.copy_(buffer_snapshot[name])
        after=fingerprint(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
            python=random.getstate(),numpy=np.random.get_state()))
        if before!=after:raise RuntimeError('Fixed probe modified training RNG')
        print(f'FIXED_PROBE_PASSED step={step} rank={self.rank} rng_sha256={after}',flush=True)
