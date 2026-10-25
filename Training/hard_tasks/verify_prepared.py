"""CPU integration checks against a source tree produced by prepare.py."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import yaml


def verify(run):
    sys.path.insert(0,str(run/'source'))
    from lingbotvla.data.vla_data.base_dataset import VLADataset
    from lingbotvla.data.vla_data.input_gates import sample_gates
    from lingbotvla.data.hard_sampler import HardTaskSampler
    from lingbotvla.utils.arguments import DataArguments
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    assert cfg['data']['aug']['sample_p']==1. and cfg['data']['aug']['profile']=='v6'
    mixture=cfg['data']['aug']['mixture']
    assert mixture==dict(clean_p=.5,v6_p=.7,state_p=.7,visual_mask_p=.7,visual_noise_p=.3)
    assert cfg['train']['input_perturbation']['require_sample_gates']
    assert cfg['train']['initialize_input_perturbation']
    assert 'hard_sampling_manifest' in DataArguments.__dataclass_fields__
    assert cfg['train']['expected_resume_step']==9500 and cfg['train']['max_steps']==11500
    assert cfg['train']['save_steps']==500 and cfg['train']['scheduler_steps']==50000
    assert not cfg['train']['resume_dataloader_state']
    # Exercise the actual patched dataset method with a stub decode/transform.
    child=VLADataset.__new__(VLADataset)
    child.dataset=[{'episode_index':0}]*10000
    child.check_lerobot_item=lambda item:item
    child.use_future_image=False
    child.aug_config=cfg['data']['aug'];child.aug_clock=torch.tensor([42,0]);child.aug_offset=0
    child.aug_repo='/fixture';child.aug_index={('/fixture',0):(['pick up the object'],'','fixture')}
    child.feature_transform=SimpleNamespace(apply=lambda raw,aug_context=None:{'v6_active':aug_context is not None})
    child.transform=None
    rows=[child.getitem(i) for i in range(10000)]
    gates=torch.stack([row['input_perturbation_gates'] for row in rows])
    assert gates.tolist()==[list(sample_gates(mixture,42,0,i)) for i in range(10000)]
    assert [r['v6_active'] for r in rows]==gates[:,1].tolist()
    assert not gates[~gates[:,0]].any()
    fractions=gates.float().mean(0).tolist()
    assert all(abs(a-b)<.02 for a,b in zip(fractions,[.5,.35,.35,.35,.15]))
    m=json.loads((run/'sampling-manifest.json').read_text())
    class Dataset(torch.utils.data.Dataset):
        def __init__(self):
            self.repo_ids=[t['task'] for t in m['tasks']];self._datasets=[];self.dataset_start_index=[];n=0
            for t in m['tasks']:
                self.dataset_start_index.append(n);n+=t['frames']
                self._datasets.append(SimpleNamespace(dataset=SimpleNamespace(num_frames=t['frames'],num_episodes=50)))
            self.n=n;self.hard_sampling_manifest=str(run/'sampling-manifest.json')
        def __len__(self):return self.n
    ds=Dataset()
    # Check that the real factory selects the installed weighted sampler.
    from unittest.mock import patch
    from lingbotvla.data.data_loader import build_dataloader
    with patch('lingbotvla.data.data_loader.get_parallel_state', return_value=SimpleNamespace(dp_size=8,dp_rank=0,sp_size=1,sp_enabled=False)):
        loader=build_dataloader(ds,micro_batch_size=1,global_batch_size=8,dataloader_batch_size=1,
            max_seq_len=72,train_steps=1,rmpad=False,num_workers=0,prefetch_factor=None,
            collate_fn=lambda batch:batch,seed=42)
    assert isinstance(loader.sampler,HardTaskSampler)
    sampler=loader.sampler
    draws=list(sampler);offsets=torch.tensor(ds.dataset_start_index[1:]);task_idx=torch.bucketize(torch.tensor(draws),offsets,right=True)
    p1=sum(m['tasks'][i]['tier']=='P1' for i in task_idx.tolist())/len(draws)
    assert abs(p1-140/153)<.01
    print(json.dumps(dict(actual_dataset_gate_fractions=dict(zip(['branch','v6','A','B','C'],fractions)),draws_rank0=len(draws),p1_sample_fraction=p1,frames=len(ds))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);verify(p.parse_args().run)
