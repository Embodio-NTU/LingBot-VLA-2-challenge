"""CPU/Gloo acceptance: global1024, unequal tails, named Adam, atomic resume."""
import json
import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sft_config import SFTConfig
from sft_optim import ShardedOptimizer
from sft_checkpoint import CheckpointStore, save_distributed, load_distributed
from s1_elastic import GlobalSampler, partition_update
from s1_elastic import CheckpointStore as ParentStore, local_rng
from s1_optim import MasterOptimizer
from s1_logic import S1Config
from sft_checkpoint import migrate_parent
from types import SimpleNamespace


def model_and_groups():
    torch.manual_seed(123)
    model = torch.nn.Sequential(torch.nn.Linear(4,9),torch.nn.Tanh(),torch.nn.Linear(9,2))
    named = dict(model.named_parameters())
    groups = dict(zip(named,('visual','conditioning','action','adapter')))
    return model,named,groups


def loss(model, positions):
    x = torch.tensor([[i/8192,o/600000,(i%13)/13,1.] for i,o in positions])
    y = torch.tensor([[i/8192,(o%19)/19] for i,o in positions])
    return (model(x)-y).square().mean()


def advance(model, optim, sampler):
    for micro in partition_update(sampler.next_update(),optim.rank,optim.world,8):
        optim.backward_samples(loss(model,micro),len(micro))
    return optim.step()


def worker(rank, world, root, rendezvous, mode):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=world)
    config=SFTConfig(microbatch=8)
    model,named,groups=model_and_groups()
    optim=ShardedOptimizer(named,groups,config,rank,world)
    sampler=GlobalSampler(8192,config.seed)
    store=CheckpointStore(root)
    if mode=='first':
        for _ in range(500):sampler.next_update()
        for _ in range(5):advance(model,optim,sampler)
        save_distributed(store,optim,sampler)
        before=sampler.state_dict()
        expected=advance(model,optim,sampler)
        values={n:p.detach().clone() for n,p in named.items()}
        state=optim.shard_state()
        load_distributed(store,optim,sampler)
        actual=advance(model,optim,sampler)
        assert expected==actual
        assert all(torch.equal(values[n],p) for n,p in named.items())
        replay=optim.shard_state()
        for n in state['master']:
            assert torch.equal(state['master'][n],replay['master'][n])
            assert all(torch.equal(v,replay['adam'][n][k]) for k,v in state['adam'][n].items())
        if rank==0:
            torch.save(values,Path(root)/'expected506.pt')
            torch.save(before,Path(root)/'sampler505.pt')
    else:
        receipt=load_distributed(store,optim,sampler)
        assert receipt['old_world']==3 and receipt['rng_mode']=='cross-world-global-ordinal-rng'
        before=torch.load(Path(root)/'sampler505.pt',weights_only=False)
        assert torch.equal(before['order'],sampler.order) and before['cursor']==sampler.cursor
        advance(model,optim,sampler)
        expected=torch.load(Path(root)/'expected506.pt',weights_only=True)
        for n,p in named.items():torch.testing.assert_close(p,expected[n],rtol=1e-6,atol=2e-7)
    dist.destroy_process_group()


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='sft-sharding-') as td:
        root=Path(td)/'run'; store=CheckpointStore(root,create=True)
        store.set_base({'test':'CPU global1024 unequal tails, 3-to-2 world resume'})
        mp.spawn(worker,args=(3,str(root),str(Path(td)/'rendezvous3'),'first'),nprocs=3,join=True)
        mp.spawn(worker,args=(2,str(root),str(Path(td)/'rendezvous2'),'resume'),nprocs=2,join=True)
        # Independent unsharded AdamW oracle, same real samples and group LRs.
        config=SFTConfig(microbatch=8)
        model,named,groups=model_and_groups()
        optimizer=torch.optim.AdamW([{'params':[p],'name':groups[n]} for n,p in named.items()],
                    lr=1.,betas=(config.beta1,config.beta2),weight_decay=config.weight_decay,foreach=False)
        sampler=GlobalSampler(8192,config.seed)
        for _ in range(500):sampler.next_update()
        for update in range(500,506):
            loss(model,sampler.next_update()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm)
            for g in optimizer.param_groups:g['lr']=config.group_lr(g['name'],update)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
        expected=torch.load(root/'expected506.pt',weights_only=True)
        for n,p in named.items():torch.testing.assert_close(p,expected[n],rtol=1e-6,atol=2e-7)
        path=store.latest(); assert store.verify(path)['step']==505
        with (path/'optim_0.pt').open('ab') as f:f.write(b'corruption')
        try:store.verify(path)
        except ValueError:pass
        else:raise AssertionError('Corruption accepted')
        # A distinct parent format/run can only be imported by explicit500
        # migration. Preserve adapter FP32 masters, Adam moments and sampler.
        parent=ParentStore(Path(td)/'parent',create=True);parent.set_base({'test':'parent'})
        adapter=torch.nn.Linear(4,2)
        old=MasterOptimizer(dict(adapter.named_parameters()),S1Config())
        old.update=500
        for master in old.master.values():
            old.optimizer.state[master]={'step':torch.tensor(500.),'exp_avg':torch.full_like(master,.01),
                                         'exp_avg_sq':torch.full_like(master,.02)}
        sampler=GlobalSampler(8192,config.seed)
        for _ in range(500):sampler.next_update()
        pending=parent.begin(500,1)
        parent.write(pending,'state.pt',{'optim':old.state_dict(),'sampler':sampler.state_dict()})
        parent.write(pending,'rng_0.pt',local_rng());parent_path=parent.commit(pending)
        named={'adapter.'+n:p for n,p in adapter.named_parameters()}
        fresh=ShardedOptimizer(named,{n:'adapter' for n in named},config)
        restored=GlobalSampler(8192,config.seed)
        expected_rng=torch.load(parent_path/'rng_0.pt',weights_only=False)['torch']
        torch.manual_seed(987654321)
        migrated=migrate_parent(parent_path,SimpleNamespace(adapter=adapter),fresh,restored,parent.run_id)
        assert migrated['step']==500 and restored.cursor==512000 and migrated['rng_mode']=='parent-same-world-exact-rng'
        assert torch.equal(torch.get_rng_state(),expected_rng)
        for n,p in fresh.master.items():
            assert torch.equal(p,old.master[n.removeprefix('adapter.')])
            assert float(fresh.optimizer.state[p]['step'])==500
            assert torch.equal(fresh.optimizer.state[p]['exp_avg'],torch.full_like(p,.01))
        try:CheckpointStore(parent.root)
        except ValueError:pass
        else:raise AssertionError('Adapter run accepted as SFT')
        print(json.dumps({'status':'PASS','same_world_replay':'bitwise exact','3_to_2':'atol2e-7 rtol1e-6',
                          'unsharded_adam_oracle':'atol2e-7 rtol1e-6','global_samples':1024,
                          'corruption_rejected':True,'parent500_migration':'exact','cross_format_rejected':True}),flush=True)


if __name__=='__main__':main()
