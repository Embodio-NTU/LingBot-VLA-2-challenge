import copy
import json
from pathlib import Path
import unittest
import tempfile
import inspect
import torch
from s1_elastic import CheckpointStore,GlobalSampler
from s1_logic import S1Config
from s1_split_v3 import FORMAT,write_shards,read_shards


def config():
    return S1Config(**json.loads(Path(__file__).with_name('s1_config_port_v3.json').read_text()))


def test_chunk_boundaries_exact_and_missing_slice(tmp_path):
    values={'large':torch.arange(91,dtype=torch.float32).reshape(7,13),
            'scalar':torch.tensor(3.),'empty':torch.empty(0)}
    def write(root,name,payload):torch.save(payload,root/name)
    idx=write_shards(write,tmp_path,'model',values,limit=40)
    got=read_shards(tmp_path,idx)
    assert len(idx['files'])==10
    assert all(torch.equal(values[n],got[n]) for n in values)
    broken=copy.deepcopy(idx);broken['tensors']['large']['pieces'][1]['start']+=1
    with raises(ValueError,match='slice'):read_shards(tmp_path,broken)


def make_checkpoint(tmp_path):
    p=torch.nn.Parameter(torch.arange(6,dtype=torch.float32).reshape(2,3)/10)
    q=torch.nn.Parameter(torch.ones(3));u=torch.nn.Parameter(torch.ones(1))
    adam=torch.optim.AdamW([{'params':[p]},{'params':[q,u],'weight_decay':0.}],lr=1e-4)
    for i in range(5):
        (p.square().mean()+q.square().mean()).backward();adam.step();adam.zero_grad()
    sampler=GlobalSampler(6000,1)
    for i in range(5):sampler.next_update()
    state={'optim':{'master':{'projection.weight':p.detach().clone(),'prefix.active':q.detach().clone(),'prefix.unused':u.detach().clone()},
           'optimizer':copy.deepcopy(adam.state_dict()),'update':5,'microstep':0,'config':config().as_dict(),'unused':['prefix.unused']},
           'sampler':sampler.state_dict(),'augmentation':'per-global-ordinal-v1'}
    store=CheckpointStore(tmp_path/'run',create=True,checkpoint_format=FORMAT);store.set_base({'config':config().as_dict()})
    pending=store.begin(5,1);store.write_state(pending,state);store.write(pending,'rng_0.pt',{'test':True})
    return store,store.commit(pending),state


def test_full_split_resume_preserves_next_adam_update(tmp_path):
    store,path,state=make_checkpoint(tmp_path);got=store.read_state(path)
    assert got['inference']['gain']==.9 and got['inference']['anchor_action_scale']==1.
    assert got['optim']['unused']==['prefix.unused']
    assert torch.equal(got['sampler']['order'],state['sampler']['order'])
    def step(s):
        named={n:torch.nn.Parameter(v.clone()) for n,v in s['optim']['master'].items()}
        values=list(named.values());opt=torch.optim.AdamW([{'params':values[:1]},{'params':values[1:]}],lr=.1)
        opt.load_state_dict(s['optim']['optimizer'])
        (values[0].square().mean()+values[1].square().mean()).backward();opt.step()
        return named
    a,b=step(state),step(got)
    assert all(torch.equal(a[n],b[n]) for n in a)
    shard=next(path.glob('model_*.pt'))
    with shard.open('ab') as f:f.write(b'corrupt')
    with raises(ValueError,match='checksum'):store.verify(path)


def test_shard_rejects_nonfinite(tmp_path):
    with raises(ValueError,match='Nonfinite'):
        write_shards(lambda root,name,payload:torch.save(payload,root/name),tmp_path,'model',{'x':torch.tensor(float('nan'))})


def test_separate_clipping_preserves_adapter_update(tmp_path):
    from dataclasses import replace
    from s1_optim import MasterOptimizer
    c=replace(config(),accumulation=1)
    outputs=[]
    for scale in (1.,1e6):
        named={'projection.weight':torch.nn.Parameter(torch.tensor([.5])),
               'prefix.active':torch.nn.Parameter(torch.ones(4))}
        opt=MasterOptimizer(named,c)
        opt.backward(named['projection.weight'].sum()+scale*named['prefix.active'].sum())
        opt.step();outputs.append(opt.state_dict())
    assert torch.equal(outputs[0]['master']['projection.weight'],outputs[1]['master']['projection.weight'])
    assert torch.equal(outputs[0]['optimizer']['state'][0]['exp_avg'],outputs[1]['optimizer']['state'][0]['exp_avg'])


def test_v3_schedule_and_identity_residual(tmp_path):
    from s1_port import segment_residual
    c=config()
    assert all(c.gain_for_update(i)==.9 for i in (0,1,150,599,600))
    assert c.anchor_action_for_update(0)==1. and c.anchor_action_for_update(149)==1.
    assert abs(c.anchor_action_for_update(599)-.2)<1e-12
    from s1_split import inference_state
    assert abs(inference_state(c.as_dict(),600)['anchor_action_scale']-.2)<1e-12
    x=torch.randn(1,8,4,requires_grad=True)
    scale=torch.zeros(4,4,requires_grad=True);shift=torch.zeros_like(scale,requires_grad=True)
    down=torch.randn(4,4,2,requires_grad=True);up=torch.zeros(4,2,4,requires_grad=True)
    bounds=[(str(i),i*2,(i+1)*2) for i in range(4)]
    y=segment_residual(x,bounds,scale,shift,down,up)
    assert torch.equal(x,y)
    y.square().sum().backward()
    assert bool(up.grad.abs().sum()>0) and bool(down.grad.eq(0).all())
    assert bool(x.grad.abs().sum()>0)


def raises(error, match=None):
    case=unittest.TestCase()
    return case.assertRaisesRegex(error,match) if match else case.assertRaises(error)


def load_tests(loader, tests, pattern):
    suite=unittest.TestSuite()
    for name,fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            def run(fn=fn):
                with tempfile.TemporaryDirectory() as directory:fn(Path(directory))
            suite.addTest(unittest.FunctionTestCase(run,description=name))
    return suite


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
