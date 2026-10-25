"""Replay nonempty Adam after a 4-to-3-GPU split restore; no extra updates."""
import argparse,hashlib,json,os,sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('root','manifest','prefix-export','out','attempt','config','code'):p.add_argument('--'+name,required=True)
a=p.parse_args();sys.path.insert(0,a.code)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from s1_process_title import set_training_title
TITLE=set_training_title()
import torch
import torch.distributed as dist
from s1_elastic import CheckpointStore,ElasticOptimizer,GlobalSampler,load_distributed,partition_update,atomic_json
from s1_elastic_train import broadcast,load_batch
from s1_logic import S1Config
from s1_supervisor import WorkerControl
from s1_port_policy import make_policy
from s1_optim import checked_trainables,frozen_digest

def digest(values):
 h=hashlib.sha256()
 for name,value in sorted(values.items()):
  h.update(name.encode());h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def equal(x,y):
 if torch.is_tensor(x):
  if not torch.equal(x.cpu(),y.cpu()):raise ValueError('Restored tensor differs')
 elif isinstance(x,dict):
  if x.keys()!=y.keys():raise ValueError('Restored keys differ')
  for k in x:equal(x[k],y[k])
 elif isinstance(x,(list,tuple)):
  if len(x)!=len(y):raise ValueError('Restored sequence differs')
  for v,w in zip(x,y):equal(v,w)
 elif x!=y:raise ValueError('Restored scalar differs')

rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
if world!=3 or not os.environ.get('S1_ATTEMPT_TOKEN'):raise ValueError('Owned three-GPU acceptance only')
torch.cuda.set_device(rank);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
dist.init_process_group('nccl',timeout=timedelta(minutes=10))
config=S1Config(**json.loads(Path(a.config).read_text()));torch.manual_seed(config.seed)
store=CheckpointStore(a.out);policy=json.loads((store.root/'run_policy.json').read_text())
if policy!=make_policy(a.config,a.manifest,a.prefix_export,policy['calibration_receipt'],'validation',3,5):raise ValueError('Changed accepted policy')
base=json.loads((store.root/'base.json').read_text())['provenance']
cp=store.latest();metadata=store.verify(cp);saved=store.read_state(cp)
if metadata['step']!=5 or metadata['world']!=4:raise ValueError('Require completed four-GPU checkpoint5')
os.environ['PRISMWAM_WEIGHTS_ROOT']=str(Path(a.root)/'weights')
from s1_data import CleanWindows
from s1_runtime import S1Runtime
from s1_microbatch import encode_microbatch
runtime=S1Runtime(Path(a.root),Path(a.prefix_export),f'cuda:{rank}',config=config,optimize_vae_channels_last=config.vae_channels_last)
named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
before=broadcast(frozen_digest(runtime.model,runtime.prefix) if rank==0 else None)
if before!=base['frozen_loaded_weights_sha256']:raise ValueError('Frozen base differs')
versions=[(p,p._version) for module in (runtime.model,runtime.prefix) for p in module.parameters() if not p.requires_grad]
data=CleanWindows(a.manifest,'train',str(Path(a.root)/'reference/robotwin'))
optim=ElasticOptimizer(named,config,rank,world);sampler=GlobalSampler(len(data),config.seed)
restored=load_distributed(store,optim,sampler);equal(optim.state_dict(),saved['optim']);equal(sampler.state_dict(),saved['sampler'])
if not optim.optimizer.state:raise ValueError('Empty Adam is not a resume test')
if config.gain_for_update(optim.update)!=saved['inference']['gain']:raise ValueError('Gain lost')
runtime.adapter.set_gain(saved['inference']['gain']);control=WorkerControl(a.attempt) if rank==0 else None
atomic_json(Path(a.attempt)/f'resume_rank{rank}.json',restored)

def probe():
 if not broadcast(control.phase('training',5) if rank==0 else None):raise SystemExit(75)
 positions=sampler.next_update();plan=list(partition_update(positions,rank,world,config.microbatch));micro=plan[0]
 samples,gens,decisions=load_batch(data,micro,config,optim.update)
 encoded=encode_microbatch(runtime,samples,gens,decisions,replace(config,microbatch=len(micro)))
 loss,parts=runtime.loss(encoded);optim.backward_samples(loss,len(micro))
 return {'loss':float(loss.detach()),'parts':[float(v.detach()) for v in parts],'positions':micro,
  'gradient_sha256':digest({n:p.grad for n,p in optim.master.items()}),'targets_sha256':digest({str(i):v for i,v in enumerate(encoded[3])}),
  'decision':[{k:bool(v) for k,v in d.items()} for d in decisions],
  'partition_samples':sum(map(len,plan)),'global_distinct_samples':len(set(i for i,_ in positions))}

first=probe();load_distributed(store,optim,sampler);equal(optim.state_dict(),saved['optim']);equal(sampler.state_dict(),saved['sampler'])
second=probe()
if first!=second:raise ValueError('Exact resumed target/loss/gradient replay failed')
if any(p._version!=version for p,version in versions):raise ValueError('Frozen weights mutated')
load_distributed(store,optim,sampler);equal(optim.state_dict(),saved['optim']);equal(sampler.state_dict(),saved['sampler'])
receipt={'status':'PASS_NONEMPTY_ADAM_PORT_V2_RESUME','rank':rank,'world':world,'step':optim.update,'old_world':4,
 'exact_masters_moments_sampler':True,'exact_loss_target_gradient_replay':True,'frozen_versions_unchanged':True,
 'gain':runtime.adapter.gain,'global_cursor':sampler.cursor,'trace':first,'optimizer_updates_executed':0,
 'source_checkpoint_manifest_sha256':__import__('s1_logic').sha256(cp/'manifest.json'),'process_title':TITLE}
atomic_json(Path(a.attempt)/f'resume_acceptance_rank{rank}.json',receipt)
dist.barrier()
if rank==0:control.phase('finished',5)
dist.destroy_process_group()
