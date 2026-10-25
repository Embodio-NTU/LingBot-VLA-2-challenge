"""Audit the actual trainer's resume path, then replay its next partial batch.

Runs the immutable s1_elastic_train.main at its completed step5 budget. Hooks
observe runtime/load state; no optimizer update or checkpoint rewrite occurs.
"""
import argparse,hashlib,json,os,sys
from dataclasses import replace
from pathlib import Path
parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--code',required=True)
options,rest=parser.parse_known_args();sys.path.insert(0,options.code);sys.argv=[__file__,*rest]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
import s1_elastic_train as train
import s1_runtime
import s1_data
from s1_elastic import partition_update,atomic_json,local_rng,restore_local_rng
from s1_microbatch import encode_microbatch
from s1_logic import sha256
from s1_supervisor import WorkerControl

if int(os.environ['WORLD_SIZE'])!=3 or '--resume' not in rest or rest[rest.index('--updates')+1]!='600':
 raise ValueError('Only three-GPU zero-update resume acceptance')
plan=json.loads(Path(rest[rest.index('--execution-plan')+1]).read_text());endstep=plan['stop_step']
attempt=Path(rest[rest.index('--attempt')+1]);rank=int(os.environ['RANK']);holders={}
original_runtime_init=s1_runtime.S1Runtime.__init__
def runtime_init(self,*args,**kwargs):
 original_runtime_init(self,*args,**kwargs);holders['runtime']=self
s1_runtime.S1Runtime.__init__=runtime_init
original_data_init=s1_data.CleanWindows.__init__
def data_init(self,*args,**kwargs):
 original_data_init(self,*args,**kwargs)
 if args[1]=='train':holders['data']=self
s1_data.CleanWindows.__init__=data_init
original_load=train.load_distributed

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

def audited_load(store,optim,sampler):
 restored=original_load(store,optim,sampler);cp=store.root/restored['checkpoint'];metadata=store.verify(cp);saved=store.read_state(cp)
 if metadata['world']!=4 or restored['step']!=endstep:raise ValueError('Expected four-GPU checkpoint5')
 equal(optim.state_dict(),saved['optim']);equal(sampler.state_dict(),saved['sampler'])
 restored_rng=local_rng()
 if not optim.optimizer.state:raise ValueError('Empty Adam is not a resume test')
 runtime=holders['runtime'];data=holders['data'];config=optim.config
 if config.gain_for_update(endstep)!=saved['inference']['gain']:raise ValueError('Gain lost')
 runtime.adapter.set_gain(saved['inference']['gain'])
 runtime.set_anchor_scale(saved['inference']['anchor_action_scale'])
 versions=[(p,p._version) for m in (runtime.model,runtime.prefix) for p in m.parameters() if not p.requires_grad]
 control=WorkerControl(attempt) if rank==0 else None
 def probe():
  if not train.broadcast(control.phase('training',endstep) if rank==0 else None):raise SystemExit(75)
  positions=sampler.next_update();batches=list(partition_update(positions,rank,3,plan['microbatch']));micro=batches[0]
  samples,gens,decisions=train.load_batch(data,micro,config,optim.update)
  encoded=encode_microbatch(runtime,samples,gens,decisions,replace(config,microbatch=len(micro)))
  loss,parts=runtime.loss(encoded);optim.backward_samples(loss,len(micro))
  return {'loss':float(loss.detach()),'parts':[float(v.detach()) for v in parts],'positions':micro,
   'gradient_sha256':digest({n:p.grad for n,p in optim.master.items()}),'targets_sha256':digest({str(i):v for i,v in enumerate(encoded[3])}),
   'decision':[{k:bool(v) for k,v in d.items()} for d in decisions],
   'partition_samples':sum(map(len,batches)),'global_distinct_samples':len(set(i for i,_ in positions))}
 def reset_verified_state():
  # The actual trainer disk/resharding path was audited above. Reuse the
  # verified immutable CPU payload for repeated replay, instead of rereading
  # and rehashing 54GB three times per rank. No optimizer step occurs here.
  optim.load_state_dict(saved['optim']);sampler.load_state_dict(saved['sampler']);restore_local_rng(restored_rng)
  equal(optim.state_dict(),saved['optim']);equal(sampler.state_dict(),saved['sampler'])
 first=probe();reset_verified_state()
 second=probe()
 if first!=second:raise ValueError('Exact target/loss/gradient replay failed')
 if any(p._version!=version for p,version in versions):raise ValueError('Frozen weights mutated')
 reset_verified_state()
 atomic_json(attempt/f'resume_acceptance_rank{rank}.json',{'status':'PASS_NONEMPTY_ADAM_PORT_V3_RESUME',
  'rank':rank,'world':3,'step':optim.update,'old_world':4,'exact_masters_moments_sampler':True,
  'exact_loss_target_gradient_replay':True,'frozen_versions_unchanged':True,'actual_trainer_resume_path':True,
  'repeated_replay_source':'verified_immutable_cpu_payload',
  'gain':runtime.adapter.gain,'anchor_action_scale':runtime.anchor_scale,'global_cursor':sampler.cursor,'trace':first,'optimizer_updates_executed':0,
  'source_checkpoint_manifest_sha256':sha256(cp/'manifest.json')})
 return restored

train.load_distributed=audited_load
train.main()
