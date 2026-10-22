"""Three-update, four-rank throughput diagnostic; never a production trainer.

One warmup and two measured global1024 updates at explicit microbatch and exact accumulation.
Uses disjoint real episode subsets (one train episode/task/rank), with no feature
cache. The production sampler, LR schedule and global64 configuration are untouched.
"""
import argparse,json,os,time,subprocess,csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','out','prefix-export'):p.add_argument('--'+name,required=True)
    p.add_argument('--microbatch',type=int,choices=(4,8,16),required=True)
    p.add_argument('--cpu-prefetch',action='store_true')
    a=p.parse_args();root=Path(a.root);out=Path(a.out)
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=4:raise ValueError('Exactly four ranks required')
    os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
    import torch
    import torch.distributed as dist
    from dataclasses import replace
    from s1_runtime import S1Runtime
    from s1_data import CleanWindows
    from s1_microbatch import iter_microbatches,encode_microbatch
    from s1_logic import S1Config,SampleStream,generator,seed_for,sha256
    from s1_optim import MasterOptimizer,checked_trainables
    torch.cuda.set_device(rank);torch.set_num_threads(4);dist.init_process_group('nccl')
    torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    config=replace(S1Config(),microbatch=a.microbatch,accumulation=256//a.microbatch,cpu_prefetch=a.cpu_prefetch)
    dataset=CleanWindows(out/f'manifest_rank{rank}.json','train',str(root/'reference/robotwin'))
    if len(dataset)<768:raise ValueError('Need768 distinct windows per rank for this bounded test')
    stream=SampleStream(len(dataset),seed_for(config.seed,'benchmark_rank',rank),rank,world)
    runtime=S1Runtime(root,a.prefix_export,f'cuda:{rank}')
    named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    with torch.no_grad():
        for layer in runtime.adapter.layers:layer.theta.fill_(.01)
    frozen={id(p):(p,p._version) for module in (runtime.model,runtime.prefix) for p in module.parameters() if not p.requires_grad}
    optim=MasterOptimizer(named,config)
    report=dict(status='RUNNING',rank=rank,pid=os.getpid(),world_size=world,microbatch=config.microbatch,accumulation=config.accumulation,global_batch=1024,
        local_examples_per_update=256,updates=[],trainable_tensors=len(named),trainable_parameters=sum(p.numel() for p in named.values()),
        episodes=len(dataset.records),available_windows=len(dataset),encoded_feature_cache=False,
        text_cache='exact-prompt CPU LRU256MiB',sampling='disjoint one-training-episode-per-task per rank; shuffled windows without replacement; bounded throughput subset, not production sampling',
        initialization='diagnostic gates0.01; full-ramp dropout/augmentation at update300; base optimizer LR schedule unchanged; outputs are never training checkpoints',
        config=config.as_dict(),manifest_sha256=sha256(out/f'manifest_rank{rank}.json'),optimizer_updates_requested=3,
        source_hashes={f.name:sha256(f) for f in Path(__file__).parent.glob('*.py') if f.name.startswith('s1_') or f.name in ('prefix.py','prefix_patch.py','adapter.py','benchmark_s1_global1024.py')})
    def save():
        temp=out/f'rank{rank}.tmp';temp.write_text(json.dumps(report,indent=2));os.replace(temp,out/f'rank{rank}.json')
    def stamp():torch.cuda.synchronize();return time.perf_counter()
    save();all_seen=set()
    for update in range(3):
        dist.barrier();torch.cuda.reset_peak_memory_stats();start=stamp();stages={};identities=[];ordinals=[];loss_sum=0.;process_peak=0;terminal=0
        batches=iter_microbatches(dataset,stream,config,300,config.accumulation)
        for micro in range(config.accumulation):
            begin=stamp()
            samples,gens,decisions,positions=next(batches)
            for sample,(index,ordinal) in zip(samples,positions):
                identity=tuple(sample['identity'])
                if identity in all_seen:raise ValueError('Repeated diagnostic window')
                all_seen.add(identity);identities.append(sample['identity']);ordinals.append(ordinal)
                terminal+=int(sample['action_valid'].sum()==0)
            loaded=stamp();encoded=encode_microbatch(runtime,samples,gens,decisions,config,stages);ready=stamp()
            loss,parts=runtime.loss(encoded);forward=stamp();optim.backward(loss);backward=stamp()
            for key,left,right in [('io_augmentation',begin,loaded),('encoders_prefill',loaded,ready),('forward',ready,forward),('backward',forward,backward)]:stages[key]=stages.get(key,0.)+right-left
            loss_sum+=float(loss.detach())*config.microbatch
            if micro%8==0 or micro==config.accumulation-1:
                monitor_start=time.perf_counter()
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                for line in csv.reader(apps.splitlines()):
                    if int(line[0])==os.getpid():process_peak=max(process_peak,int(line[1]))
                stages['memory_polling']=stages.get('memory_polling',0.)+time.perf_counter()-monitor_start
            if rank==0 and (micro+1)%max(1,config.accumulation//4)==0:
                print(json.dumps(dict(update=update,warmup=update==0,microsteps_completed=micro+1,microsteps_total=config.accumulation,elapsed_s=time.perf_counter()-start)),flush=True)
            del encoded,loss,parts,samples,gens,decisions,sample
        batches.close()
        allreduce_seconds=0.;original_allreduce=dist.all_reduce
        def measured_allreduce(*args,**kwargs):
            nonlocal allreduce_seconds
            begin=stamp();result=original_allreduce(*args,**kwargs);allreduce_seconds+=stamp()-begin;return result
        opt_start=stamp();dist.all_reduce=measured_allreduce
        try:stats=optim.step()
        finally:dist.all_reduce=original_allreduce
        opt_done=stamp();dist.barrier();done=stamp()
        assert all(p.grad is None for p in runtime.prefix.parameters())
        assert all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad)
        assert all(p._version==version for p,version in frozen.values())
        checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
        row=dict(update=update,warmup=update==0,elapsed_s=done-start,stages_s=stages,
            allreduce_s=allreduce_seconds,optimizer_excluding_allreduce_s=opt_done-opt_start-allreduce_seconds,
            end_barrier_s=done-opt_done,loss=loss_sum/256,optimizer=stats,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),sampled_process_peak_MiB=process_peak,
            identities=identities,ordinals=ordinals,terminal_examples=terminal,all_gradients_finite_checked_every_microstep=True,
            frozen_gradients_absent=True,frozen_parameter_versions_unchanged=True)
        report['updates'].append(row);save()
        gathered=[None]*world;dist.all_gather_object(gathered,row)
        if rank==0:
            flat=[tuple(identity) for r in gathered for identity in r['identities']]
            order=sorted(ordinal for r in gathered for ordinal in r['ordinals'])
            assert len(flat)==len(set(flat))==1024
            assert order==list(range(update*1024,(update+1)*1024))
            summary=dict(update=update,warmup=update==0,wall_s=max(r['elapsed_s'] for r in gathered),global_examples=1024,
                samples_per_s=1024/max(r['elapsed_s'] for r in gathered),global_distinct_windows=1024,
                global_ordinals_exact=True,loss=sum(r['loss'] for r in gathered)/world,
                ranks=[{k:v for k,v in r.items() if k not in ('identities','ordinals')} for r in gathered])
            (out/f'update{update}.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='ranks'}),flush=True)
    report['status']='PASS_BOUNDED_GLOBAL1024';report['full_S1_started']=False;save()
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
