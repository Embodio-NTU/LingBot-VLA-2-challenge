"""Bounded real v3 microbatch/finite-check sweep. Discards every test update.

Same checkpoint, 32 fixed real windows and explicit sample RNG for every
case. Full optimizer present. Does not write a training checkpoint or contact
cloud services. A subsequent real global1024 acceptance is required to deploy.
"""
import argparse,fcntl,importlib.util,json,os,time,signal,threading
from pathlib import Path

def independent_adam_counters(saved):
    """Keep immutable CPU checkpoint counters independent of CUDA Adam steps.

    PyTorch intentionally leaves noncapturable Adam's step tensor on CPU and
    returns it by reference during load_state_dict. Moment tensors move to CUDA;
    only the small CPU counters need cloning for repeated baseline restores.
    """
    adam = saved['optimizer']
    return dict(saved, optimizer=dict(adam, state={
        key: dict(slots, step=slots['step'].clone())
        for key, slots in adam['state'].items()}))

def main():
    p=argparse.ArgumentParser()
    for k in ('root','run','checkpoint','original-source','out','gpu','pause-receipt','lock-root'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--prior-sweep')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    paused=json.loads(Path(a.pause_receipt).read_text())
    assert paused['status']=='STOPPED_NO_OWNED_WORKERS'
    assert paused['checkpoint']==str(Path(a.checkpoint))
    lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from s1_supervisor import inventory,idle_devices,owned_processes,read_json
    assert a.gpu in idle_devices(inventory())
    for path in Path(a.run).glob('attempt_*/launch.json'):
        r=read_json(path);assert not owned_processes(r['token'],r['session'])
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['PRISMWAM_WEIGHTS_ROOT']=str(Path(a.root)/'weights')
    import torch
    from dataclasses import replace
    from s1_elastic import CheckpointStore,GlobalSampler,atomic_json,restore_local_rng
    from s1_logic import S1Config,sha256
    from s1_runtime import S1Runtime
    from s1_data import CleanWindows
    from s1_microbatch import encode_microbatch
    from s1_elastic_train import iter_batches
    from s1_optim import MasterOptimizer,checked_trainables
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    report=dict(status='LOADING',pid=os.getpid(),gpu=a.gpu,started=time.time(),rows=[],checks=[],
        training_mutated=False,global_batch_production=1024,diagnostic_samples=32,
        timing_scope='real data decode+augmentation, encoders, student+reference, backward, FP32 accumulation, Adam; single GPU no collective',
        source_sha256={f.name:sha256(f) for f in Path(__file__).parent.glob('*.py')})
    def save():atomic_json(out/'receipt.json',report)
    def stamp():torch.cuda.synchronize();return time.perf_counter()
    save()
    watch_stop=threading.Event()
    def stop_test(signum,frame):
        report['status']='YIELDED_OR_STOPPED';save();raise SystemExit(75)
    signal.signal(signal.SIGTERM,stop_test);signal.signal(signal.SIGINT,stop_test)
    def watch():
        while not watch_stop.wait(5):
            try:
                devices=inventory()
                if a.gpu not in devices or any(pid!=os.getpid() for pid in devices[a.gpu]['pids']):
                    os.kill(os.getpid(),signal.SIGTERM);return
            except Exception:
                os.kill(os.getpid(),signal.SIGTERM);return
    threading.Thread(target=watch,daemon=True).start()
    store=CheckpointStore(a.run);meta=store.verify(Path(a.checkpoint))
    report['checkpoint_manifest_sha256']=sha256(Path(a.checkpoint)/'manifest.json')
    base=json.loads((Path(a.run)/'base.json').read_text())['provenance']
    config=S1Config(**base['config']);assert config.prefix_trainable
    torch.manual_seed(config.seed)
    dataset=CleanWindows(base['data_manifest']['path'],'train',str(Path(a.root)/'reference/robotwin'),verify_hashes=False)
    runtime=S1Runtime(a.root,base['prefix_manifest']['path'],'cuda:0',config=config,optimize_vae_channels_last=config.vae_channels_last)
    named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    state=store.read_state(Path(a.checkpoint))
    saved_rng=torch.load(Path(a.checkpoint)/'rng_0.pt',map_location='cpu',weights_only=False)
    sampler=GlobalSampler(len(dataset),config.seed);sampler.load_state_dict(state['sampler'])
    positions=sampler.next_update()[:32]
    report.update(checkpoint_step=meta['step'],sample_positions=positions,trainable_tensors=len(named),
        trainable_parameters=sum(p.numel() for p in named.values()),status='RUNNING')
    frozen_versions=[(p,p._version) for m in (runtime.model,runtime.prefix) for p in m.parameters() if not p.requires_grad]
    optim=MasterOptimizer(named,config)
    original_path=Path(a.original_source)/'s1_optim.py'
    spec=importlib.util.spec_from_file_location('original_microbatch_optimizer',original_path)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    baseline_backward=original.MasterOptimizer.backward
    new_backward=MasterOptimizer.backward
    report['original_optimizer_sha256']=sha256(original_path)
    grads_reference=None;loss_reference=None;trace_reference=None
    deadline=time.monotonic()+1800
    def restore():
        assert all(int(s['step'])==meta['step'] for s in state['optim']['optimizer']['state'].values())
        optim.load_state_dict(independent_adam_counters(state['optim']))
        restore_local_rng(saved_rng)
        runtime.adapter.set_gain(config.gain_for_update(optim.update))
        runtime.set_anchor_scale(config.anchor_action_for_update(optim.update))
        assert optim.update==meta['step']
    def trace(encoded):
        return [[t.detach().cpu() for t in encoded[k]] for k in (3,4,6)]
    def compare_grads():
        # Full tensor comparison, chunked on GPU; no reliance on matching norms.
        sums={g:torch.zeros(4,device='cuda',dtype=torch.float64) for g in ('adapter','prefix')}
        for name,p in optim.master.items():
            assert p.grad is not None,name
            g='prefix' if name.startswith('prefix.') else 'adapter'
            x=p.grad.detach().flatten();ref=grads_reference[name].flatten()
            for first in range(0,x.numel(),1024*1024):
                v=x[first:first+1024*1024].double();r=ref[first:first+len(v)].to('cuda',dtype=torch.float64)
                sums[g]+=torch.stack(((v-r).square().sum(),r.square().sum(),v.square().sum(),(v*r).sum()))
        result={}
        for g,t in sums.items():
            diff,ref,cur,dot=t.tolist()
            result[g]=dict(relative_l2=(diff/max(ref,1e-30))**.5,cosine=dot/max((ref*cur)**.5,1e-30))
        return result
    active_profile=None
    original_reference=runtime.star_reference
    def measured_reference(encoded):
        if active_profile is None:return original_reference(encoded)
        start=stamp();result=original_reference(encoded);elapsed=stamp()-start
        active_profile['reference_forward']=active_profile.get('reference_forward',0.)+elapsed
        return result
    runtime.star_reference=measured_reference
    def run_case(batch,mode,repetitions=3):
        nonlocal grads_reference,loss_reference,trace_reference,active_profile
        optim.backward=(baseline_backward if mode=='per_parameter' else new_backward).__get__(optim)
        # First repetition checks semantics; remaining two are warmed timings.
        for rep in range(repetitions):
            report['active_case']=dict(batch=batch,mode=mode,repetition=rep);save()
            print(json.dumps({'event':'case_started',**report['active_case']}),flush=True)
            restore();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            plan=[positions[i:i+batch] for i in range(0,32,batch)]
            total=0.;traces=[];stages={};active_profile=stages if rep==0 else None;start=stamp()
            loader=iter(iter_batches(dataset,plan,config,meta['step']))
            for micro_index,_ in enumerate(plan):
                t0=stamp() if rep==0 else 0
                rows,(samples,gens,decisions)=next(loader)
                t1=stamp() if rep==0 else 0
                prof=None
                if batch==1 and rep==0 and micro_index==0 and not a.prior_sweep:
                    prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                    prof.__enter__()
                encoded=encode_microbatch(runtime,samples,gens,decisions,replace(config,microbatch=len(rows)),profile=active_profile)
                t2=stamp() if rep==0 else 0
                if rep==0 and micro_index==0:
                    args=encoded[2]
                    report.setdefault('shape_inventory',{})[str(batch)]={
                        'prefix_hidden':list(encoded[0].shape),'prefix_mask':list(encoded[1].shape),
                        'context':list(args['context'].shape),'rgb_tokens':list(args['rgb_pre']['tokens'].shape),
                        'depth':list(args['depth'].shape),'depth_condition':list(args['depth_condition'].shape),
                        'action':list(args['action'].shape)}
                    del args
                loss,parts=runtime.loss(encoded)
                t3=stamp() if rep==0 else 0
                optim.backward(loss*(config.accumulation*len(rows)/32))
                t4=stamp() if rep==0 else 0
                if prof is not None:
                    prof.__exit__(None,None,None)
                    events=prof.key_averages()
                    report.setdefault('profiles',[]).append(dict(batch=batch,mode=mode,
                        events=[dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,self_device_us=e.self_device_time_total)
                                for e in sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:25]],
                        synchronization=[dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total)
                                         for e in events if any(k in e.key.lower() for k in ('synchronize','isfinite','item','local_scalar'))]))
                    save()
                for label,delta in (('data_wait',t1-t0),('encoders',t2-t1),('student_and_reference',t3-t2),('backward_and_master_accumulation',t4-t3)):
                    stages[label]=stages.get(label,0.)+delta
                total+=float(loss.detach())*len(rows)/32
                if rep==0:traces.append(trace(encoded))
                del encoded,loss,parts,samples,gens,decisions
            accumulation_end=stamp()
            if rep==0:
                if grads_reference is None:
                    grads_reference={n:p.grad.detach().cpu() for n,p in optim.master.items()}
                    trace_reference=traces;loss_reference=total
                    comparison={g:dict(relative_l2=0.,cosine=1.) for g in ('adapter','prefix')}
                else:comparison=compare_grads()
                assembled=[[torch.cat([t[s][b] for t in traces]) for b in (0,1)] for s in range(3)]
                reference=[[torch.cat([t[s][b] for t in trace_reference]) for b in (0,1)] for s in range(3)]
                check=dict(batch=batch,mode=mode,loss=total,loss_relative=abs(total-loss_reference)/max(abs(loss_reference),1e-12),
                    targets_exact=all(torch.equal(x,y) for s,r in zip(assembled,reference) for x,y in zip(s,r)),
                    gradients=comparison,unused_prefix=list(optim.unused or []),
                    frozen_grad_absent=all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad))
                coverage={k:[] for k in ('language','vision','queries','bridge')}
                for name,parameter in optim.master.items():
                    category=('bridge' if not name.startswith('prefix.') else 'vision' if '.visual.' in name
                              else 'language' if '.language_model.' in name else 'queries')
                    coverage[category].append(parameter.grad.detach().float().square().sum())
                check['gradient_components']={k:dict(tensors=len(v),squared_norm=float(torch.stack(v).sum())) for k,v in coverage.items() if v}
                assert 'language' in check['gradient_components'] and 'vision' in check['gradient_components'],check
                assert all(v['squared_norm']>0 for v in check['gradient_components'].values()),check
                report['checks'].append(check);save()
                assert check['targets_exact'] and not check['unused_prefix'] and check['frozen_grad_absent'],check
                assert check['loss_relative']<=.01,check
                # Batching changes BF16 kernel/reduction arithmetic. The user
                # explicitly accepts this; exact B1 gradients are not required.
                # Keep broad direction/magnitude guards and all structural,
                # target/RNG, finite-gradient and frozen-weight checks above.
                check['gradient_norm_ratio']={g:(
                    sum(v['squared_norm'] for k,v in check['gradient_components'].items() if (k=='bridge')==(g=='adapter')) /
                    sum(v['squared_norm'] for k,v in report['checks'][0]['gradient_components'].items() if (k=='bridge')==(g=='adapter')))**.5
                    for g in ('adapter','prefix')}
                save()
                assert all(v['cosine']>=.995 for v in comparison.values()),check
                assert all(.8<=v<=1.25 for v in check['gradient_norm_ratio'].values()),check
            before_step=stamp();optim.microstep=config.accumulation
            stats=optim.step();end=stamp()
            assert all(int(s['step'])==meta['step'] for s in state['optim']['optimizer']['state'].values())
            assert all(p._version==v for p,v in frozen_versions),'Frozen parameter mutated'
            row=dict(batch=batch,mode=mode,repetition=rep,warmup=rep==0,loss=total,profile_stages_s=stages if rep==0 else None,
                elapsed_s=(accumulation_end-start)+(end-before_step),accumulation_s=accumulation_end-start,
                adam_s=end-before_step,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,optimizer=stats)
            report['rows'].append(row);save();print(json.dumps(row),flush=True)
        rows=[r for r in report['rows'] if r['batch']==batch and r['mode']==mode and (not r['warmup'] or repetitions==1)]
        return dict(batch=batch,mode=mode,elapsed_s=sum(r['elapsed_s'] for r in rows)/len(rows),
                    peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in rows),
                    peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in rows))
    try:
        import gc
        passed=[];lo=0;hi=None
        if a.prior_sweep:
            prior=json.loads(Path(a.prior_sweep).read_text())
            assert prior['checkpoint_manifest_sha256']==report['checkpoint_manifest_sha256']
            assert prior['original_optimizer_sha256']==report['original_optimizer_sha256']
            old=[r for r in prior['rows'] if r['batch']==1 and r['mode']=='per_parameter' and not r['warmup']]
            assert len(old)==2
            baseline={'elapsed_s':sum(r['elapsed_s'] for r in old)/len(old)}
            run_case(1,'batched',repetitions=1)  # fresh full gradient reference
            first=next(r for r in prior['passed_candidates'] if r['batch']==1)
            passed.append(first);report['passed_candidates']=[first];lo=1
            report['reused_b1_measurement']={'receipt':a.prior_sweep,'sha256':sha256(a.prior_sweep),'baseline':baseline}
            report['numerical_acceptance']='User accepts BF16 batching differences; structural/RNG/finite/frozen checks plus direction and norm sanity'
        else:
            baseline=run_case(1,'per_parameter')
        total_GiB=torch.cuda.get_device_properties(0).total_memory/2**30
        queue=[2,4,8,16,32] if a.prior_sweep else [1,2,4,8,16,32]
        while queue:
            if time.monotonic()>deadline:raise TimeoutError('Bounded sweep time exhausted')
            batch=queue.pop(0);mode='batched'
            try:
                result=run_case(batch,mode);passed.append(result)
                report.setdefault('passed_candidates',[]).append(result)
                if result['peak_reserved_GiB']<=total_GiB*.90:
                    lo=max(lo,batch)
                else:
                    hi=batch if hi is None else min(hi,batch)
                    report.setdefault('failed_candidates',[]).append(dict(batch=batch,reason='LESS_THAN_TEN_PERCENT_RESERVED_MEMORY_HEADROOM'))
                    report['first_failed_batch']=report.get('first_failed_batch',batch)
            except torch.cuda.OutOfMemoryError as exc:
                report.setdefault('failed_candidates',[]).append(dict(batch=batch,reason='CUDA_OOM',error=str(exc)))
                hi=batch if hi is None else min(hi,batch)
                report['first_failed_batch']=report.get('first_failed_batch',batch)
            # Clear a failed autograd graph only after its exception frame exits.
            for p in named.values():p.grad=None
            optim.optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();save()
            if hi is not None:
                queue=[] if hi-lo<=1 else [(lo+hi)//2]
        if not passed:raise RuntimeError('No safe candidate')
        total_GiB=torch.cuda.get_device_properties(0).total_memory/2**30
        safe=[r for r in passed if r['peak_reserved_GiB']<=total_GiB*.90]
        if not safe:raise RuntimeError('No candidate with ten-percent reserved-memory headroom')
        best=min(safe,key=lambda r:r['elapsed_s'])
        report.update(status='PASS_SINGLE_GPU_SWEEP',max_tested=max([r['batch'] for r in passed]+[r['batch'] for r in report.get('failed_candidates',[])]),
            maximum_no_oom_batch=max(r['batch'] for r in passed),maximum_stable_with_headroom=max(r['batch'] for r in safe),
            maximum_is_lower_bound=not any(r['reason']=='CUDA_OOM' for r in report.get('failed_candidates',[])),best_candidate=dict(best,single_gpu_speedup=baseline['elapsed_s']/best['elapsed_s']))
    except Exception as exc:
        report.update(status='FAIL',error=repr(exc));raise
    finally:
        watch_stop.set();report['finished']=time.time();save()
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':main()
