"""One-GPU real-window paired frozen Wan patch test; three updates per mode."""
import argparse,csv,fcntl,json,os,subprocess,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','prefix-export','out','gpu','lock-root'):p.add_argument('--'+name,required=True)
    a=p.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    handle=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if not any(u.strip()==a.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows) or a.gpu in apps:raise RuntimeError('GPU occupied')
        (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpu=a.gpu,started_unix=time.time(),lock_held=True),indent=2))
        os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8',PRISMWAM_WEIGHTS_ROOT=str(root/'weights'),TOKENIZERS_PARALLELISM='false')
        import torch,h5py
        from dataclasses import replace
        from s1_logic import S1Config,SampleStream,capture_rng,restore_rng,sha256
        from s1_data import CleanWindows
        from s1_runtime import S1Runtime
        from s1_microbatch import iter_microbatches,encode_microbatch
        from s1_optim import MasterOptimizer,checked_trainables
        from s1_train import digest
        torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        full=json.loads(Path(a.manifest).read_text());records=[];tasks=set()
        for row in full['episodes']:
            if row['split']=='train' and row['task'] not in tasks:
                row=dict(row);tasks.add(row['task'])
                with h5py.File(row['path'],'r') as h:length=len(h['joint_action/vector'])
                row['anchors']=[0,length//3,2*length//3,length-1];assert len(set(row['anchors']))==4
                records.append(row)
            if len(records)==8:break
        manifest=out/'manifest.json';manifest.write_text(json.dumps(dict(full,episodes=records,development_split='32 distinct windows for paired CPU-prefetch diagnostic'),indent=2))
        dataset=CleanWindows(manifest,'train',str(root/'reference/robotwin'));assert len(dataset)==32
        runtime=S1Runtime(root,a.prefix_export,'cuda:0')
        from s1_wan_patch import install_frozen_wan_patch
        patch_modules=install_frozen_wan_patch(runtime.model,False)
        named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
        with torch.no_grad():
            for layer in runtime.adapter.layers:layer.theta.fill_(.01)
        initial={n:p.detach().cpu().clone() for n,p in named.items()};rng=capture_rng()
        frozen={id(p):(p,p._version) for m in (runtime.model,runtime.prefix) for p in m.parameters() if not p.requires_grad}
        report=dict(status='RUNNING',pid=os.getpid(),gpu=a.gpu,rows=[],source_hashes={f.name:sha256(f) for f in Path(__file__).parent.glob('*.py') if f.name.startswith('s1_') or f.name in ('adapter.py','prefix.py','prefix_patch.py','benchmark_s1_wan_patch.py')},disk_scope='actual HDF5/JPEG and CPU augmentation; warm OS cache; no encoded feature cache')
        def save():(out/'receipt.json').write_text(json.dumps(report,indent=2))
        def stamp():torch.cuda.synchronize();return time.perf_counter()
        for optimized in (False,True):
            for module in patch_modules:module._s1_fast_frozen_patch=optimized
            with torch.no_grad():
                for n,p in named.items():p.copy_(initial[n]);p.grad=None
            restore_rng(rng);config=replace(S1Config(),microbatch=8,accumulation=4,cpu_prefetch=True)
            optim=MasterOptimizer(named,config);stream=SampleStream(len(dataset),config.seed)
            for update in range(3):
                torch.cuda.reset_peak_memory_stats();start=stamp();stages={};trace=[];losses=[];process_peak=0
                batches=iter_microbatches(dataset,stream,config,300,config.accumulation)
                for _ in range(config.accumulation):
                    begin=stamp();samples,gens,decisions,positions=next(batches);loaded=stamp()
                    encoded=encode_microbatch(runtime,samples,gens,decisions,config,stages);ready=stamp()
                    loss,parts=runtime.loss(encoded);forward=stamp();optim.backward(loss);backward=stamp()
                    for key,left,right in [('io_wait',begin,loaded),('encoders_prefill',loaded,ready),('forward',ready,forward),('backward',forward,backward)]:stages[key]=stages.get(key,0.)+right-left
                    trace.append(digest(dict(positions=positions,identities=[s['identity'] for s in samples],decisions=decisions,targets=encoded[3],timesteps=encoded[4],masks=encoded[6])))
                    losses.append(float(loss.detach()))
                    del encoded,loss,parts,samples,gens,decisions
                batches.close();optstart=stamp();stats=optim.step();end=stamp();stages['optimizer']=end-optstart
                assert all(p.grad is None and p._version==v for p,v in frozen.values())
                row=dict(optimized=optimized,update=update,warmup=update==0,elapsed_s=end-start,samples_per_s=32/(end-start),loss=sum(losses)/4,optimizer=stats,trace=trace,stages_s=stages,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),process_peak_MiB=process_peak,frozen_unchanged=True)
                report['rows'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='trace'}),flush=True)
            state=optim.state_dict();report['optimized_state_digest' if optimized else 'reference_state_digest']=digest({k:state[k] for k in ('master','optimizer','update','microstep')});del state,optim
        baseline=report['rows'][:3];candidate=report['rows'][3:]
        report['patch_calls']=[dict(fast=m._s1_patch_fast_calls,fallback=m._s1_patch_fallback_calls) for m in patch_modules]
        report['exact_comparison']={k:all(x[k]==y[k] for x,y in zip(baseline,candidate)) for k in ('trace','loss','optimizer')}
        report['exact_comparison']['final_master_optimizer_state']=report['reference_state_digest']==report['optimized_state_digest']
        assert all(report['exact_comparison'].values())
        report['means']={str(mode):sum(r['elapsed_s'] for r in report['rows'] if r['optimized']==mode and not r['warmup'])/2 for mode in (False,True)}
        report['throughput_ratio']=report['means']['False']/report['means']['True']
        report['status']='PASS_EXACT_WAN_PATCH_COMPARISON';report['full_S1_started']=False;save()
    finally:
        fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
        (out/'release.json').write_text(json.dumps(dict(pid=os.getpid(),lock_released=True,ended_unix=time.time()),indent=2))


if __name__=='__main__':main()
