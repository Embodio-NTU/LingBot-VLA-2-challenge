"""Bounded before/after prefix parity and timing on existing real inputs."""
import argparse,csv,fcntl,json,os,subprocess,time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    for name in ('root','out','gpu','lock-root','manifest','prefix-export'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    lock=open(Path(args.lock_root)/(args.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
    assert any(u.strip()==args.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows)
    assert args.gpu not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',PRISMWAM_WEIGHTS_ROOT=str(root/'weights'))
    (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpu_uuid=args.gpu,started_unix=time.time(),lock_held=True),indent=2))
    import torch
    from s1_runtime import S1Runtime
    from s1_data import CleanWindows
    from s1_logic import S1Config,generator,sha256
    from s1_batched import cat_prefix_inputs
    from prefix_patch import install_patch_projection
    from adapter import predict_noise
    from s1_optim import checked_trainables
    torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    report=dict(status='RUNNING',optimizer_updates=0,full_training_started=False,world_size=1,
        source_hashes={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('prefix.py','prefix_patch.py','profile_prefix.py','s1_runtime.py')},timings={},parity={})
    def save():
        pending=out/'receipt.tmp';pending.write_text(json.dumps(report,indent=2));os.replace(pending,out/'receipt.json')
    try:
        runtime=S1Runtime(root,args.prefix_export,'cuda:0',optimize_prefix_patch=False)
        dataset=CleanWindows(args.manifest,'train',str(root/'reference/robotwin'));config=S1Config();samples=[];states=[];decisions=[]
        for i in range(4):
            gen=generator(config.seed,'train',4*i);dec=config.decisions(300,gen)
            samples.append(dataset.get(i,gen,bool(dec['photo']),bool(dec['style'])));states.append(gen.get_state());decisions.append(dec)
        report['identities']=[s['identity'] for s in samples]
        wrapper=runtime.prefix.flow.qwenvl_with_expert.qwenvl.model.visual.patch_embed
        original=wrapper.forward
        install_patch_projection(wrapper);optimized=wrapper.forward
        report['cudnn']=dict(enabled=torch.backends.cudnn.enabled,available=torch.backends.cudnn.is_available(),version=torch.backends.cudnn.version(),deterministic=torch.backends.cudnn.deterministic)
        def prepare(batch):return cat_prefix_inputs([runtime.prefix_inputs(s) for s in samples[:batch]])
        def measure(batch,mode,inputs):
            wrapper.forward=original if mode=='original' else optimized
            rows=[];torch.cuda.reset_peak_memory_stats()
            for step in range(4):
                torch.cuda.synchronize();start=time.perf_counter();prepared=prepare(batch);torch.cuda.synchronize();ready=time.perf_counter()
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                begin.record();result=runtime.prefix(**prepared);end.record();torch.cuda.synchronize()
                rows.append(dict(warmup=step==0,preparation_wall_s=ready-start,prefix_wall_s=time.perf_counter()-ready,prefix_cuda_event_ms=begin.elapsed_time(end)))
                del result
            return dict(samples=rows,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        for batch in (1,4):
            inputs=prepare(batch);report['input_shapes_B'+str(batch)]={k:list(v.shape) for k,v in inputs.items()}
            wrapper.forward=original;before=runtime.prefix(**inputs)
            wrapper.forward=optimized;after=runtime.prefix(**inputs)
            parity=dict(hidden_exact=torch.equal(before[0],after[0]),hidden_max_abs_difference=float((before[0]-after[0]).abs().max()),mask_exact=torch.equal(before[1],after[1]),kv_layers=len(before[2]),kv_exact=before[2].keys()==after[2].keys())
            for layer,cache in before[2].items():
                parity['kv_exact'] &= all(torch.equal(value,after[2][layer][key]) for key,value in cache.items())
            report['parity'][str(batch)]=parity;save();print(json.dumps(dict(batch=batch,parity=parity)),flush=True)
            assert parity['hidden_exact'] and parity['mask_exact'] and parity['kv_exact']
            del before,after
            for mode in ('original','optimized'):
                report['timings'][f'B{batch}_{mode}']=measure(batch,mode,inputs);save()
                print(json.dumps({f'B{batch}_{mode}':report['timings'][f'B{batch}_{mode}']}),flush=True)
        wrapper.forward=optimized
        # Actual early and terminal encodes exercise the unchanged zero-gate contract.
        checks=[]
        for i in (0,1):
            encoded=runtime.encode(samples[i],torch.Generator().set_state(states[i]),decisions[i],config)
            hidden,mask,call_args,*_=encoded
            base_args={k:v for k,v in call_args.items() if k not in ('depth_clip_keep','depth_context_mask','drop_depth_rgb_edge')}
            with torch.no_grad():
                expected=runtime.model._predict_depth_action_noise(**base_args)
                actual=predict_noise(runtime.model,**base_args,vlm_payload=runtime.adapter.payload(hidden,mask))
                exact=[torch.equal(a,b) for a,b in zip(expected,actual)]
            assert all(exact)
            loss,_=runtime.loss(encoded);loss.backward()
            named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
            finite=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in named.values())
            frozen=all(p.grad is None for p in runtime.prefix.parameters()) and all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad)
            assert finite and frozen
            checks.append(dict(identity=samples[i]['identity'],zero_gate_predictions_exact=exact,loss=float(loss.detach()),all_adapter_gradients_finite=finite,frozen_gradients_absent=frozen))
            for p in named.values():p.grad=None
            del encoded,expected,actual,loss
        report['zero_gate_and_backward']=checks
        report['status']='PASS_EXACT_PREFIX_OPTIMIZATION';save()
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        (out/'release.json').write_text(json.dumps(dict(pid=os.getpid(),lock_released=True),indent=2))


if __name__=='__main__':main()
