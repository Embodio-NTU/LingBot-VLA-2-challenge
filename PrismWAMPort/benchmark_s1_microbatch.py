"""Bounded one-GPU warmed B4/B8/B16 full-pipeline diagnostic, never a training launch."""
import argparse,csv,fcntl,json,os,subprocess,time
from pathlib import Path
from s1_batch_validation import validate_batch_correctness


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','prefix-export','ready-receipt','out','gpu','lock-root'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--exclude-gpu',required=True)
    p.add_argument('--batches',type=int,nargs='+',choices=(4,8,16),default=[4,8,16])
    a=p.parse_args()
    if a.batches != sorted(set(a.batches)):
        p.error('--batches must be distinct and increasing')
    assert a.gpu!=a.exclude_gpu
    assert json.loads(Path(a.ready_receipt).read_text())['status'] in ('COMPLETE','PASS_CACHE_MANIFEST_MODEL_COMPATIBILITY')
    out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
    lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert any(u.strip()==a.gpu and int(m)<=8 and int(v)==0 for u,m,v in rows) and a.gpu not in apps
    (out/'launch.json').write_text(json.dumps(dict(pid=os.getpid(),gpu_uuid=a.gpu,
        excluded_finalizer_gpu=a.exclude_gpu,lock_held=True,started_unix=time.time()),indent=2))
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu;os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['PRISMWAM_WEIGHTS_ROOT']=str(Path(a.root)/'weights')
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from dataclasses import replace
    from s1_data import CleanWindows
    from s1_logic import S1Config,generator,sha256
    from s1_runtime import S1Runtime
    from s1_batched import encode_batch
    from s1_optim import MasterOptimizer,checked_trainables
    torch.set_num_threads(4);torch.manual_seed(20261022);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    full=json.loads(Path(a.manifest).read_text());records=[];tasks=set()
    for r in full['episodes']:
        if r['split']=='train' and r['task'] not in tasks:
            records.append(dict(r));tasks.add(r['task'])
        if len(records)==16:break
    assert len(records)==16
    # Read actual source length to include real terminal and ordinary windows.
    import h5py
    for i,r in enumerate(records):
        with h5py.File(r['path'],'r') as h:length=len(h['joint_action/vector'])
        r['anchors']=[length-1 if i%3==0 else (0 if i%3==1 else length//2)]
    small=dict(full,episodes=records,development_split='bounded sixteen distinct task/windows for throughput only')
    manifest=out/'manifest.json';manifest.write_text(json.dumps(small,indent=2))
    dataset=CleanWindows(manifest,'train',str(Path(a.root)/'reference/robotwin'))
    config=S1Config();report=dict(status='RUNNING',gpu_uuid=a.gpu,pid=os.getpid(),world_size_measured=1,
        production_world_size=4,production_global_batch=64,local_examples_per_update=16,
        recipe_sha256=full['approved_raw_recipe_sha256'],source_manifest_sha256=sha256(a.manifest),
        stages=dict(prefix='batched',rgb_prefill='batched',clip='serial released B1 helper',
            condition_vae='serial released B1 helper',rgb_and_target_vaes='batched API; implementation may loop'),
        encoded_feature_cache=False,text_cache='exact-prompt CPU LRU256MiB',
        disk_scope='real HDF5/JPEG decode and augmentation; OS page cache is not flushed, not cold-storage bandwidth',
        optimizer_scope='sixteen distinct samples per optimizer step; one warmup and two measured real-file updates per batch; reset adapter/optimizer for each repetition; distributed allreduce not timed',
        source_hashes={f.name:sha256(f) for f in Path(__file__).parent.glob('*.py') if f.name.startswith('s1_') or f.name in ('prefix.py','prefix_patch.py','adapter.py','benchmark_s1_microbatch.py')},
        initialization='diagnostic gates0.01 to exercise VLM paths; weights/outputs never used as a training checkpoint',
        rows=[],correctness={})
    def save():
        pending=out/'receipt.tmp';pending.write_text(json.dumps(report,indent=2));os.replace(pending,out/'receipt.json')
    def stamp():torch.cuda.synchronize();return time.perf_counter()
    def load(i):
        gen=generator(config.seed,'train',4*i)
        dec=config.decisions(300,gen)
        sample=dataset.get(i,gen,bool(dec['photo']),bool(dec['style']))
        return sample,gen.get_state(),dec
    start=time.perf_counter();resident=[load(i) for i in range(16)]
    report['initial_file_decode_augmentation_s']=time.perf_counter()-start
    report['identities']=[r[0]['identity'] for r in resident]
    assert len({tuple(x) for x in report['identities']})==16
    report['terminal_examples']=sum(int(r[0]['action_valid'].sum())==0 for r in resident)
    runtime=S1Runtime(a.root,a.prefix_export,'cuda:0');named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    with torch.no_grad():
        for layer in runtime.adapter.layers:layer.theta.fill_(.01)
    initial={n:v.detach().cpu().clone() for n,v in named.items()}
    report['model_load_and_resident_setup_s']=time.perf_counter()-start;save()
    def reset():
        with torch.no_grad():
            for n,v in named.items():v.copy_(initial[n]);v.grad=None
    def gens(rows):return [torch.Generator().set_state(r[1]) for r in rows]
    def sample_rows(rows):return [r[0] for r in rows]
    def decision_rows(rows):return [r[2] for r in rows]
    # Compare original B1 encoding to new B1 and preserve actual target/noise traces.
    original=runtime.encode(resident[0][0],gens(resident[:1])[0],resident[0][2],config)
    modified=encode_batch(runtime,sample_rows(resident[:1]),gens(resident[:1]),decision_rows(resident[:1]),config)
    report['correctness']['B1_original_targets_exact']=all(torch.equal(x,y) for x,y in zip(original[3],modified[3]))
    report['correctness']['B1_original_timesteps_exact']=all(torch.equal(x,y) for x,y in zip(original[4],modified[4]))
    with torch.no_grad():
        x,_=runtime.loss(original);y,_=runtime.loss(modified)
        report['correctness']['B1_original_loss_abs_difference']=float(abs(x-y))
    assert report['correctness']['B1_original_targets_exact'] and report['correctness']['B1_original_timesteps_exact']
    if report['correctness']['B1_original_loss_abs_difference'] != 0:
        raise ValueError('B1 wrapper changed the original runtime loss')
    del original,modified,x,y
    references=[]
    for row in resident:
        encoded=encode_batch(runtime,[row[0]],gens([row]),[row[2]],config)
        with torch.no_grad():loss,parts=runtime.loss(encoded)
        references.append(dict(targets=[x.cpu() for x in encoded[3]],timesteps=[x.cpu() for x in encoded[4]],
            masks=[x.cpu() for x in encoded[6]],hidden=encoded[0].cpu(),hidden_mask=encoded[1].cpu(),loss=float(loss)))
        del encoded,loss,parts
    deadline=time.monotonic()+1200
    previous_peak=None;previous_batch=None;baseline=torch.cuda.memory_allocated()
    try:
        for batch in a.batches:
            if time.monotonic()>deadline:report['stop_reason']='twenty-minute measured-test budget';break
            free,total=torch.cuda.mem_get_info()
            if previous_peak is not None and baseline+1.1*(batch/previous_batch)*max(0,previous_peak-baseline)>.8*total:
                report['stop_reason']='next batch would exceed conservative80% memory budget';break
            torch.cuda.empty_cache()
            reset()
            encoded=encode_batch(runtime,sample_rows(resident[:batch]),gens(resident[:batch]),decision_rows(resident[:batch]),config)
            correct=dict(batch=batch)
            correct['timesteps_exact']=all(torch.equal(t.cpu(),torch.cat([r['timesteps'][j] for r in references[:batch]])) for j,t in enumerate(encoded[4]))
            correct['target_max_abs_difference']=[float((t.cpu()-torch.cat([r['targets'][j] for r in references[:batch]])).abs().max()) for j,t in enumerate(encoded[3])]
            correct['masks_exact']=all(torch.equal(t.cpu(),torch.cat([r['masks'][j] for r in references[:batch]])) for j,t in enumerate(encoded[6]))
            loss,parts=runtime.loss(encoded);expected=sum(r['loss'] for r in references[:batch])/batch
            correct['mean_single_loss']=expected;correct['batched_loss']=float(loss.detach())
            correct['loss_relative_difference']=abs(correct['batched_loss']-expected)/max(abs(expected),1e-12)
            loss.backward();correct['all_adapter_gradients_finite']=all(v.grad is not None and torch.isfinite(v.grad).all() for v in named.values())
            correct['frozen_gradients_absent']=all(v.grad is None for v in runtime.prefix.parameters()) and all(v.grad is None for v in runtime.model.parameters() if not v.requires_grad)
            report['correctness'][str(batch)]=correct
            save()
            validate_batch_correctness(correct)
            del encoded,loss,parts;reset();save()
            for repetition in range(3):
                mode='real_file_decode'
                reset();local_config=replace(config,accumulation=16//batch)
                optim=MasterOptimizer(named,local_config)
                stages={};total_loss=0.;process_peak=0;torch.cuda.reset_peak_memory_stats();begin=stamp()
                for first in range(0,16,batch):
                    t=stamp();items=resident[first:first+batch] if mode=='resident_inputs' else [load(i) for i in range(first,first+batch)]
                    io=stamp();encoded=encode_batch(runtime,sample_rows(items),gens(items),decision_rows(items),local_config,stages)
                    ready=stamp();loss,parts=runtime.loss(encoded);forward=stamp();optim.backward(loss);backward=stamp()
                    for key,left,right in [('io_augmentation',t,io),('encoders_prefill',io,ready),('forward',ready,forward),('backward',forward,backward)]:stages[key]=stages.get(key,0.)+right-left
                    total_loss+=float(loss.detach())*batch
                    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                    for line in csv.reader(apps.splitlines()):
                        if int(line[0])==os.getpid():process_peak=max(process_peak,int(line[1]))
                    del encoded,loss,parts,items
                before=stamp();stats=optim.step();end=stamp();stages['optimizer']=end-before
                row=dict(batch=batch,mode=mode,repetition=repetition,warmup=repetition==0,local_accumulation=16//batch,local_examples=16,
                    production_global_batch_if_four_ranks=4*batch*(16//batch),elapsed_s=end-begin,samples_per_s=16/(end-begin),
                    stages_s=stages,loss=total_loss/16,optimizer=stats,peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),process_peak_MiB=process_peak)
                report['rows'].append(row);previous_peak=max(previous_peak or 0,row['peak_allocated']);previous_batch=batch;save();print(json.dumps(row),flush=True)
                del optim
        assert report['rows']
        report['status']='CHECKING'
        report['largest_tested_batch']=max(r['batch'] for r in report['rows'])
        real=[r for r in report['rows'] if not r['warmup']]
        report['means']={str(b):dict(mean_s=sum(r['elapsed_s'] for r in real if r['batch']==b)/2, samples_per_s=32/sum(r['elapsed_s'] for r in real if r['batch']==b)) for b in sorted({r['batch'] for r in real})}
        report['best_real_file_batch']=int(max(report['means'],key=lambda b:report['means'][b]['samples_per_s']))
        reference=next(r for r in real if r['batch']==4)
        report['same_16_window_loss_and_grad_norm_checks']=[dict(batch=r['batch'],loss_relative=abs(r['loss']-reference['loss'])/max(abs(reference['loss']),1e-12),grad_norm_relative=abs(r['optimizer']['grad_norm']-reference['optimizer']['grad_norm'])/max(abs(reference['optimizer']['grad_norm']),1e-12)) for r in real]
        assert all(r['loss_relative']<=.01 and r['grad_norm_relative']<=.02 for r in report['same_16_window_loss_and_grad_norm_checks'])
        report['long_S1_started']=False;report['status']='PASS_WARMED_MICROBATCH_SWEEP';save()
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        # CUDA context releases when this process exits; caller verifies absence.
        (out/'release.json').write_text(json.dumps(dict(lock_released=True,pid=os.getpid()),indent=2))


if __name__=='__main__':main()
