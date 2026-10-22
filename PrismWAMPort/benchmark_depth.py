"""Bounded, isolated, same-settings depth teacher throughput/VRAM benchmark."""
import argparse,csv,fcntl,json,os,resource,subprocess,sys,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--lock-root',required=True);p.add_argument('--gpu',required=True)
p.add_argument('--diagnose',action='store_true');p.add_argument('--tokens',type=int,default=256);p.add_argument('--level',type=int,default=3);p.add_argument('--batches',type=int,nargs='+',default=[1,4,8,16]);p.add_argument('--min-seconds',type=float,default=5.);p.add_argument('--moge',required=True);p.add_argument('--mdm',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
assert not any(a.gpu in x for x in apps.splitlines())
assert any(uuid.strip()==a.gpu and int(mem)<=8 and int(util)==0 for uuid,mem,util in rows)
os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
import numpy as np,torch,h5py
from s1_logic import sha256
from estimated_depth import normalize_intrinsics
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
vision=root/'reference/formal-10500-utils/training-source/lingbotvla/models/vla/vision_models'
sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel
torch.set_num_threads(4)
report={'status':'RUNNING','gpu_uuid':a.gpu,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'input_hw':[240,320],'num_tokens':a.tokens or None,'resolution_level':a.level,'apply_mask':False,'enable_depth_mask':False,
        'precision':'FP32 parameters; source MoGe FP16 autocast, MDM BF16 autocast; FP32 output geometry',

        'compile_requested':False,'teacher_passes_per_view':'one MoGe infer then one MDM infer; no iterative refinement loop',
        'source_timer':'old19.93s excluded loading but included first-call/decode/transfers/both teachers/HDF5/PNG/history reads',
        'weights':{'moge_sha256':sha256(a.moge),'mdm_sha256':sha256(a.mdm)},'batches':[]}
def save(): (out/'receipt.json').write_text(json.dumps(report,indent=2))
def stamp(): torch.cuda.synchronize();return time.perf_counter()
peaks={'nvidia_smi_process_mib':0,'cpu_rss_bytes':0};stop=threading.Event()
def monitor():
    import psutil
    process=psutil.Process()
    while not stop.is_set():
        peaks['cpu_rss_bytes']=max(peaks['cpu_rss_bytes'],process.memory_info().rss)
        text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
        for line in text.splitlines():
            pid,mem=line.split(',')
            if int(pid)==os.getpid():peaks['nvidia_smi_process_mib']=max(peaks['nvidia_smi_process_mib'],int(mem))
        stop.wait(.2)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
try:
    begin=time.perf_counter();moge=MoGeModel.from_pretrained(a.moge).cuda().eval().requires_grad_(False);stamp()
    report['moge_load_s']=time.perf_counter()-begin;report['moge_resident_allocated']=torch.cuda.memory_allocated()
    begin=time.perf_counter();mdm=MDMModel.from_pretrained(a.mdm).cuda().eval().requires_grad_(False);stamp()
    report['mdm_load_s']=time.perf_counter()-begin;report['both_resident_allocated']=torch.cuda.memory_allocated()
    report['model_parameter_dtypes']=[str(next(moge.parameters()).dtype),str(next(mdm.parameters()).dtype)]
    report['token_ranges']=[moge.num_tokens_range,mdm.num_tokens_range]
    report['resolved_tokens']=[a.tokens or int(x[0]+a.level/9*(x[1]-x[0])) for x in report['token_ranges']]
    grids=[[round((n/(320/240))**.5),round((n*(320/240))**.5)] for n in report['resolved_tokens']]
    report['actual_patch_grids_hw']=grids;report['backbone_inputs_hw']=[[h*14,w*14] for h,w in grids]
    save()
    records=[]
    for task in ('click_bell','place_dual_shoes','dump_bin_bigbin'):
        file=root/'data/official_clean/extracted'/task/'aloha-agilex_clean_50/data/episode0.hdf5'
        with h5py.File(file,'r') as h:
            n=len(h['joint_action/vector'])
            for cam in ('head_camera','left_camera','right_camera'):
                for frame in (0,min(16,n-1),n-1): records.append((str(file),cam,frame))
    records=records[:24]
    def decode(selected):
        images=[];ks=[]
        for path,cam,frame in selected:
            with h5py.File(path,'r') as h:
                g=h['observation/'+cam]
                images.append(decode_rgb_frame(g['rgb'][frame],str(root/'reference/robotwin')))
                ks.append(g['intrinsic_cv'][frame])
        return torch.from_numpy(np.stack(images)).permute(0,3,1,2),torch.from_numpy(np.stack(ks))
    start=time.perf_counter();raw,k=decode(records);report['decode_24_views_s']=time.perf_counter()-start
    @torch.inference_mode()
    def run(rgb,k):
        start=stamp();image=rgb.cuda().float()/255.;intr=normalize_intrinsics(k,240,320).cuda();transfer=stamp()
        first=moge.infer(image,resolution_level=a.level,num_tokens=a.tokens or None,apply_mask=False)['depth'];mo=stamp()
        second=mdm.infer(image,depth_in=first,intrinsics=intr,resolution_level=a.level,num_tokens=a.tokens or None,apply_mask=False,enable_depth_mask=False)['depth'];md=stamp()
        result=second.cpu();copied=stamp()
        return result,{'h2d_s':transfer-start,'moge_s':mo-transfer,'mdm_s':md-mo,'d2h_s':copied-md,'total_s':copied-start}
    first,timing=run(raw[:1],k[:1]);report['first_call']=timing;report['first_call_peak_allocated']=torch.cuda.max_memory_allocated();report['first_call_peak_reserved']=torch.cuda.max_memory_reserved();report['first_call_process_peak_mib']=peaks['nvidia_smi_process_mib'];save();print(json.dumps({'first_call':timing,'residency_bytes':report['both_resident_allocated']}),flush=True)
    for _ in range(2):run(raw[:1],k[:1])
    baseline=None
    for batch in a.batches:
        run(raw[:batch],k[:batch]) # Separate batch-shape warmup.
        torch.cuda.reset_peak_memory_stats();peaks['nvidia_smi_process_mib']=0;peaks['cpu_rss_bytes']=0
        trials=[];outputs=None
        trial_start=time.perf_counter()
        while len(trials)<2 or time.perf_counter()-trial_start<a.min_seconds:
            totals={key:0. for key in ('h2d_s','moge_s','mdm_s','d2h_s','total_s')};chunks=[]
            for i in range(0,len(raw),batch):
                d,t=run(raw[i:i+batch],k[i:i+batch]);chunks.append(d)
                for key in totals:totals[key]+=t[key]
            outputs=torch.cat(chunks);trials.append(totals)
        mean={key:sum(t[key] for t in trials)/len(trials) for key in trials[0]}
        if baseline is None:baseline=outputs.clone()
        delta=(outputs-baseline).abs();rel=delta/baseline.abs().clamp_min(.1)
        compare={'max_abs_m':float(delta.max()),'mean_abs_m':float(delta.mean()),'p99_abs_m':float(torch.quantile(delta.flatten(),.99)),
                 'p99_relative':float(torch.quantile(rel.flatten(),.99)),
                 'accepted_for_cache':bool(torch.isfinite(outputs).all() and (outputs>0).all() and float(torch.quantile(delta.flatten(),.99))<.003 and float(torch.quantile(rel.flatten(),.99))<.01)}
        start=time.perf_counter()
        with h5py.File(out/f'bounded_batch{batch}.h5','x') as f:f.create_dataset('depth_m',data=outputs.numpy().astype(np.float16))
        write=time.perf_counter()-start
        result={'batch_size':batch,'unique_views':len(raw),'repeats':len(trials),'mean':mean,'views_per_s':len(raw)/mean['total_s'],
                'model_only_views_per_s':len(raw)/(mean['moge_s']+mean['mdm_s']),
                'end_to_end_views_per_s':len(raw)/(mean['total_s']+report['decode_24_views_s']+write),
                'write_fp16_hdf5_s':write,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),
                'nvidia_smi_sampled_peak_mib':peaks['nvidia_smi_process_mib'],'cpu_rss_peak_bytes':peaks['cpu_rss_bytes'],'vs_batch1':compare}
        report['batches'].append(result);save();print(json.dumps(result),flush=True)
    if a.diagnose:
        def differences(x,y):
            diff=(x-y).abs();rel=diff/y.abs().clamp_min(.1)
            return {'max_abs_m':float(diff.max()),'p99_abs_m':float(torch.quantile(diff.flatten(),.99)),
                    'mean_abs_m':float(diff.mean()),'max_relative':float(rel.max()),'p99_relative':float(torch.quantile(rel.flatten(),.99))}
        @torch.inference_mode()
        def staged_forward(rgb,k,fp32=False):
            image=rgb.cuda().float()/255.;intr=normalize_intrinsics(k,240,320).cuda()
            first=moge.infer(image,resolution_level=a.level,num_tokens=a.tokens or None,apply_mask=False,use_fp16=not fp32)['depth']
            second=mdm.infer(image,depth_in=first,intrinsics=intr,resolution_level=a.level,num_tokens=a.tokens or None,
                             apply_mask=False,enable_depth_mask=False,use_fp16=not fp32)['depth']
            return first.cpu(),second.cpu()
        # Same four heterogeneous images, permutation and batch-vs-single.
        comparison={}
        for fp32 in (False,True):
            one=[staged_forward(raw[i:i+1],k[i:i+1],fp32) for i in range(4)]
            single=[torch.cat([v[j] for v in one]) for j in range(2)]
            batch=staged_forward(raw[:4],k[:4],fp32)
            perm=torch.tensor([3,1,0,2]);inverse=torch.argsort(perm)
            shuffled=staged_forward(raw[:4][perm],k[:4][perm],fp32)
            comparison['fp32' if fp32 else 'source_mixed_precision']={
                'moge_batch_vs_single':differences(batch[0],single[0]),'mdm_batch_vs_single':differences(batch[1],single[1]),
                'moge_permutation':differences(shuffled[0][inverse],batch[0]),'mdm_permutation':differences(shuffled[1][inverse],batch[1])}
        report['batch_diagnostics']=comparison;save();print(json.dumps({'batch_diagnostics':comparison}),flush=True)
        # Sequential residency: preserve unquantized MoGe outputs, original
        # images and per-frame intrinsics. No FP16 intermediate cache here.
        mdm.cpu();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        firsts=[];start=stamp()
        with torch.inference_mode():
            for i in range(len(raw)):
                image=raw[i:i+1].cuda().float()/255.
                firsts.append(moge.infer(image,resolution_level=a.level,num_tokens=a.tokens or None,apply_mask=False)['depth'].cpu())
        firsts=torch.cat(firsts);torch.save(firsts,out/'staged_moge_fp32.pt');firsts=torch.load(out/'staged_moge_fp32.pt',weights_only=True)
        first_done=stamp();first_peak=torch.cuda.max_memory_allocated()
        moge.cpu();torch.cuda.empty_cache();mdm.cuda();torch.cuda.reset_peak_memory_stats();outputs=[]
        with torch.inference_mode():
            for i in range(len(raw)):
                image=raw[i:i+1].cuda().float()/255.;intr=normalize_intrinsics(k[i:i+1],240,320).cuda()
                outputs.append(mdm.infer(image,depth_in=firsts[i:i+1].cuda(),intrinsics=intr,resolution_level=a.level,
                    num_tokens=a.tokens or None,apply_mask=False,enable_depth_mask=False)['depth'].cpu())
        second_done=stamp();second_peak=torch.cuda.max_memory_allocated();outputs=torch.cat(outputs)
        report['sequential_residency']={'fp32_intermediate_roundtrip':True,'batch1_output_exact':torch.equal(outputs,baseline),
            'differences':differences(outputs,baseline),'moge_stage_s_including_save_load':first_done-start,
            'mdm_stage_s_including_model_transfer':second_done-first_done,'moge_peak_allocated':first_peak,'mdm_peak_allocated':second_peak}
        save();print(json.dumps({'sequential_residency':report['sequential_residency']}),flush=True)
    report['status']='BENCHMARK_COMPLETE';report['records']=records;save()
finally:
    stop.set();thread.join(timeout=2)
