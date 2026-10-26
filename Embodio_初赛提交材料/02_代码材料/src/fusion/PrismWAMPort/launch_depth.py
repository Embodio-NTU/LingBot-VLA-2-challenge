"""Cooperative raw-depth launcher for explicit bounded/full preprocessing."""
import argparse,csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from s1_logic import sha256
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--run',required=True)
p.add_argument('--gpus',nargs='+',required=True);p.add_argument('--lock-root',required=True);p.add_argument('--moge',required=True);p.add_argument('--mdm',required=True)
p.add_argument('--tokens',type=int,default=1200);p.add_argument('--batch',type=int,default=16);p.add_argument('--limit',type=int,default=8);a=p.parse_args()
if len(set(a.gpus)) not in (4,8):raise ValueError('Explicitly select four or eight distinct GPUs')
root=Path(a.root);out=Path(a.out);run=Path(a.run);run.mkdir(exist_ok=False,parents=True);out.mkdir(exist_ok=True,parents=True)
handles=[]
for uuid in a.gpus:
    h=open(Path(a.lock_root)/(uuid+'.lock'),'a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(h)
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()))
if not all(any(u.strip()==gpu and int(mem)<=8 and int(util)==0 for u,mem,util in rows) for gpu in a.gpus):raise RuntimeError('Assigned GPU busy/missing')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if any(gpu in apps for gpu in a.gpus):raise RuntimeError('Assigned GPU has compute process')
worker=Path(__file__).with_name('preprocess_depth.py')
recipe={'version':'raw_moge2_mdm_metric_v1','revision':'3dc3b798668feb99ac61cc9086d84cbcc3d79186','num_tokens':a.tokens,'batch_size':a.batch,
        'resolution_level':3,'rgb_decoder':'official XPolicyLab legacy helper, no extra channel swap','input_hw':[240,320],
        'intrinsics':'original per-frame normalized K; MDM output point construction only','fov':'MoGe estimated, unchanged original pipeline',
        'moge_sha256':'16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6',
        'mdm_sha256':'d70c5191eab853d436763b35d40ff99d13534b4bcd43e4d02823656968159e5b',
        'worker_source_sha256':sha256(worker),'decoder_source_sha256':sha256(root/'reference/robotwin/XPolicyLab/utils/process_data.py'),
        'precision':'FP32 parameters, source MoGe FP16 / MDM BF16 autocast, FP16 raw meters on disk',
        'calibration':'none; raw versioned outputs retained for later optional correction','ground_truth_depth_used':False}
recipe_path=out/'recipe.json'
if recipe_path.exists():
    if json.loads(recipe_path.read_text())!=recipe:raise ValueError('Output recipe differs; use a new versioned root')
else:
    with open(recipe_path,'x') as f:json.dump(recipe,f,indent=2)
from recover_depth_sidecars import recover_sidecars
recovered=recover_sidecars(out,a.manifest)
(run/'recovered_sidecars.json').write_text(json.dumps(recovered,indent=2))
start=time.time();processes=[];logs=[]
env=dict(os.environ,PYTHONPATH=str(root/'runtime-extra')+':'+str(root/'PrismWAM/src'),OMP_NUM_THREADS='2')
try:
    for rank,gpu in enumerate(a.gpus):
        log=open(run/f'worker{rank}.log','x');logs.append(log)
        cmd=[sys.executable,str(worker),'--root',a.root,'--manifest',a.manifest,'--out',a.out,'--run',a.run,
             '--rank',str(rank),'--world',str(len(a.gpus)),'--gpu',gpu,'--moge',a.moge,'--mdm',a.mdm,
             '--tokens',str(a.tokens),'--batch',str(a.batch),'--limit',str(a.limit)]
        processes.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
    (run/'launch.json').write_text(json.dumps({'started_unix':start,'pids':[p.pid for p in processes],'supervisor_pid':os.getpid(),
        'gpus':a.gpus,'all_locks_held':True,'inventory':rows,'limit_per_worker':a.limit,'recipe':recipe},indent=2))
    codes=[p.wait() for p in processes];elapsed=time.time()-start
    results=[json.loads((run/f'worker{r}.json').read_text()) for r in range(len(a.gpus))]
    views=sum(x['views'] for x in results)
    report={'status':'COMPLETE' if all(x==0 for x in codes) else 'FAILED','returncodes':codes,'elapsed_including_load_s':elapsed,
            'views':views,'completed_episodes':sum(x['completed'] for x in results),'skipped_verified':sum(x['skipped_verified'] for x in results),
            'streaming_views_per_s':views/elapsed,'projected_full_hours':1656861/(views/elapsed)/3600 if views else None,
            'bytes_written':sum(x['bytes_written'] for x in results),'gpus':a.gpus,'pids':[p.pid for p in processes]}
    (run/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:
    for log in logs:log.close()
    for h in handles:fcntl.flock(h,fcntl.LOCK_UN);h.close()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    (run/'release.json').write_text(json.dumps({'locks_released':True,'selected_processes_absent':not any(gpu in apps for gpu in a.gpus)},indent=2))
