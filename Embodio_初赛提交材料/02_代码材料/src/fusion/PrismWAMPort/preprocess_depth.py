"""Resumable raw RGB-only depth preprocessing worker; no affine corrections.

Writes full-episode memory-mappable FP16-meter sidecars and hash receipts.
Original RGB/actions/K/extrinsics remain linked read-only by episode SHA256.
"""
import argparse,fcntl,json,os,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True)
p.add_argument('--out',required=True);p.add_argument('--run',required=True);p.add_argument('--rank',type=int,required=True);p.add_argument('--world',type=int,required=True)
p.add_argument('--gpu',required=True);p.add_argument('--moge',required=True);p.add_argument('--mdm',required=True)
p.add_argument('--tokens',type=int,default=1200);p.add_argument('--batch',type=int,default=16);p.add_argument('--limit',type=int,default=0)
a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
import h5py,numpy as np,torch
from s1_logic import sha256
from s1_data import CAMERAS,RELEASE
from estimated_depth import normalize_intrinsics
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
root=Path(a.root);out=Path(a.out);run=Path(a.run);torch.set_num_threads(2)
vision=root/'reference/formal-10500-utils/training-source/lingbotvla/models/vla/vision_models'
sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel
recipe=json.loads((out/'recipe.json').read_text());recipe_hash=sha256(out/'recipe.json')
if sha256(a.moge)!=recipe['moge_sha256'] or sha256(a.mdm)!=recipe['mdm_sha256']:raise ValueError('Teacher hash mismatch')
if sha256(Path(__file__))!=recipe['worker_source_sha256']:raise ValueError('Worker source differs from versioned recipe')
records=json.loads(Path(a.manifest).read_text())
if records['revision']!=RELEASE or len(records['episodes'])!=2500:raise ValueError('Wrong prescribed corpus')
order=np.random.default_rng(20261022).permutation(len(records['episodes'])).tolist()
selected=[records['episodes'][i] for i in order[a.rank::a.world]]
if a.limit:selected=selected[:a.limit]
report={'status':'RUNNING','pid':os.getpid(),'rank':a.rank,'gpu_uuid':a.gpu,'recipe_sha256':recipe_hash,
        'started_unix':time.time(),'completed':0,'skipped_verified':0,'views':0,'bytes_written':0,'episodes':[],
        'times_s':{k:0. for k in ('hash_source','decode','h2d','moge','mdm','d2h','write_hash_fsync')}}
start=time.monotonic()
def save():
    report['elapsed_s']=time.monotonic()-start
    temp=run/f'worker{a.rank}.json.tmp';temp.write_text(json.dumps(report,indent=2));os.replace(temp,run/f'worker{a.rank}.json')
def stamp():torch.cuda.synchronize();return time.monotonic()
save()
try:
    load_start=time.monotonic();moge=MoGeModel.from_pretrained(a.moge).cuda().eval().requires_grad_(False)
    mdm=MDMModel.from_pretrained(a.mdm).cuda().eval().requires_grad_(False);stamp();report['model_load_s']=time.monotonic()-load_start
    torch.cuda.reset_peak_memory_stats()
    for record in selected:
        task,episode=record['task'],record['episode'];folder=out/task;folder.mkdir(exist_ok=True)
        final=folder/f'episode{episode}.pt';receipt=folder/f'episode{episode}.json';handle=open(folder/f'episode{episode}.lock','a')
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:
            if receipt.exists():
                prior=json.loads(receipt.read_text())
                if prior['recipe_sha256']!=recipe_hash or prior['source_sha256']!=record['sha256'] or not final.is_file() or sha256(final)!=prior['output_sha256']:
                    raise ValueError('Existing output failed verification; preserved: '+str(final))
                report['skipped_verified']+=1;save();continue
            if final.exists():raise ValueError('Unreceipted output preserved; manual verification needed: '+str(final))
            source=root/'data/official_clean/extracted'/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
            t=time.monotonic()
            if sha256(source)!=record['sha256']:raise ValueError('Source episode changed')
            report['times_s']['hash_source']+=time.monotonic()-t
            episode_start=time.monotonic()
            with h5py.File(source,'r') as h:
                length=len(h['joint_action/vector']);depths=torch.empty((3,length,240,320),dtype=torch.float16)
                for ci,cam in enumerate(CAMERAS):
                    group=h['observation/'+cam]
                    for first in range(0,length,a.batch):
                        last=min(first+a.batch,length);t=time.monotonic()
                        images=np.stack([decode_rgb_frame(group['rgb'][i],str(root/'reference/robotwin')) for i in range(first,last)])
                        pixel_k=np.asarray(group['intrinsic_cv'][first:last]);report['times_s']['decode']+=time.monotonic()-t
                        if images.shape[1:]!=(240,320,3):raise ValueError('Unexpected original camera resolution')
                        t=stamp();rgb=torch.from_numpy(images).permute(0,3,1,2).cuda().float()/255.
                        k=normalize_intrinsics(torch.from_numpy(pixel_k),240,320).cuda();transferred=stamp()
                        with torch.inference_mode():
                            initial=moge.infer(rgb,num_tokens=a.tokens,resolution_level=3,apply_mask=False)['depth'];moge_done=stamp()
                            estimated=mdm.infer(rgb,depth_in=initial,intrinsics=k,num_tokens=a.tokens,resolution_level=3,
                                apply_mask=False,enable_depth_mask=False)['depth'];mdm_done=stamp()
                            if not torch.isfinite(estimated).all() or (estimated<=0).any():raise ValueError('Nonfinite/nonpositive raw teacher depth')
                            # No geometry correction or quality-based frame dropping.
                            depth=estimated.cpu();copied=stamp();depths[ci,first:last]=depth.half()
                            if not torch.isfinite(depths[ci,first:last]).all():raise ValueError('FP16 depth overflow')
                        for name,left,right in [('h2d',t,transferred),('moge',transferred,moge_done),('mdm',moge_done,mdm_done),('d2h',mdm_done,copied)]:report['times_s'][name]+=right-left
                quantiles=[float(depths.min()),*torch.quantile(depths.flatten()[::64].float(),torch.tensor([.01,.5,.99])).tolist(),float(depths.max())]
            t=time.monotonic();pending=final.with_name(final.name+f'.pending.{os.getpid()}')
            payload={'source_sha256':record['sha256'],'source_path':str(source),'units':'meters','frames':list(range(length)),
                     'depth_m':depths,'calibration_accepted':False,'target_kind':'raw_rgb_teacher_metric_depth',
                     'recipe_sha256':recipe_hash,'note':'Versioned raw estimates; no GT labels, affine correction or clipping applied'}
            with open(pending,'xb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
            output_hash=sha256(pending);os.rename(pending,final)
            item={'task':task,'episode':episode,'frames':length,'views':3*length,'output':str(final),
                  'output_sha256':output_hash,'source_sha256':record['sha256'],'recipe_sha256':recipe_hash,
                  'depth_quantiles_m':quantiles,'middle_quantiles_sampling_stride':64,'sensible_depth_median':.05<quantiles[2]<10,'output_bytes':final.stat().st_size,'elapsed_s':time.monotonic()-episode_start}
            temporary=receipt.with_name(receipt.name+f'.pending.{os.getpid()}')
            with open(temporary,'x') as f:json.dump(item,f,indent=2);f.flush();os.fsync(f.fileno())
            os.rename(temporary,receipt);fd=os.open(folder,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
            report['times_s']['write_hash_fsync']+=time.monotonic()-t
            report['completed']+=1;report['views']+=length*3;report['bytes_written']+=item['output_bytes'];report['episodes'].append(item)
            report['peak_allocated']=torch.cuda.max_memory_allocated();report['peak_reserved']=torch.cuda.max_memory_reserved();save()
            print(json.dumps({'rank':a.rank,'completed':report['completed'],'views':report['views'],'elapsed_s':report['elapsed_s'],'latest':task+'/'+str(episode)}),flush=True)
        finally:
            fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
    report['status']='COMPLETE';save()
except BaseException as error:
    report['status']='FAILED';report['error']=repr(error);save();raise
