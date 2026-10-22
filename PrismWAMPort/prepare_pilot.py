"""Bounded unique-frame teacher cache and conservative calibration pilot.

Only six episodes, explicit selected windows. Reuses each camera/frame once.
Raw and calibrated estimates are separate; unaccepted calibration is never
silently marked ready for S1. The training pilot can explicitly use raw targets.
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--gpu',required=True);p.add_argument('--lock-root',required=True)
p.add_argument('--moge',required=True);p.add_argument('--mdm',required=True);p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.root);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
lock=open(Path(a.lock_root)/(a.gpu+'.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
if a.gpu in apps:raise RuntimeError('GPU occupied')
os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
import cv2,h5py,numpy as np,torch
from PIL import Image
from s1_data import CAMERAS,RELEASE
from s1_logic import sha256,window_indices
from s1_calibration import fit_table
from estimated_depth import estimate_depth,normalize_intrinsics
from prismwam.datasets.xpolicylab_images import decode_rgb_frame
vision=root/'reference/formal-10500-utils/training-source/lingbotvla/models/vla/vision_models'
sys.path[:0]=[str(vision/'MoGe'),str(vision/'lingbot-depth')]
from moge.model.v2 import MoGeModel
from mdm.model.v2 import MDMModel
torch.set_num_threads(4)
moge=MoGeModel.from_pretrained(a.moge).cuda().eval().requires_grad_(False)
mdm=MDMModel.from_pretrained(a.mdm).cuda().eval().requires_grad_(False)
report={'status':'RUNNING','episodes':[],'batch_size':1,'batch_selection':'larger batches rejected by provisional3mm p99 equivalence test',
        'no_gt_depth':True,'revision':RELEASE,'gpu_uuid':a.gpu,'cache_key':'episode SHA256, camera, original frame, K, estimator hashes/settings',
        'moge_sha256':sha256(a.moge),'mdm_sha256':sha256(a.mdm)}
manifest={'revision':RELEASE,'episodes':[]}
def save():
    (out/'receipt.json').write_text(json.dumps(report,indent=2))
    (out/'pilot_manifest.json').write_text(json.dumps(manifest,indent=2))
for task in ('click_bell','place_dual_shoes','dump_bin_bigbin'):
    for episode in (0,1):
        base=root/'data/official_clean/extracted'/task/'aloha-agilex_clean_50'
        file=base/'data'/f'episode{episode}.hdf5';instruction=base/'instructions'/f'episode{episode}.json'
        start=time.perf_counter();raws=[];calibrated=[];checks=[];decode_report=[]
        with h5py.File(file,'r') as h:
            n=len(h['joint_action/vector'])
            anchors=sorted(set(list(range(min(24,n)))+[n-2,n-1])) if episode==0 else sorted(set([0,min(16,n-1),n-1]))
            frames=sorted(set(int(f) for t in anchors for f in window_indices(n,t)['depth']))
            for cam in CAMERAS:
                g=h['observation/'+cam];depths=[];corrected=[]
                for f in frames:
                    encoded=g['rgb'][f];image=decode_rgb_frame(encoded,str(root/'reference/robotwin'))
                    rgb=torch.from_numpy(image).permute(2,0,1)[None].cuda()
                    k=torch.from_numpy(g['intrinsic_cv'][f:f+1]);kn=normalize_intrinsics(k,240,320).cuda()
                    depth=estimate_depth(rgb,kn,moge,mdm)['depth'][0].cpu().numpy()
                    fixed,check=fit_table(depth,k[0].numpy(),g['extrinsic_cv'][f],g['cam2world_gl'][f],task,seed=f)
                    check.update(camera=cam,frame=f);checks.append(check)
                    depths.append(depth);corrected.append(fixed.astype(np.float32))
                    if f==frames[0]:
                        # Independent JPEG decoder check, not visual ground truth of semantic colors.
                        raw=np.frombuffer(encoded,dtype=np.uint8);cv=cv2.imdecode(raw,cv2.IMREAD_COLOR)
                        decode_report.append({'camera':cam,'legacy_jpeg':bool(raw[:2].tolist()==[255,216]),
                            'official_equals_opencv_bgr':bool(np.array_equal(image,cv)),
                            'official_equals_opencv_rgb':bool(np.array_equal(image,cv[...,::-1]))})
                        Image.fromarray(image).save(out/f'{task}_{episode}_{cam}_rgb.png')
                raws.append(np.stack(depths));calibrated.append(np.stack(corrected))
            joints=h['joint_action/vector'][:]
        # Require every selected frame pass AND stable per-camera scale/offset.
        stability={}
        for cam in CAMERAS:
            accepted=[c for c in checks if c['camera']==cam and c['accepted']]
            scales=[c['scale'] for c in accepted];offsets=[c['offset_m'] for c in accepted]
            stability[cam]={'accepted':len(accepted),'total':len(frames),
                'scale_range':float(np.ptp(scales)) if scales else None,'offset_range_m':float(np.ptp(offsets)) if offsets else None}
        accepted=all(v['accepted']==v['total'] and v['scale_range']<.1 and v['offset_range_m']<.05 for v in stability.values())
        sidecar={'source_sha256':sha256(file),'units':'meters','frames':frames,
                 'depth_m':torch.from_numpy(np.stack(raws)).half(),'calibrated_depth_m':torch.from_numpy(np.stack(calibrated)).half(),
                 'calibration_accepted':False,'calibration_candidate_passed':accepted,
                 'note':'raw diagnostic targets; cross-camera/visual review required before accepting calibrated variant'}
        target=out/f'{task}_{episode}_depth.pt';torch.save(sidecar,target)
        entry={'task':task,'episode':episode,'phase':'aloha-agilex_clean_50','split':'train' if episode==0 else 'val',
               'path':str(file),'instruction_path':str(instruction),'depth_path':str(target),'anchors':anchors}
        entry.update({key+'_sha256':sha256(entry[key]) for key in ('path','instruction_path','depth_path')});manifest['episodes'].append(entry)
        row={'task':task,'episode':episode,'length':n,'anchors':anchors,'unique_frames':len(frames),'views':len(frames)*3,
             'uncached_window_views':len(anchors)*27,'elapsed_s':time.perf_counter()-start,'calibration':stability,'per_frame':checks,
             'decoder':decode_report,'joint_min':joints.min(0).tolist(),'joint_max':joints.max(0).tolist(),'source_sha256':entry['path_sha256']}
        report['episodes'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k not in ('per_frame','joint_min','joint_max','decoder')}),flush=True)
report['status']='BOUNDED_RAW_CACHE_COMPLETE_CALIBRATION_REVIEW_REQUIRED';save()
