"""Write per-view metric scale sidecars for existing raw teacher depth sidecars.

Inputs are only the clean-release HDF5 camera matrices and the RGB-derived raw
teacher depth; no simulator depth is read. Raw sidecars are never modified: each
episode gets `<out>/<task>/episode<N>.scale.pt` holding `scale[3,F]` for the
sidecar's cameras and frames, published atomically and never overwritten. A view
without a plane fit takes the nearest fitted frame of the same camera (flagged).
The summary reports the zero-GT acceptance quantity: the fraction of depth
pixels beyond the 1.5 m VAE range before and after scaling.
"""
import argparse,json,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import torch
from s1_logic import sha256
from s1_data import CAMERAS
from s1_calibration import fit_view_scale,VIEW_SCALE_METHOD,VIEW_SCALE_SETTINGS

DEPTH_MAX=1.5


def calibrate_episode(task,hdf5,sidecar_path,out_path):
    sidecar=torch.load(sidecar_path,weights_only=True,map_location='cpu',mmap=True)
    source=sha256(hdf5)
    if sidecar['source_sha256']!=source or sidecar['units']!='meters':raise ValueError('Depth provenance mismatch: '+str(sidecar_path))
    frames=[int(f) for f in sidecar['frames']];depth=sidecar['depth_m']
    if depth.shape[:2]!=(len(CAMERAS),len(frames)):raise ValueError('Depth sidecar shape mismatch')
    scale=np.full((len(CAMERAS),len(frames)),np.nan);plane=np.zeros(scale.shape,np.int8)
    support=np.zeros(scale.shape,np.float32);over=np.zeros((2,len(CAMERAS)))
    with h5py.File(hdf5,'r') as h:
        for c,cam in enumerate(CAMERAS):
            g=h['observation/'+cam]
            for i,f in enumerate(frames):
                d=depth[c,i].float().numpy()
                value,report=fit_view_scale(d,g['intrinsic_cv'][f],g['extrinsic_cv'][f],g['cam2world_gl'][f],task)
                if value is not None:
                    scale[c,i]=value;plane[c,i]=1+('table','wall').index(report['plane'])
                    support[c,i]=report['fits'][report['plane']]['support']
    for c in range(len(CAMERAS)):
        fitted=np.flatnonzero(np.isfinite(scale[c]))
        if not len(fitted):raise ValueError(f'No plane fit for {CAMERAS[c]} in {sidecar_path}')
        for i in np.flatnonzero(~np.isfinite(scale[c])):
            scale[c,i]=scale[c,fitted[np.argmin(np.abs(fitted-i))]];plane[c,i]=-1
        d=depth[c].float()
        over[:,c]=[float((d>DEPTH_MAX).float().mean()),
                   float((d*torch.from_numpy(scale[c]).float()[:,None,None]>DEPTH_MAX).float().mean())]
    payload={'kind':'per_view_metric_scale','method':VIEW_SCALE_METHOD,'settings':VIEW_SCALE_SETTINGS,
             'ground_truth_used':False,'source_sha256':source,'depth_sha256':sha256(sidecar_path),
             'cameras':list(CAMERAS),'frames':frames,'scale':torch.from_numpy(scale).float(),
             'plane':torch.from_numpy(plane),'plane_codes':{'-1':'nearest_fitted_frame','1':'table','2':'wall'},
             'support':torch.from_numpy(support)}
    out_path.parent.mkdir(parents=True,exist_ok=True)
    temporary=out_path.with_name(out_path.name+'.tmp')
    with open(temporary,'xb') as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    if out_path.exists():
        temporary.unlink();raise FileExistsError(out_path)
    os.replace(temporary,out_path)
    return {'task':task,'episode':out_path.name,'views':int(scale.size),'fallback':int((plane==-1).sum()),
            'over_1p5m_raw':over[0].tolist(),'over_1p5m_scaled':over[1].tolist(),
            'scale_median':np.median(scale,axis=1).tolist(),'output_sha256':sha256(out_path)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',required=True,help='clean release root containing extracted/<task>/aloha-agilex_clean_50')
    p.add_argument('--depth-root',required=True);p.add_argument('--out-root',required=True)
    p.add_argument('--tasks',nargs='*');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--summary',required=True)
    a=p.parse_args();corpus=Path(a.corpus);depth_root=Path(a.depth_root);out_root=Path(a.out_root)
    jobs=[]
    for sidecar in sorted(depth_root.glob('*/episode*.pt')):
        task=sidecar.parent.name
        if a.tasks and task not in a.tasks:continue
        out=out_root/task/(sidecar.stem+'.scale.pt')
        if out.exists():continue
        jobs.append((task,corpus/'extracted'/task/'aloha-agilex_clean_50/data'/(sidecar.stem+'.hdf5'),sidecar,out))
    results,errors=[],[]
    with ProcessPoolExecutor(a.workers) as pool:
        futures=[(job,pool.submit(calibrate_episode,*job)) for job in jobs]
        for job,future in futures:
            try:results.append(future.result())
            except Exception as error:errors.append({'sidecar':str(job[2]),'error':repr(error)})
    raw=np.array([r['over_1p5m_raw'] for r in results]) if results else np.zeros((0,3))
    scaled=np.array([r['over_1p5m_scaled'] for r in results]) if results else np.zeros((0,3))
    summary={'method':VIEW_SCALE_METHOD,'settings':VIEW_SCALE_SETTINGS,'ground_truth_used':False,
             'episodes':len(results),'errors':errors,
             'fallback_views':int(sum(r['fallback'] for r in results)),'views':int(sum(r['views'] for r in results)),
             'over_1p5m_raw_mean':dict(zip(CAMERAS,raw.mean(0).tolist())) if len(raw) else None,
             'over_1p5m_scaled_mean':dict(zip(CAMERAS,scaled.mean(0).tolist())) if len(scaled) else None,
             'per_episode':results}
    with open(a.summary,'x') as f:json.dump(summary,f,indent=1)
    print(json.dumps({k:v for k,v in summary.items() if k!='per_episode'},indent=1))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
