"""Read-only episode/camera calibration diagnosis; never accepts target caches.

A constant axial-depth scale/offset per episode/camera is a hypothesis. Fit
only geometrically observable table candidates, test held-out original frames,
and leave unobservable views uncalibrated rather than forcing a per-frame fit.
"""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
from s1_calibration import table_geometry,table_projection


def candidates(depth,k,e,gl,task):
    expected,roi,directions,origin,checks=table_projection(k,e,gl,*depth.shape,table_geometry(task))
    world=origin+directions*depth[...,None]
    dy,dx=np.gradient(world,axis=(0,1));normals=np.cross(dx,dy)
    cosine=np.abs(normals[...,2])/np.maximum(np.linalg.norm(normals,axis=-1),1e-12)
    valid=roi&np.isfinite(depth)&(depth>.05)&(np.abs(world[...,2]-table_geometry(task)['height'])<.2)&(cosine>np.cos(np.deg2rad(25)))
    y,x=np.where(valid)
    # Broad image support avoids small object tops masquerading as the table.
    tiles=len(set(zip((y//16).tolist(),(x//16).tolist())))
    observable=len(y)>=400 and tiles>=8
    checks.update(candidates=len(y),image_tiles=tiles,observable=observable,
                  raw_world_height_p90_m=float(np.quantile(np.abs(world[...,2][valid]-table_geometry(task)['height']),.9)) if len(y) else None)
    return (depth[valid],expected[valid],directions[...,2][valid]),checks


def fit_group(frames):
    train=[x for i,x in enumerate(frames) if i%3!=0 and x['checks']['observable']]
    held=[x for i,x in enumerate(frames) if i%3==0 and x['checks']['observable']]
    report={'train_observable_frames':len(train),'heldout_observable_frames':len(held),'accepted_hypothesis':False}
    if len(train)<3 or len(held)<2:
        report['reason']='not enough independently observable train/heldout frames';return report
    # Equal bounded samples per frame, so one large visible table cannot hide
    # a systematically inconsistent wrist view at another time.
    packed=[]
    for frame in train:
        x,y,z=frame['xyz'];indices=np.linspace(0,len(x)-1,min(2000,len(x)),dtype=int)
        packed.append(np.stack((x[indices],y[indices],z[indices])))
    x,y,z=np.concatenate(packed,axis=1)
    if np.ptp(x)<.08:
        report['reason']='scale+offset unidentifiable';return report
    rng=np.random.default_rng(42);best=None
    for _ in range(512):
        a,b=rng.choice(len(x),2,replace=False)
        if abs(x[b]-x[a])<.05:continue
        scale=(y[b]-y[a])/(x[b]-x[a]);offset=y[a]-scale*x[a]
        if not .5<=scale<=2 or abs(offset)>.25:continue
        inlier=np.abs((scale*x+offset-y)*z)<.02
        if best is None or inlier.sum()>best.sum():best=inlier
    if best is None or best.mean()<.5:
        report['reason']='no shared conservative consensus';return report
    # Weight least-squares by axial-to-world-Z geometry.
    design=np.stack((x[best],np.ones(best.sum())),-1)*z[best,None]
    scale,offset=np.linalg.lstsq(design,y[best]*z[best],rcond=None)[0]
    validations=[]
    for frame in held:
        hx,hy,hz=frame['xyz'];residual=np.abs((scale*hx+offset-hy)*hz)
        validations.append({'frame':frame['frame'],'p90_m':float(np.quantile(residual,.9)),
                            'inlier_fraction_2cm':float((residual<.02).mean()),'positive_corrected':bool((scale*hx+offset>0).all())})
    report.update(scale=float(scale),offset_m=float(offset),train_inlier_fraction=float(best.mean()),heldout=validations,
                  hypothesis='one affine axial-depth correction per episode/camera; unobservable views are NOT validated by this test')
    report['accepted_hypothesis']=bool(.5<=scale<=2 and abs(offset)<=.25 and all(v['p90_m']<.025 and v['inlier_fraction_2cm']>=.8 and v['positive_corrected'] for v in validations))
    report['reason']='held-out observable frames pass; extrapolation still unvalidated' if report['accepted_hypothesis'] else 'held-out frame consistency rejection'
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    records=json.loads(Path(a.manifest).read_text())['episodes'];results=[]
    for r in records:
        cache=torch.load(r['depth_path'],weights_only=True,map_location='cpu')
        with h5py.File(r['path'],'r') as h:
            for ci,cam in enumerate(('head_camera','left_camera','right_camera')):
                frames=[];g=h['observation/'+cam]
                for i,f in enumerate(cache['frames']):
                    xyz,check=candidates(cache['depth_m'][ci,i].float().numpy(),g['intrinsic_cv'][f],g['extrinsic_cv'][f],g['cam2world_gl'][f],r['task'])
                    frames.append({'frame':f,'xyz':xyz,'checks':check})
                fit=fit_group(frames)
                row={'task':r['task'],'episode':r['episode'],'camera':cam,'frames':len(frames),
                     'observable':sum(x['checks']['observable'] for x in frames),'frame_checks':[{'frame':x['frame'],**x['checks']} for x in frames],'group_fit':fit}
                results.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='frame_checks'}),flush=True)
    Path(a.out).write_text(json.dumps({'status':'DIAGNOSIS_ONLY_NO_TARGET_ACCEPTANCE','groups':results},indent=2))

if __name__=='__main__':main()
