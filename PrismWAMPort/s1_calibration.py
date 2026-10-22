"""Conservative table calibration from official standard-source geometry.

This is an explicit source assumption, not exact episode-generator provenance.
No simulator depth, segmentation, or rendered label is accepted as an input.
"""
import numpy as np

SOURCE = '57b6fe48606be51fe58a8d3be33b040d8d63a78e'


def table_geometry(task):
    return {'height': .64 if task=='place_dual_shoes' else .74,
            'center_xy': [.3,0.] if task in ('dump_bin_bigbin','put_bottles_dustbin') else [0.,0.],
            'size_xy': [1.2,.7], 'source': SOURCE, 'assumption':'official standard clean config'}


def table_projection(k, extrinsic, cam2world_gl, height, width, geometry):
    k, e, gl = map(lambda x:np.asarray(x,dtype=np.float64),(k,extrinsic,cam2world_gl))
    if e.shape==(3,4): e=np.vstack((e,[0,0,0,1]))
    if k.shape!=(3,3) or e.shape!=(4,4) or gl.shape!=(4,4):
        raise ValueError('Camera matrix dimensions differ')
    if not all(np.isfinite(x).all() for x in (k,e,gl)):
        raise ValueError('Nonfinite calibration')
    pose=np.linalg.inv(e)
    conversion=gl@np.diag([1.,-1.,-1.,1.])
    pose_error=float(np.max(np.abs(pose-conversion)))
    if pose_error>2e-4 or np.max(np.abs(e[:3,:3]@e[:3,:3].T-np.eye(3)))>2e-4:
        raise ValueError('CV/GL camera convention or rotation fails consistency')
    yy,xx=np.mgrid[:height,:width]
    rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(k).T
    direction=rays@pose[:3,:3].T; origin=pose[:3,3]
    denom=direction[...,2]
    z=np.divide(geometry['height']-origin[2],denom,out=np.full_like(denom,np.nan),where=np.abs(denom)>.05)
    points=origin+direction*z[...,None]
    center=np.asarray(geometry['center_xy']); half=np.asarray(geometry['size_xy'])/2-.04
    roi=(z>.1)&(z<3.)&(np.abs(points[...,0]-center[0])<half[0])&(np.abs(points[...,1]-center[1])<half[1])
    projected=(points@e[:3,:3].T+e[:3,3])@k.T
    pix=projected[...,:2]/projected[...,2:]
    roundtrip=float(np.max(np.abs(pix[roi]-np.stack((xx,yy),-1)[roi]))) if roi.any() else None
    return z,roi,direction,origin,{'pose_error':pose_error,'pixel_roundtrip_max':roundtrip,'roi_pixels':int(roi.sum())}


def fit_table(depth_m,k,e,gl,task,seed=0):
    d=np.asarray(depth_m,dtype=np.float64)
    expected,roi,directions,origin,report=table_projection(k,e,gl,*d.shape,table_geometry(task))
    report.update({'task':task,'geometry':table_geometry(task),'accepted':False,'scale':1.,'offset_m':0.})
    points=origin+directions*d[...,None]
    # Reject objects/vertical surfaces by local normals, with a loose initial
    # height band. Never infer foreground labels from a teacher for weighting.
    dy,dx=np.gradient(points,axis=(0,1)); normals=np.cross(dx,dy)
    cosine=np.abs(normals[...,2])/np.maximum(np.linalg.norm(normals,axis=-1),1e-12)
    candidates=roi&np.isfinite(d)&(d>.05)&(np.abs(points[...,2]-table_geometry(task)['height'])<.2)&(cosine>np.cos(np.deg2rad(25)))
    ys,xs=np.where(candidates); report['candidate_pixels']=len(ys)
    if len(ys)<400:
        report['reason']='insufficient near-horizontal table candidates';return d,report
    # Spatial checkerboard blocks, not random adjacent pixels, form holdout.
    held=((ys//16+xs//16)%2)==0
    x=d[ys,xs]; y=expected[ys,xs]
    train=~held
    if train.sum()<150 or held.sum()<150 or np.ptp(x[train])<.08:
        report['reason']='insufficient spatial support/depth spread';return d,report
    rng=np.random.default_rng(seed); best=None
    for _ in range(256):
        a,b=rng.choice(np.where(train)[0],2,replace=False)
        if abs(x[b]-x[a])<.05: continue
        scale=(y[b]-y[a])/(x[b]-x[a]);offset=y[a]-scale*x[a]
        if not .5<=scale<=2 or abs(offset)>.25: continue
        inlier=(np.abs(scale*x+offset-y)<.02)&train
        if best is None or inlier.sum()>best.sum(): best=inlier
    if best is None or best.sum()<150:
        report['reason']='no conservative RANSAC consensus';return d,report
    scale,offset=np.linalg.lstsq(np.stack((x[best],np.ones(best.sum())),-1),y[best],rcond=None)[0]
    # Evaluate world-height residual on withheld blocks using camera rays.
    residual=np.abs((scale*x[held]+offset-y[held])*directions[ys[held],xs[held],2])
    corrected=scale*d+offset
    inlier_fraction=float((residual<.02).mean());p90=float(np.quantile(residual,.9))
    report.update(scale=float(scale),offset_m=float(offset),heldout_inlier_fraction=inlier_fraction,
                  heldout_world_height_p90_m=p90,train_inliers=int(best.sum()),heldout_pixels=int(held.sum()),
                  fitted_candidate_fraction=float(best.sum()/train.sum()))
    accepted=.5<=scale<=2 and abs(offset)<=.25 and p90<.025 and inlier_fraction>=.8 and (corrected>0).all()
    report['accepted']=bool(accepted);report['reason']='passed per-frame held-out test' if accepted else 'held-out/bounds/positive-depth rejection'
    # Per-frame success still needs temporal/cross-camera acceptance externally.
    return (corrected if accepted else d),report
