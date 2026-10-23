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


# Per-view metric scale (scale only, no offset). The teacher's scale drifts from
# frame to frame, so every view is fitted on its own against planes fixed by the
# official source: the table top and the wall front face (box centre y=1, half
# depth .6 in _base_task.create_table_and_wall). Validation against simulator GT
# on separate renders: docs/prismwam_depth_scale_calibration.md.
VIEW_SCALE_METHOD = 'plane_mode_smallest_v1'
VIEW_SCALE_SETTINGS = {'stride':2,'bandwidth':.03,'inlier_log':.06,'peak_tau':.5,'margin_m':.03,
                       'min_support':.04,'scale_bounds':(.05,5.)}


def wall_geometry():
    return {'y':.4,'half_x':3.,'z':(0.,3.),'source':SOURCE,'assumption':'official standard clean config'}


def plane_mode(direction, origin, axis, value, box, s=VIEW_SCALE_SETTINGS):
    """Scale putting the most unscaled teacher points on one plane, or None.

    For world offset D (unscaled), s=(value-origin[axis])/D[axis] puts a point on
    the plane; keep only points that then land inside the plane's footprint.
    Plane pixels agree, everything else scatters. Every other horizontal surface
    inside the table footprint lies above the table (and everything visible
    through the wall footprint lies in front of the wall), so spurious modes
    always sit at LARGER scales: take the smallest substantial mode.
    """
    lo,hi=s['scale_bounds']
    with np.errstate(divide='ignore',invalid='ignore'):scale=(value-origin[axis])/direction[:,axis]
    ok=np.isfinite(scale)&(scale>lo)&(scale<hi)
    points=origin+scale[:,None]*direction
    for i,rng in enumerate(box):
        if rng is not None:ok&=(points[:,i]>rng[0])&(points[:,i]<rng[1])
    if ok.sum()<20:return None
    ls=np.log(scale[ok]);step=s['bandwidth']/4
    grid=np.arange(np.log(lo),np.log(hi),step)
    hist,_=np.histogram(ls,bins=np.append(grid,grid[-1]+step))
    density=np.convolve(hist,np.exp(-.5*(np.arange(-12,13)*step/s['bandwidth'])**2),mode='same')
    top=int(np.argmax(density))
    peaks=[i for i in range(1,len(density)-1) if density[i]>=density[i-1] and density[i]>density[i+1]
           and density[i]>=s['peak_tau']*density[top]]
    pick=min(peaks) if peaks else top
    mode=grid[pick]+step/2;inliers=np.abs(ls-mode)<s['inlier_log']
    far=np.abs(grid-mode)>3*s['inlier_log']
    second=float(density[far].max()) if far.any() else 0.
    return {'scale':float(np.exp(np.median(ls[inliers]))),'support':float(inliers.sum()/len(direction)),
            'peak_ratio':second/max(float(density[pick]),1e-9),'candidates':int(ok.sum())}


def fit_view_scale(depth_m,k,extrinsic,cam2world_gl,task,s=VIEW_SCALE_SETTINGS):
    """Metric scale for one teacher view from release camera matrices only, else None."""
    d=np.asarray(depth_m,dtype=np.float64)
    table=table_geometry(task);wall=wall_geometry()
    # table_projection also enforces the CV/GL convention and orthonormal rotation.
    _,_,direction,origin,report=table_projection(k,extrinsic,cam2world_gl,*d.shape,table)
    sub=d[::s['stride'],::s['stride']];rays=direction[::s['stride'],::s['stride']]
    good=np.isfinite(sub)&(sub>1e-3)
    offsets=rays[good]*sub[good][:,None]
    m=s['margin_m'];(cx,cy),(sx,sy)=table['center_xy'],table['size_xy']
    fits={'table':plane_mode(offsets,origin,2,table['height'],
                             ((cx-sx/2+m,cx+sx/2-m),(cy-sy/2+m,cy+sy/2-m),None),s),
          'wall':plane_mode(offsets,origin,1,wall['y'],
                            ((-wall['half_x']+m,wall['half_x']-m),None,(wall['z'][0]+m,wall['z'][1]-m)),s)}
    usable={n:f for n,f in fits.items() if f and f['support']>=s['min_support']}
    best=max(usable,key=lambda n:usable[n]['support']) if usable else None
    report.update(task=task,method=VIEW_SCALE_METHOD,fits=fits,plane=best)
    return (usable[best]['scale'] if best else None),report
