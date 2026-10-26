"""Audit all pinned clean episodes without reading any simulator depth."""
import argparse,json,time
from pathlib import Path
import h5py,numpy as np
from s1_logic import sha256,window_indices,latent_valid
import torch
from s1_data import CAMERAS

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(a.root);manifest=json.loads(Path(a.manifest).read_text());rows=[];start=time.monotonic()
    for record in manifest['episodes']:
        base=root/'extracted'/record['task']/'aloha-agilex_clean_50'
        file=base/'data'/f"episode{record['episode']}.hdf5";instruction=base/'instructions'/f"episode{record['episode']}.json"
        if sha256(file)!=record['sha256']:raise ValueError('Episode hash mismatch: '+str(file))
        instruction_hash=sha256(instruction)
        if instruction_hash!=record.get('release_instructions_sha256',record['instructions_sha256']):
            raise ValueError('Release instruction hash mismatch: '+str(instruction))
        text=json.loads(instruction.read_text());assert text['seen'] and all(isinstance(x,str) and x for x in text['seen'])
        with h5py.File(file,'r') as h:
            joints=h['joint_action/vector'][:];n=len(joints)
            assert n>0 and joints.shape==(n,14) and np.isfinite(joints).all()
            cameras={}
            for cam in CAMERAS:
                g=h['observation/'+cam];assert len(g['rgb'])==n
                assert g['intrinsic_cv'].shape==(n,3,3) and g['extrinsic_cv'].shape in ((n,3,4),(n,4,4))
                k=g['intrinsic_cv'][:];e=g['extrinsic_cv'][:]
                assert np.isfinite(k).all() and np.isfinite(e).all() and (k[:,0,0]>0).all() and (k[:,1,1]>0).all()
                cameras[cam]={'rgb_shape':list(g['rgb'].shape),'K_shape':list(k.shape),'extrinsic_shape':list(e.shape),'has_depth': 'depth' in g}
            masks=torch.tensor(np.stack([window_indices(n,t)['depth_valid'] for t in range(n)]))
            conservative=int(latent_valid(masks).sum());upstream=int(masks[:,0].sum()+masks[:,1:].reshape(n,2,4).any(-1).sum())
            rows.append({'task':record['task'],'episode':record['episode'],'frames':n,'joint_min':joints.min(0).tolist(),
                         'joint_max':joints.max(0).tolist(),'cameras':cameras,'valid_depth_latents_strict':conservative,
                         'additional_excluded_vs_any_valid':upstream-conservative,'release_instruction_sha256':instruction_hash})
        if len(rows)%250==0:print(json.dumps({'audited_episodes':len(rows),'elapsed_s':time.monotonic()-start}),flush=True)
    summary={'status':'PASS','revision':manifest['revision'],'episodes':len(rows),'tasks':len({x['task'] for x in rows}),
             'frames':sum(x['frames'] for x in rows),'all_episode_and_release_instruction_hashes_match':True,
             'valid_depth_latents_strict':sum(x['valid_depth_latents_strict'] for x in rows),
             'additional_excluded_vs_any_valid':sum(x['additional_excluded_vs_any_valid'] for x in rows),
             'joint_min':np.min([x['joint_min'] for x in rows],0).tolist(),'joint_max':np.max([x['joint_max'] for x in rows],0).tolist(),
             'elapsed_s':time.monotonic()-start,'scope':'schema/joints/camera matrices/hashes; pixel decoder audit is separate'}
    Path(a.out).write_text(json.dumps({'summary':summary,'episodes':rows},indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
