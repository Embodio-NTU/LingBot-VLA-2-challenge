"""Build an episode-held-out S1 manifest from accepted calibrated or explicit raw-recipe sidecars,
optionally bound to per-view metric scale sidecars."""
import argparse,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from s1_logic import sha256,S1Config
from s1_data import split_episodes,RELEASE


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--depth-root',required=True)
    p.add_argument('--release-manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--approved-raw-recipe');p.add_argument('--holdout-per-task',type=int,default=5)
    p.add_argument('--depth-scale-root',help='per-view scale sidecars from calibrate_depth_sidecars.py; required for every episode when given')
    p.add_argument('--processed-instructions',action='store_true',
                   help="accept the historical processed instruction files (seen-only) by the release manifest's "
                        "instructions_sha256 when the original release files are unavailable; recorded in the manifest")
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args();root=Path(a.corpus);depth_root=Path(a.depth_root);scale_root=Path(a.depth_scale_root) if a.depth_scale_root else None
    release=json.loads(Path(a.release_manifest).read_text())
    if release['revision']!=RELEASE or len(release['episodes'])!=2500:raise ValueError('Expected prescribed2500 release manifest')
    train,val=split_episodes(release['episodes'],a.holdout_per_task,S1Config().seed)
    approved_raw=sha256(a.approved_raw_recipe) if a.approved_raw_recipe else None
    instruction_key='instructions_sha256' if a.processed_instructions else 'release_instructions_sha256'

    def record(split,episode):
            task,num=episode['task'],episode['episode'];base=root/'extracted'/task/'aloha-agilex_clean_50'
            file=base/'data'/f'episode{num}.hdf5';instruction=base/'instructions'/f'episode{num}.json'
            depth=depth_root/task/f'episode{num}.pt'
            if sha256(file)!=episode['sha256']:raise ValueError('Episode hash differs')
            if sha256(instruction)!=episode.get(instruction_key,episode['instructions_sha256']):raise ValueError('Released instruction differs')
            cached=torch.load(depth,weights_only=True,map_location='cpu',mmap=True)
            raw_ok=(approved_raw is not None and cached.get('recipe_sha256')==approved_raw and cached.get('target_kind')=='raw_rgb_teacher_metric_depth')
            if (not cached['calibration_accepted'] and not raw_ok) or cached['source_sha256']!=episode['sha256']:
                raise ValueError('Unaccepted depth sidecar: '+str(depth))
            if not raw_ok and cached.get('target_kind')!='calibrated_metric_depth':raise ValueError('Explicit calibrated target provenance required')
            r={'task':task,'episode':num,'phase':'aloha-agilex_clean_50','split':split,'path':str(file.resolve()),
               'instruction_path':str(instruction.resolve()),'depth_path':str(depth.resolve())}
            r.update({k+'_sha256':sha256(r[k]) for k in ('path','instruction_path','depth_path')})
            if scale_root is not None:
                scale_file=scale_root/task/f'episode{num}.scale.pt'
                scale=torch.load(scale_file,weights_only=True,map_location='cpu')
                if scale['source_sha256']!=episode['sha256'] or scale['depth_sha256']!=r['depth_path_sha256']:raise ValueError('Depth scale provenance mismatch: '+str(scale_file))
                r['depth_scale_path']=str(scale_file.resolve());r['depth_scale_path_sha256']=sha256(scale_file);r['depth_scale_method']=scale['method']
            return r
    jobs=[(split,episode) for split,episodes in [('train',train),('val',val)] for episode in episodes]
    # hashlib releases the GIL; hashing ~250 GB of sidecars is I/O bound.
    with ThreadPoolExecutor(a.workers) as pool:records=list(pool.map(lambda job:record(*job),jobs))
    with open(a.out,'x') as f:json.dump({'revision':RELEASE,'approved_raw_recipe_sha256':approved_raw,'development_split':f'{50-a.holdout_per_task}/{a.holdout_per_task} per task',
                                      'instruction_source':'historical_processed_seen_only' if a.processed_instructions else 'original_release',
                                      'episodes':records},f,indent=2)

if __name__=='__main__':main()
