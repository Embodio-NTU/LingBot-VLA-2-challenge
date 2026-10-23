"""Pinned clean episode windows. Original RGB/action files are read-only.

Depth sidecars store unique original frames in meters, with source hashes and
an explicit calibration acceptance flag. An optional per-view scale sidecar,
hash-bound to both the episode and the depth sidecar, rescales raw teacher depth
to metres. No rendered depth is ever read.
"""
import io
import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from s1_logic import sha256, seed_for, window_indices

CAMERAS = ('head_camera', 'left_camera', 'right_camera')
RELEASE = '3dc3b798668feb99ac61cc9086d84cbcc3d79186'


def split_episodes(records, holdout_per_task=5, seed=20261022):
    groups = {}
    for record in records:
        identity = (record['task'], record['episode'])
        if identity in groups.setdefault(record['task'], {}):
            raise ValueError('Duplicate episode')
        groups[record['task']][identity] = record
    train, val = [], []
    for task, episodes in sorted(groups.items()):
        ordered = sorted(episodes, key=lambda key: seed_for(seed, 'holdout', *key))
        if len(ordered) <= holdout_per_task:
            raise ValueError('Each task needs training and held-out episodes')
        val.extend(episodes[k] for k in ordered[:holdout_per_task])
        train.extend(episodes[k] for k in ordered[holdout_per_task:])
    return train, val


def mosaic(videos):
    head = F.interpolate(videos[0], (256, 320), mode='bilinear', align_corners=False)
    wrists = [F.interpolate(x, (128, 160), mode='bilinear', align_corners=False) for x in videos[1:]]
    return torch.cat((head, torch.cat(wrists, -1)), -2).permute(1, 0, 2, 3).contiguous()


def photometric(rgb, gen):
    """Reuse coauthor V6 pixels/settings, with explicit geometry-off overrides.

Same augmentation object/camera names across all five history frames. VLM and
CLIP see the exact augmented final history frame. No target depth is touched.
"""
    import importlib.util
    module_path = Path(__file__).resolve().parent.parent/'Augmentation/V6/augment.py'
    spec = importlib.util.spec_from_file_location('star_s1_coauthor_v6', module_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config = json.loads(Path(__file__).with_name('s1_photometric.json').read_text())
    seed = int(torch.randint(0,2**62,(),generator=gen))
    aug = module.V6Augment(config, seed, 0, 0)
    names = ('camera_top','camera_wrist_left','camera_wrist_right')
    frames = []
    for t in range(rgb.shape[1]):
        student,_,_,_ = aug.apply_pair({name:rgb[i,t] for i,name in enumerate(names)})
        frames.append(torch.stack([student[name] for name in names]))
    return torch.stack(frames,1)


def style_condition(depth, gen):
    """Augment only current metric-depth condition, never target geometry."""
    x = depth.clone()
    x *= .97+.06*float(torch.rand((), generator=gen))
    smooth = F.avg_pool2d(F.pad(x, (1,1,1,1), mode='replicate'),3,stride=1)
    x = smooth if torch.rand((), generator=gen)<.5 else x+.15*(x-smooth)
    x += torch.randn(x.shape,generator=gen)*.002
    holes = torch.rand(x.shape, generator=gen)<.01
    x = torch.where(holes,smooth,x)
    return x.clamp(.001,1.5)


class CleanWindows:
    def __init__(self, manifest, split, decoder_root, *, allow_uncalibrated=False, decode=None, verify_hashes=True):
        # verify_hashes=False skips only the full-file SHA256 pass (hundreds of GB
        # on shared storage); one designated rank must keep it on. The embedded
        # provenance checks below still run everywhere.
        manifest = Path(manifest)
        self.manifest_hash = sha256(manifest)
        metadata = json.loads(manifest.read_text())
        if metadata['revision'] != RELEASE:
            raise ValueError('Wrong clean release')
        self.approved_raw_recipe = metadata.get('approved_raw_recipe_sha256')
        self.records = [r for r in metadata['episodes'] if r['split'] == split]
        identities = {}
        for r in metadata['episodes']:
            key = (r['task'],r['episode'])
            if key in identities:
                raise ValueError('Episode appears more than once/across splits')
            identities[key] = r['split']
        self.index = []
        self.depth = {}
        self.scale = {}
        self.decoder_root = decoder_root
        if decode is None:
            from prismwam.datasets.xpolicylab_images import decode_rgb_frame
            decode = decode_rgb_frame
        self.decode = decode
        keys = ('path','instruction_path','depth_path','depth_scale_path')
        for r in self.records:
            for key in keys:
                if key in r: r[key] = str((manifest.parent/r[key]).resolve())
        if verify_hashes:
            # Concurrent full-file hashing (hashlib releases the GIL); I/O bound on shared storage.
            from concurrent.futures import ThreadPoolExecutor
            files = [(r[key], r[key+'_sha256']) for r in self.records for key in keys if key in r]
            with ThreadPoolExecutor(16) as pool:
                for (path, expected), actual in zip(files, pool.map(lambda f: sha256(f[0]), files)):
                    if actual != expected:
                        raise ValueError('Input hash mismatch: '+path)
        for i,r in enumerate(self.records):
            if r['phase'] != 'aloha-agilex_clean_50':
                raise ValueError('Only prescribed clean episodes allowed')
            sidecar = torch.load(r['depth_path'],weights_only=True,map_location='cpu',mmap=True)
            if sidecar['source_sha256'] != r['path_sha256'] or sidecar['units'] != 'meters':
                raise ValueError('Depth provenance mismatch')
            approved_raw = (self.approved_raw_recipe is not None and
                sidecar.get('recipe_sha256') == self.approved_raw_recipe and
                sidecar.get('target_kind') == 'raw_rgb_teacher_metric_depth')
            if not sidecar['calibration_accepted'] and not allow_uncalibrated and not approved_raw:
                raise ValueError('Require accepted calibration or explicitly approved versioned raw recipe')
            frames = sidecar['frames']
            if frames != sorted(set(frames)) or sidecar['depth_m'].ndim != 4 or sidecar['depth_m'].shape[:2] != (3,len(frames)):
                raise ValueError('Depth frame index/shape mismatch')
            if 'depth_scale_path' in r:
                # Per-view metric scale for raw teacher depth (calibrate_depth_sidecars.py).
                scale = torch.load(r['depth_scale_path'],weights_only=True,map_location='cpu')
                if (scale.get('kind') != 'per_view_metric_scale' or scale.get('ground_truth_used') is not False or
                        scale['source_sha256'] != r['path_sha256'] or scale['depth_sha256'] != r['depth_path_sha256'] or
                        list(scale['frames']) != list(frames) or tuple(scale['cameras']) != CAMERAS):
                    raise ValueError('Depth scale provenance mismatch')
                if scale['scale'].shape != (3,len(frames)) or not torch.isfinite(scale['scale']).all() or (scale['scale']<=0).any():
                    raise ValueError('Invalid depth scale')
                self.scale[i] = scale['scale'].float()
            self.depth[i] = sidecar
            with h5py.File(r['path'],'r') as h:
                length = len(h['joint_action/vector'])
                if h['joint_action/vector'].shape != (length,14):
                    raise ValueError('Wrong action shape')
            if not frames or frames[0]<0 or frames[-1]>=length:
                raise ValueError('Depth frame outside source episode')
            r['length'] = length
            instruction = json.loads(Path(r['instruction_path']).read_text())['seen'][0]
            r['instruction'] = instruction
            self.index.extend((i,int(t)) for t in r.get('anchors',range(length)))
        if not self.index:
            raise ValueError('Empty split')

    def __len__(self): return len(self.index)

    def get(self, index, gen, photo=False, style=False):
        ri,anchor = self.index[index]; r=self.records[ri]
        indices = window_indices(r['length'],anchor)
        with h5py.File(r['path'],'r') as h:
            history = torch.stack([torch.stack([torch.from_numpy(self.decode(
                h[f'observation/{cam}/rgb'][int(frame)],self.decoder_root)).permute(2,0,1)
                for frame in indices['history']]) for cam in CAMERAS])
            state = torch.from_numpy(np.asarray(h['joint_action/vector'][anchor],dtype=np.float32))
            actions = torch.stack([torch.from_numpy(np.asarray(h['joint_action/vector'][int(frame)],dtype=np.float32))
                                   for frame in indices['action']])
        if not torch.isfinite(actions).all() or not torch.isfinite(state).all():
            raise ValueError('Invalid joints')
        if photo: history = photometric(history, gen)
        sidecar = self.depth[ri]
        lookup = {int(frame):i for i,frame in enumerate(sidecar['frames'])}
        positions = [lookup[int(f)] for f in indices['depth']]
        depth = sidecar['depth_m'][:,positions].float()
        if ri in self.scale: depth = depth*self.scale[ri][:,positions,None,None]
        if not torch.isfinite(depth).all() or (depth<=0).any():
            raise ValueError('Invalid estimated depth')
        condition = depth[:,0,None]
        if style: condition=style_condition(condition,gen)
        return {'history':mosaic([x.float()/127.5-1 for x in history]),
                'current_rgb':history[:,-1], 'depth':mosaic([x[:,None].clamp(0,1.5)/1.5*2-1 for x in depth]),
                'condition':mosaic([x[None].clamp(0,1.5)/1.5*2-1 for x in condition])[:,0],
                'actions':actions,'state':state,'instruction':r['instruction'],
                'depth_valid':torch.from_numpy(indices['depth_valid']),
                'action_valid':torch.from_numpy(indices['action_valid']),
                'identity':[r['task'],r['episode'],anchor]}
