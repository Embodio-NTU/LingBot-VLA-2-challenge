"""Deterministic CPU-only augmentation; no simulator or evaluation data access."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter


BRIGHTNESS = (0.75, 1.1)
CONTRAST = (0.6, 1.4)
SATURATION = (0.5, 1.5)
SHADOW_AWARE_CAMERAS = ('camera_top',)


def safe_path(path):
    p = Path(path).expanduser().resolve()
    if 'unseen' in p.parts:
        raise ValueError('unseen assets are forbidden')
    return p


def sample_rng(seed, epoch, index, stream='sample'):
    digest = hashlib.sha256(f'{int(seed)}:{int(epoch)}:{int(index)}:{stream}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def enabled(config, policy_eval=False):
    profile = config.get('profile', 'none')
    if profile not in ('none', 'v1', 'v2'):
        raise ValueError(f'Unknown aug.profile: {profile}')
    return not policy_eval and profile != 'none'


def uint8_hwc(tensor):
    return tensor.detach().cpu().numpy().transpose(1, 2, 0).astype(np.uint8)


def tensor_image(array, reference):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).to(reference)


@lru_cache(maxsize=4)
def seen_index(root):
    """Validate ALL clean episodes before any instruction replacement."""
    import pandas as pd
    root = safe_path(root)
    result = {}
    manifests = sorted((root / 'configs').glob('clean_episodes_*.manifest.json'))
    for manifest in manifests:
        data = json.loads(manifest.read_text())
        task = data['tasks'][0]
        episodes = data['episodes']
        if len(episodes) != 50 or {e['episode'] for e in episodes} != set(range(50)):
            raise ValueError(f'Incomplete manifest: {task}')
        repo = root / 'data/clean_processed/lerobot' / task
        prov = json.loads((repo / 'conversion_provenance.json').read_text())
        candidates = [manifest, root / 'configs/clean_episodes.manifest.json']
        matched = [p for p in candidates if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == prov['input_manifest_sha256']]
        if not matched or prov.get('instruction_field') != 'seen' or prov.get('sample_only'):
            raise ValueError(f'Unverified conversion: {task}')
        source = [e for e in json.loads(matched[0].read_text())['episodes'] if e['task'] == task]
        if source != episodes:
            raise ValueError(f'Manifest disagreement: {task}')
        files = sorted((repo / 'meta/episodes').rglob('*.parquet'))
        metadata = pd.concat([pd.read_parquet(p, columns=['episode_index', 'tasks']) for p in files])
        if len(metadata) != 50 or set(metadata.episode_index) != set(range(50)):
            raise ValueError(f'Incomplete LeRobot episodes: {task}')
        metadata = metadata.set_index('episode_index')
        for e in episodes:
            raw = safe_path(root / e['instructions_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != e['instructions_sha256']:
                raise ValueError(f'Seen SHA mismatch: {task}/{e["episode"]}')
            obj = json.loads(raw)
            if set(obj) != {'seen'} or not obj['seen'] or not all(isinstance(x, str) for x in obj['seen']):
                raise ValueError('Instruction JSON must contain only a nonempty seen list')
            prompts = list(metadata.loc[e['episode'], 'tasks'])
            if len(prompts) != 1 or prompts[0] not in obj['seen']:
                raise ValueError(f'Episode mapping mismatch: {task}/{e["episode"]}')
            result[(str(repo.resolve()), e['episode'])] = (obj['seen'], str(safe_path(root / e['path'])), task)
    if len(manifests) != 50 or len(result) != 2500:
        raise ValueError('All 50 tasks / 2500 trajectories must be validated')
    return result


def estimate_colors(image):
    """Spatially seeded robust modes; conservative masks are reviewed offline."""
    h, w = image.shape[:2]
    colors = {}
    for name, region in [('table', image[h//2:]), ('wall', image[:max(1,h//12)])]:
        bins = (region.reshape(-1, 3).astype(np.int32) // 12)
        keys, counts = np.unique(bins, axis=0, return_counts=True)
        mode = keys[counts.argmax()]
        pixels = region.reshape(-1, 3)[np.all(bins == mode, axis=1)]
        colors[name] = np.median(pixels, axis=0)
    return colors


def region_mask(image, color, tolerance=18, background_only=True):
    return _region_mask(image.shape, image.tobytes(), tuple(float(x) for x in color), tolerance, background_only).copy()


@lru_cache(maxsize=128)
def _region_mask(shape, pixels, color, tolerance, background_only):
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    color = np.asarray(color)
    distance = np.linalg.norm(image.astype(np.float32) - color, axis=-1)
    raw = (distance < tolerance).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Closed object reflections must not become background. Separate boundaries
    # before connected-component filtering, then demand broad frame contact.
    if background_only:
        mask *= raw
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 30, 80)
        mask[cv2.dilate(edges, kernel) > 0] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        component = labels == i
        contacts = [int(component[0].sum()), int(component[-1].sum()), int(component[:,0].sum()), int(component[:,-1].sum())]
        if (stats[i, cv2.CC_STAT_AREA] >= image.shape[0]*image.shape[1]*0.04
                and (not background_only or (sum(c > 0 for c in contacts) >= 2
                and sum(contacts) >= .05 * (2*image.shape[0]+2*image.shape[1])))):
            out[component] = 1
    # Closing must never add protected object pixels; erode for a safety margin.
    return cv2.erode(out * raw, kernel).astype(bool)


def shadow_region_mask(image, color, lo=0.5, hi=1.08, chroma_tol=0.035, canny=(60, 150), min_seed=20):
    """Conservative mask grown into shadows of the same surface.

    A shadow is the surface colour at lower brightness: same chromaticity, luminance
    ratio in [lo, hi]. Candidate shadow regions are split only at HARD edges (object
    outlines), so soft shadow boundaries do not separate a shadow from the lit surface.
    A candidate component is accepted only if it overlaps the conservative mask, i.e.
    it is connected to confirmed lit surface. Grey/metal objects enclosed by hard
    edges form separate components with no overlap and are never textured.
    """
    return _shadow_region_mask(image.shape, image.tobytes(), tuple(float(x) for x in color),
                               lo, hi, chroma_tol, tuple(canny), min_seed).copy()


@lru_cache(maxsize=128)
def _shadow_region_mask(shape, pixels, color, lo, hi, chroma_tol, canny, min_seed):
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    strict = region_mask(image, color)
    img = image.astype(np.float32)
    color = np.asarray(color, np.float32)
    chroma = img / np.maximum(img.sum(-1, keepdims=True), 1)
    ratio = img.mean(-1) / max(float(color.mean()), 1)
    raw = ((np.linalg.norm(chroma - color / max(float(color.sum()), 1), axis=-1) < chroma_tol)
           & (ratio > lo) & (ratio < hi)).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    cand = cv2.morphologyEx(cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel) * raw
    hard = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), *canny)
    cand[cv2.dilate(hard, kernel) > 0] = 0
    n, labels = cv2.connectedComponents(cand)
    if n <= 1:
        return strict
    overlap = np.bincount(labels[strict], minlength=n)
    keep = overlap >= min_seed
    keep[0] = False
    grown = cv2.erode((keep[labels] & raw.astype(bool)).astype(np.uint8), kernel).astype(bool)
    return strict | grown


def fill_seam(table, wall, image, colors, band=14, tolerance=60):
    """Assign the untextured band between wall and table masks to the nearer surface.

    The band comes from edge removal + erosion at the wall/table boundary. Only pixels
    lying BETWEEN the masks (d_table + d_wall <= 2*band, i.e. seams up to ~2*band wide)
    and colour-close to one of the surfaces are filled; arms and objects (far from both
    colours) are untouched.
    """
    if not table.any() or not wall.any():
        return table, wall
    d_table = cv2.distanceTransform((~table).astype(np.uint8), cv2.DIST_L2, 3)
    d_wall = cv2.distanceTransform((~wall).astype(np.uint8), cv2.DIST_L2, 3)
    gap = (d_table + d_wall <= 2 * band) & ~table & ~wall
    if not gap.any():
        return table, wall
    img = image.astype(np.float32)
    close = ((np.linalg.norm(img - np.asarray(colors['table'], np.float32), axis=-1) < tolerance)
             | (np.linalg.norm(img - np.asarray(colors['wall'], np.float32), axis=-1) < tolerance))
    gap &= close
    to_table = gap & (d_table <= d_wall)
    return table | to_table, wall | (gap & ~to_table)


@lru_cache(maxsize=256)
def episode_colors(raw_path):
    import h5py
    names = {'camera_top': 'head_camera', 'camera_wrist_left': 'left_camera', 'camera_wrist_right': 'right_camera'}
    colors = {}
    with h5py.File(safe_path(raw_path), 'r') as h:
        for camera, source in names.items():
            frame = cv2.imdecode(np.frombuffer(h[f'observation/{source}/rgb'][0], np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('Undecodable release frame')
            colors[camera] = estimate_colors(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return colors


def geometry(image, params):
    h, w = image.shape[:2]
    side, x, y, dx, dy = params
    ch, cw = max(1, round(h*side)), max(1, round(w*side))
    top, left = round(y*(h-ch)), round(x*(w-cw))
    cropped = cv2.resize(image[top:top+ch, left:left+cw], (w,h), interpolation=cv2.INTER_LINEAR)
    return cv2.warpAffine(cropped, np.float32([[1,0,dx*w],[0,1,dy*h]]), (w,h), borderMode=cv2.BORDER_REFLECT_101)


def perlin_noise(rng, size=256, cells=8):
    angles=rng.uniform(0,2*np.pi,(cells+1,cells+1))
    gradients=np.stack((np.cos(angles),np.sin(angles)),axis=-1)
    y,x=np.mgrid[:size,:size].astype(np.float32)*cells/size
    ix,iy=x.astype(int),y.astype(int);fx,fy=x-ix,y-iy
    u=fx**3*(fx*(fx*6-15)+10);v=fy**3*(fy*(fy*6-15)+10)
    def dot(dx,dy):
        g=gradients[iy+dy,ix+dx]
        return g[...,0]*(fx-dx)+g[...,1]*(fy-dy)
    return ((1-v)*((1-u)*dot(0,0)+u*dot(1,0))+v*((1-u)*dot(0,1)+u*dot(1,1))).astype(np.float32)


def procedural_texture(rng, size=256, kind=None):
    y, x = np.mgrid[:size,:size].astype(np.float32)/size
    kind = int(rng.integers(8)) if kind is None else kind
    noise = cv2.resize(rng.random((16,16)).astype(np.float32), (size,size), interpolation=cv2.INTER_CUBIC)
    patterns = [np.sin(x*70+noise*8), np.sin((x+y)*25+noise*10),
                np.sin(x*200)*np.sin(y*200), ((x*8)%1>.08)*((y*8)%1>.08),
                np.sin(x*60), (np.floor(x*8)+np.floor(y*8))%2, perlin_noise(rng,size),
                cv2.resize(rng.random((4,4)).astype(np.float32),(size,size),interpolation=cv2.INTER_NEAREST)*2-1]
    base = rng.uniform(100,220,3)
    return np.clip(base+patterns[kind][...,None]*rng.uniform(15,55),0,255).astype(np.uint8)


@lru_cache(maxsize=8)
def texture_files(directory):
    root = safe_path(directory)
    if root.name != 'seen':
        raise ValueError('robotwin_seen requires the seen directory itself')
    paths = []
    for p in sorted(root.iterdir()):
        p = safe_path(p)  # reject symlink escape into unseen BEFORE opening
        if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg'):
            paths.append(str(p))
    if not paths:
        raise ValueError('No seen textures')
    return tuple(paths)


@lru_cache(maxsize=64)
def read_texture(path):
    with Image.open(safe_path(path)) as im:
        return np.asarray(im.convert('RGB').resize((256,256))).copy()


# ---------------------------------------------------------------------------
# ORACLE control experiment ONLY (V3). Adds the EVALUATION texture folder to the
# texture pool to measure how much of the clean->random gap is explained by
# texture distribution. A model trained this way has seen test-set assets and
# must NEVER be submitted. Everything else (instructions, distractors, any other
# path) still goes through safe_path() and keeps rejecting 'unseen'.
# ---------------------------------------------------------------------------
ORACLE_SOURCE = 'robotwin_seen_plus_unseen_ORACLE'
ORACLE_ENV = 'LINGBOT_UNSEEN_TEXTURE_ORACLE'
ORACLE_TOKEN = 'NOT_FOR_SUBMISSION'


def require_oracle_opt_in():
    if os.environ.get(ORACLE_ENV) != ORACLE_TOKEN:
        raise PermissionError(f'{ORACLE_SOURCE} reads evaluation textures; set {ORACLE_ENV}={ORACLE_TOKEN} '
                              'only for the non-submitted control experiment')


@lru_cache(maxsize=2)
def oracle_unseen_files(directory):
    require_oracle_opt_in()
    root = Path(directory).expanduser().resolve()
    if root.name != 'unseen' or root.parent.name != 'background_texture':
        raise ValueError('oracle source requires .../background_texture/unseen itself')
    paths = []
    for p in sorted(root.iterdir()):
        p = p.resolve()
        if not p.is_relative_to(root):
            raise ValueError('symlink escape from unseen texture directory')
        if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg'):
            paths.append(str(p))
    if not paths:
        raise ValueError('No unseen textures')
    import logging
    logging.getLogger(__name__).warning('ORACLE: %d evaluation textures added to the pool; checkpoint is NOT FOR SUBMISSION', len(paths))
    return tuple(paths)


@lru_cache(maxsize=64)
def read_oracle_texture(path):
    require_oracle_opt_in()
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((256,256))).copy()


def make_texture(config, rng):
    source = config.get('source', 'procedural')
    if source == 'procedural':
        tile = procedural_texture(rng)
    elif source == 'procedural_v2':
        kind = int(rng.integers(8 + len(PROCEDURAL_V2)))
        if kind >= 8:  # new families: full frame at their own scale and not seamless, so not tiled
            return np.ascontiguousarray(np.rot90(PROCEDURAL_V2[kind - 8](rng), int(rng.integers(4))))
        tile = procedural_texture(rng, kind=kind)
    elif source == 'robotwin_seen':
        paths = texture_files(config['seen_dir'])
        tile = read_texture(paths[int(rng.integers(len(paths)))])
    elif source == ORACLE_SOURCE:
        # Uniform over the union, same single RNG draw as robotwin_seen, so V2 and V3
        # share every other random decision for the same sample.
        seen, unseen = texture_files(config['seen_dir']), oracle_unseen_files(config['unseen_dir'])
        k = int(rng.integers(len(seen) + len(unseen)))
        tile = read_texture(seen[k]) if k < len(seen) else read_oracle_texture(unseen[k - len(seen)])
    else:
        raise ValueError('Unsupported texture source')
    tile = np.rot90(tile, int(rng.integers(4)))
    size = int(rng.integers(64,257))
    tile = cv2.resize(tile, (size,size))
    return np.tile(tile, (math.ceil(256/size),math.ceil(256/size),1))[:256,:256]


def color_image(image, params, noise_seed):
    b,c,s,hue,noise,blur = params
    im = Image.fromarray(image)
    for cls, factor in [(ImageEnhance.Brightness,b),(ImageEnhance.Contrast,c),(ImageEnhance.Color,s)]:
        im = cls(im).enhance(factor)
    hsv = np.array(im.convert('HSV'))
    hsv[...,0] = (hsv[...,0].astype(np.int32)+hue)%256
    im = Image.fromarray(hsv, 'HSV').convert('RGB').filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(im).astype(np.float32)
    arr += np.random.default_rng(noise_seed).normal(0,noise,arr.shape)
    return np.clip(arr,0,255).astype(np.uint8)


class SampleAugment:
    def __init__(self, config, seed, epoch, index, raw_path, task):
        self.config, self.task = config, task
        for operation in ('color','geometric','texture','distractor'):
            probability=config.get(operation,{}).get('p',.5 if operation=='color' else .3)
            if not 0 <= probability <= 1:
                raise ValueError(f'{operation}.p must be in [0,1]')
        if config.get('texture', {}).get('mode') == 'global':
            check_global_texture(config['texture'])
        # V4 Cutout; None when absent. Pure validation, consumes no random numbers.
        self.occlusion = occlusion_config(config.get('occlusion'))
        # V4 temperature / motion blur / JPEG: one parameter set per sample from its own stream.
        self.photometric = photometric_config(config.get('photometric'))
        self.degradation = (photometric_params(self.photometric, sample_rng(seed, epoch, index, 'photometric'))
                            if self.photometric else {})
        if config.get('profile') == 'v2' and config.get('texture',{}).get('source') == 'robotwin_seen':
            texture_files(config['texture']['seen_dir'])
        if config.get('texture',{}).get('source') == ORACLE_SOURCE:
            if config.get('profile') != 'v2':
                raise ValueError('oracle texture source is only defined for profile v2')
            texture_files(config['texture']['seen_dir']); oracle_unseen_files(config['texture']['unseen_dir'])
        self._key = (seed, epoch, index)
        self.idle_arm = None
        self.rng = sample_rng(seed,epoch,index)
        self.noise_seed = int(sample_rng(seed,epoch,index,'noise').integers(2**32))
        self.state_rng = sample_rng(seed,epoch,index,'state')
        self.raw_path = raw_path
        self.geom = None
        self.color = None
        self.textures = {}
        self.placements = {}
        rng = self.rng
        g, c = config.get('geometric',{}), config.get('color',{})
        if rng.random() < g.get('p',.3):
            self.geom = (math.sqrt(rng.uniform(g.get('min_area',.9),1)),rng.random(),rng.random(),*rng.uniform(-g.get('max_shift',.04),g.get('max_shift',.04),2))
        if rng.random() < c.get('p',.5):
            # RoboTwin clean scenes are near-white, so brightness above ~1.1 clips large regions.
            (b0,b1),(c0,c1),(s0,s1) = (c.get('brightness',BRIGHTNESS),c.get('contrast',CONTRAST),c.get('saturation',SATURATION))
            self.color = (rng.uniform(b0,b1),rng.uniform(c0,c1),rng.uniform(s0,s1),int(rng.integers(-4,5)),rng.uniform(0,2),rng.uniform(0,.5))
        # Every operation gets its own Bernoulli decision, including inactive V1 operations.
        tc, dc = config.get('texture',{}), config.get('distractor',{})
        texture_on, self.distractor_on = rng.random() < tc.get('p',.3), rng.random() < dc.get('p',.3)
        # V4b global overlay: the on/off draw above stays on self.rng, the textures come from
        # per-camera streams so self.rng (instruction swap) matches V4 sample by sample.
        self.global_texture = config['profile'] == 'v2' and texture_on and tc.get('mode') == 'global'
        if config['profile'] == 'v2' and texture_on and not self.global_texture:
            self.textures = {region:make_texture(tc,rng) for region in tc.get('regions',['table','wall'])}
        self.distractor_on &= config['profile'] == 'v2'
        if not config.get('teacher_uses_clean',True):
            raise ValueError('This pipeline requires geometry-only teachers')

    def surface_masks(self, camera, image, colors):
        """Table/wall masks; shadow-aware on configured cameras, conservative elsewhere."""
        tc = self.config.get('texture', {})
        shadow = camera in tc.get('shadow_aware_cameras', SHADOW_AWARE_CAMERAS)
        masks = {region: (shadow_region_mask if shadow else region_mask)(image, color)
                 for region, color in colors.items()}
        if (tc.get('fill_seam', True) and 'table' in masks and 'wall' in masks
                and np.linalg.norm(np.asarray(colors['wall']) - np.asarray(colors['table'])) >= 24):
            masks['table'], masks['wall'] = fill_seam(masks['table'], masks['wall'], image, colors)
        return masks

    def observe_actions(self, item):
        """Called with the normalized per-feature action chunk before padding (V2b/V4 idle-arm focus)."""
        dc = self.config.get('distractor', {})
        v2b = self.config.get('profile') == 'v2' and dc.get('placement', 'v1') == 'v2b'
        if v2b or (self.occlusion is not None and self.occlusion['bias']['idle_focus_p'] > 0):
            self.idle_arm = detect_idle_arm(item, dc.get('idle_arm', {}))

    def v2b_enabled(self):
        return (self.config.get('texture', {}).get('mode', 'mask') in ('overlay', 'global')
                or self.config.get('distractor', {}).get('placement', 'v1') == 'v2b')

    def apply_pair(self, current, future=None):
        # Runtime camera names are qualified; keep external keys unchanged.
        prefix = "observation.images."
        if any(key.startswith(prefix) for key in current):
            names = {key.removeprefix(prefix): key for key in current}
            if len(names) != len(current):
                raise ValueError("Ambiguous camera aliases")
            canonical_current = {short: current[key] for short, key in names.items()}
            canonical_future = {key.removeprefix(prefix): value for key, value in (future or {}).items()}
            outputs = self.apply_pair(canonical_current, canonical_future or None)  # degrades and occludes once
            return tuple({names[key]: value for key, value in images.items()} for images in outputs)
        if self.v2b_enabled():
            return self._occlude(*self._degrade(*self._apply_pair_v2b(current, future)))
        students, teachers, future_students, future_teachers = {},{},{},{}
        colors = episode_colors(self.raw_path) if self.textures or self.distractor_on else {}
        for camera, tensor in current.items():
            images = [uint8_hwc(tensor)]
            if future and camera in future:
                images.append(uint8_hwc(future[camera]))
            masks = [self.surface_masks(camera, im, colors.get(camera, {})) for im in images]
            dc = self.config.get("distractor",{})
            placements = plan_distractors(dc,self.task,masks,self.rng) if self.distractor_on and camera in dc.get("cameras",["camera_top"]) else []
            for i,im in enumerate(images):
                teacher = geometry(im,self.geom) if self.geom else im.copy()
                student = im.copy()
                for region, texture in self.textures.items():
                    mask = masks[i][region]
                    # Do not invent wall/table separation when their colors coincide.
                    if region == 'wall' and np.linalg.norm(colors[camera]['wall']-colors[camera]['table']) < 24:
                        continue
                    alpha = cv2.GaussianBlur(mask.astype(np.float32),(0,0),1)*mask
                    tex = cv2.resize(texture,(im.shape[1],im.shape[0])).astype(np.float32)
                    illumination = im.mean(-1,keepdims=True)/max(1,float(colors[camera][region].mean()))
                    student = np.clip(student*(1-alpha[...,None])+tex*illumination*alpha[...,None],0,255).astype(np.uint8)
                student = paste_distractors(student,placements)
                if self.geom:
                    student = geometry(student,self.geom)
                if self.color:
                    student = color_image(student,self.color,self.noise_seed)
                a,b = (students,teachers) if i==0 else (future_students,future_teachers)
                a[camera],b[camera] = tensor_image(student,tensor),tensor_image(teacher,tensor)
        return self._occlude(*self._degrade(students,teachers,future_students,future_teachers))

    def _apply_pair_v2b(self, current, future=None):
        """V2b path. Texture: 'mask' (as before), 'overlay' (segmentation-free) or 'global' (V4b).
        Distractors: 'v1' (head only) or 'v2b' (all cameras, near objects, idle-arm focus,
        contact shadow). Order for overlay: distractors -> texture overlay (so pasted objects
        are textured like real ones) -> geometry -> colour. Teacher: geometry only."""
        tc, dc = self.config.get('texture', {}), self.config.get('distractor', {})
        overlay = tc.get('mode', 'mask') == 'overlay'
        v2b_place = dc.get('placement', 'v1') == 'v2b'
        focus = None
        if v2b_place and self.config.get('profile') == 'v2' and self.idle_arm is not None:
            if sample_rng(*self._key, 'idle').random() < dc.get('idle_focus_p', 0.0):
                focus = self.idle_arm
        distract = self.distractor_on or focus is not None
        need_colors = distract or (self.textures and not overlay)
        colors = episode_colors(self.raw_path) if need_colors else {}
        if focus is not None:
            cameras = {HEAD_CAMERA, WRIST_CAMERAS[focus]}
        else:
            cameras = set(dc.get('cameras', [HEAD_CAMERA]))
        students, teachers, future_students, future_teachers = {}, {}, {}, {}
        for camera, tensor in current.items():
            images = [uint8_hwc(tensor)]
            if future and camera in future:
                images.append(uint8_hwc(future[camera]))
            cam_colors = colors.get(camera, {})
            surf = [self.surface_masks(camera, im, cam_colors) for im in images] if (self.textures and not overlay) else None
            placements = []
            if distract and camera in cameras and 'table' in cam_colors:
                if v2b_place:
                    table = [region_mask(im, cam_colors['table']) for im in images]
                    placements = plan_distractors_v2b(dc, self.task, camera, table, images[0],
                                                      sample_rng(*self._key, f'distractor:{camera}'), focus)
                else:
                    masks = surf or [{'table': region_mask(im, cam_colors['table'])} for im in images]
                    placements = plan_distractors(dc, self.task, masks, self.rng)
            ov = overlay_params(sample_rng(*self._key, f'overlay:{camera}'), camera, tc.get('overlay', {})) \
                if (self.textures and overlay) else None
            gt = self.global_texture_params(camera) if self.global_texture else None
            for i, im in enumerate(images):
                teacher = geometry(im, self.geom) if self.geom else im.copy()
                student = im.copy()
                if surf is not None:
                    for region, texture in self.textures.items():
                        if region not in surf[i]:
                            continue
                        if region == 'wall' and np.linalg.norm(cam_colors['wall'] - cam_colors['table']) < 24:
                            continue
                        mask = surf[i][region]
                        alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1) * mask
                        tex = cv2.resize(texture, (im.shape[1], im.shape[0])).astype(np.float32)
                        illumination = im.mean(-1, keepdims=True) / max(1, float(cam_colors[region].mean()))
                        student = np.clip(student * (1 - alpha[..., None]) + tex * illumination * alpha[..., None], 0, 255).astype(np.uint8)
                if v2b_place:
                    student = paste_distractors_v2b(student, placements)
                else:
                    student = paste_distractors(student, [p[:3] for p in placements])
                if ov is not None:
                    student = overlay_texture(student, self.textures, ov)
                elif gt is not None:  # one texture over the whole frame: no wall/table line, objects included
                    student = overlay_texture(student, {'table': gt[0]}, (None, 0.0, gt[1], 0.0))
                if self.geom:
                    student = geometry(student, self.geom)
                if self.color:
                    student = color_image(student, self.color, self.noise_seed)
                a, b = (students, teachers) if i == 0 else (future_students, future_teachers)
                a[camera], b[camera] = tensor_image(student, tensor), tensor_image(teacher, tensor)
        return students, teachers, future_students, future_teachers

    def global_texture_params(self, camera):
        """V4b: this camera's texture and alpha from its own stream, shared by current and future frames."""
        tc = self.config['texture']
        rng = sample_rng(*self._key, f'global_texture:{camera}')
        alpha = float(rng.uniform(*tc.get('alpha', GLOBAL_ALPHA)))
        return make_texture(tc, rng), alpha

    def _degrade(self, students, teachers, future_students, future_teachers):
        """V4 photometric degradations after geometry/colour and before Cutout, students only;
        the per-sample parameters are shared by every camera and the future frame."""
        if not self.degradation:
            return students, teachers, future_students, future_teachers
        for images in (students, future_students):
            for camera, tensor in images.items():
                images[camera] = tensor_image(degrade(uint8_hwc(tensor), self.degradation), tensor)
        return students, teachers, future_students, future_teachers

    def occlusion_focus(self):
        """Idle arm whose head half / wrist front receives this sample's blocks, else None."""
        bias = self.occlusion['bias']
        if self.idle_arm is not None and sample_rng(*self._key, 'occlusion:idle').random() < bias['idle_focus_p']:
            return self.idle_arm
        return None

    def occlusion_blocks(self, camera, h, w, focus=None):
        """Blocks for one camera from its own stream. p decides presence; bias only moves centres."""
        oc = self.occlusion
        rng = sample_rng(*self._key, f'occlusion:{camera}')
        present, front = rng.random() < oc['p'], rng.random() < oc['bias']['gripper_front_p']
        if not present:
            return []
        y0, y1 = oc['bias']['head_region_y']
        region = None
        if focus is not None:
            if camera == HEAD_CAMERA:
                region = (0.0, y0, 0.5, y1) if focus == 'left' else (0.5, y0, 1.0, y1)
            elif camera == WRIST_CAMERAS[focus]:
                region = oc['bias']['wrist_front_region']
        elif front and camera in WRIST_CAMERAS.values():
            region = oc['bias']['wrist_front_region']
        return plan_occlusion(oc, rng, h, w, region)

    def _occlude(self, students, teachers, future_students, future_teachers):
        """V4 Cutout, last: after geometry/colour, students only; current and future share blocks."""
        if self.occlusion is None:
            return students, teachers, future_students, future_teachers
        focus = self.occlusion_focus()
        for camera in self.occlusion['cameras']:
            if camera not in students:
                continue
            blocks = self.occlusion_blocks(camera, *students[camera].shape[-2:], focus)
            for images in (students, future_students):
                if blocks and camera in images:
                    images[camera] = tensor_image(occlude(uint8_hwc(images[camera]), blocks), images[camera])
        return students, teachers, future_students, future_teachers

    def perturb_state(self,state):
        config = self.config.get('state_noise',{})
        if not config.get('enabled',False):
            return state
        noise = self.state_rng.normal(0,config.get('std',0),tuple(state.shape))
        return state+torch.as_tensor(noise,dtype=state.dtype,device=state.device)


@lru_cache(maxsize=4)
def distractor_library(directory):
    root = safe_path(directory)
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest.get('source') != 'release_clean_first_head_frames':
        raise ValueError('Unapproved distractor library source')
    for entry in manifest['items']:
        path = safe_path(root/entry['file'])
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Distractor path/hash mismatch')
    return root,manifest['items']


@lru_cache(maxsize=128)
def read_cutout(path):
    with Image.open(safe_path(path)) as im:
        return np.array(im.convert('RGBA'))


def plan_distractors(config, task, masks, rng):
    root, library = distractor_library(config['library_dir'])
    candidates = [e for e in library if e['task'] != task]
    if not candidates:
        return []
    allowed = np.logical_and.reduce([m['table'] for m in masks])
    allowed = cv2.erode(allowed.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    h,w = allowed.shape
    placements = []
    for _ in range(int(rng.integers(1,config.get('max_count',3)+1))):
        entry = candidates[int(rng.integers(len(candidates)))]
        patch = read_cutout(str(root/entry['file']))
        scale = rng.uniform(.5,1.2)*w/320
        pw,ph = max(2,round(patch.shape[1]*scale)),max(2,round(patch.shape[0]*scale))
        if pw >= w or ph >= h:
            continue
        patch = cv2.resize(patch,(pw,ph))
        if rng.random()<.5:
            patch = patch[:,::-1].copy()
        support = patch[...,3]>0
        for _ in range(config.get('max_retries',20)):
            x,y = int(rng.integers(w-pw)),int(rng.integers(h-ph))
            roi = allowed[y:y+ph,x:x+pw]
            if support.any() and np.all(roi[support]):
                placements.append((x,y,patch))
                roi[support] = False
                break
    return placements


def paste_distractors(image, placements):
    image = image.copy()
    for x,y,patch in placements:
        h,w = patch.shape[:2]; a = patch[...,3:4].astype(np.float32)/255
        roi=image[y:y+h,x:x+w]
        image[y:y+h,x:x+w]=np.clip(roi*(1-a)+patch[...,:3]*a,0,255).astype(np.uint8)
    return image


# ---------------------------------------------------------------------------
# V2b: segmentation-free texture overlay + shortcut-breaking distractors.
# Motivation (observed in evaluation): the clean-trained policy learned
# "non-white thing in front of the gripper => move/grasp". These samples show
# textures and extra objects in front of the robot while the demonstrated action
# (the label) ignores them, so presence of objects/texture stops predicting motion.
# ---------------------------------------------------------------------------
HEAD_CAMERA = 'camera_top'
WRIST_CAMERAS = {'left': 'camera_wrist_left', 'right': 'camera_wrist_right'}


def overlay_params(rng, camera, oc):
    """Per-camera random wall/table split line and blend strength (no segmentation)."""
    alpha = float(rng.uniform(*oc.get('alpha', (0.2, 0.5))))
    tilt = float(np.deg2rad(rng.uniform(-oc.get('tilt_deg', 5), oc.get('tilt_deg', 5))))
    if camera == HEAD_CAMERA:
        y0 = float(rng.uniform(*oc.get('head_line', (0.05, 0.35))))
    elif rng.random() < oc.get('wrist_wall_p', 0.3):
        y0 = float(rng.uniform(*oc.get('wrist_line', (0.0, 0.5))))
    else:
        y0 = None                                   # wrist view usually sees only table
    return y0, tilt, alpha, float(oc.get('feather', 3))


def overlay_texture(image, textures, params):
    """Blend a wall texture above a random line and a table texture below it over the
    WHOLE image. Texture is modulated by the image's own luminance so shading, edges
    and objects stay visible: out = (1-a)*img + a*tex*lum."""
    y0, tilt, alpha, feather = params
    h, w = image.shape[:2]
    table = textures.get('table', next(iter(textures.values())))
    tex = cv2.resize(table, (w, h)).astype(np.float32)
    if y0 is not None and 'wall' in textures:
        wall = cv2.resize(textures['wall'], (w, h)).astype(np.float32)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        boundary = y0 * h + np.tan(tilt) * (xx - w / 2)
        above = 1.0 / (1.0 + np.exp(np.clip((yy - boundary) / max(feather, 1e-3), -50, 50)))
        tex = above[..., None] * wall + (1 - above[..., None]) * tex
    img = image.astype(np.float32)
    lum = img.mean(-1, keepdims=True) / max(float(img.mean()), 1.0)
    return np.clip((1 - alpha) * img + alpha * tex * lum, 0, 255).astype(np.uint8)


def object_anchors(image, table_mask):
    """Boundary pixels of coloured, non-table blobs (likely task objects; arms are mostly
    achromatic) with the outward direction from their blob centroid. Boundary, not interior,
    so 'near' placements land beside the object rather than on it."""
    chroma = image.max(-1).astype(np.int16) - image.min(-1).astype(np.int16)
    blob = ((chroma > 40) & (image.mean(-1) > 50) & ~table_mask).astype(np.uint8)
    edge = blob.astype(bool) & ~cv2.erode(blob, np.ones((3, 3), np.uint8)).astype(bool)
    _, labels, _, centroids = cv2.connectedComponentsWithStats(blob)
    points = np.argwhere(edge)
    if len(points) == 0:
        return points, np.zeros(0)
    cx, cy = centroids[labels[points[:, 0], points[:, 1]]].T
    outward = np.arctan2(points[:, 0] - cy, points[:, 1] - cx)
    return points, outward


def plan_distractors_v2b(config, task, camera, masks, image, rng, focus=None):
    """Distractors on any configured camera. Optional placement near existing objects
    (hard negatives) and, under idle-arm focus, inside the idle arm's half of the head view."""
    root, library = distractor_library(config['library_dir'])
    candidates = [e for e in library if e['task'] != task]
    if not candidates or not masks:
        return []
    allowed = np.logical_and.reduce([m for m in masks])
    allowed = cv2.erode(allowed.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    h, w = allowed.shape
    if focus is not None and camera == HEAD_CAMERA:
        side = np.zeros_like(allowed)
        side[:, :w // 2] = focus == 'left'
        side[:, w // 2:] = focus == 'right'
        allowed &= side
    anchors, outward = object_anchors(image, masks[0])
    lo, hi = (1.0, 1.0) if camera == HEAD_CAMERA else tuple(config.get('wrist_scale', (1.5, 3.0)))
    placements = []
    for _ in range(int(rng.integers(1, config.get('max_count', 4) + 1))):
        entry = candidates[int(rng.integers(len(candidates)))]
        source = read_cutout(str(root / entry['file']))
        base = rng.uniform(.5, 1.2) * w / 320 * rng.uniform(lo, hi)
        flip = rng.random() < .5
        near = len(anchors) > 0 and rng.random() < config.get('near_object_p', 0.5)
        shadow = float(rng.uniform(.25, .45)) if config.get('shadow', True) else 0.0
        retries = config.get('max_retries', 20)
        placed = False
        # Free table area is small in close-up wrist views: retry at 70% and 50% size.
        for shrink in (1.0, 0.7, 0.5):
            pw, ph = max(2, round(source.shape[1] * base * shrink)), max(2, round(source.shape[0] * base * shrink))
            if pw >= w or ph >= h:
                continue
            patch = cv2.resize(source, (pw, ph))
            if flip:
                patch = patch[:, ::-1].copy()
            support = patch[..., 3] > 0
            for _ in range(max(1, retries // 3)):
                if near:
                    k = int(rng.integers(len(anchors)))
                    ay, ax = anchors[k]
                    # outward from the object (+-90 deg); +4 px clears the 3 px erosion margin
                    angle = outward[k] + rng.uniform(-np.pi / 2, np.pi / 2)
                    dist = rng.uniform(.6, 1.5) * max(pw, ph) + 4
                    x, y = int(ax + dist * np.cos(angle) - pw / 2), int(ay + dist * np.sin(angle) - ph / 2)
                    if x < 0 or y < 0 or x + pw > w or y + ph > h:
                        continue
                else:
                    x, y = int(rng.integers(w - pw)), int(rng.integers(h - ph))
                roi = allowed[y:y + ph, x:x + pw]
                if support.any() and np.all(roi[support]):
                    placements.append((x, y, patch, shadow))
                    roi[support] = False
                    placed = True
                    break
            if placed:
                break
    return placements


def paste_distractors_v2b(image, placements):
    """Paste cutouts with a soft contact shadow so 'floating sticker' is not a cue."""
    out = image.astype(np.float32)
    H, W = out.shape[:2]
    for x, y, patch, shadow in placements:
        h, w = patch.shape[:2]
        if shadow > 0:
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, (int(x + w / 2), int(y + h * 0.92)), (max(1, int(w * 0.5)), max(1, int(h * 0.18))), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), max(1.0, h * 0.08))
            out *= (1 - shadow * m)[..., None]
        a = patch[..., 3:4].astype(np.float32) / 255
        roi = out[y:y + h, x:x + w]
        out[y:y + h, x:x + w] = roi * (1 - a) + patch[..., :3] * a
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_idle_arm(item, config):
    """'left'/'right' if exactly one arm (joints + gripper) stays still over the valid
    part of the action chunk, else None. Uses normalized release actions only."""
    arm = item.get(config.get('arm_key', 'action.arm.position'))
    grip = item.get(config.get('gripper_key', 'action.effector.position'))
    if arm is None or grip is None:
        return None
    arm, grip = torch.as_tensor(arm).float(), torch.as_tensor(grip).float()
    pad = item.get('action_is_pad')
    if pad is not None:
        valid = ~torch.as_tensor(pad).bool()
        arm, grip = arm[valid], grip[valid]
    if arm.ndim != 2 or arm.shape[0] < 2 or grip.ndim != 2 or grip.shape[-1] < 2:
        return None
    thr, half = float(config.get('threshold', 0.05)), arm.shape[-1] // 2

    def still(joints, gripper):
        return bool((joints - joints[0]).abs().max() < thr and (gripper - gripper[0]).abs().max() < thr)

    left, right = still(arm[:, :half], grip[:, 0]), still(arm[:, half:], grip[:, 1])
    return 'left' if left and not right else 'right' if right and not left else None


# ---------------------------------------------------------------------------
# V4: occlusion blocks (Cutout / Random Erasing, rule interpretation 2.1.1 whitelist).
# Pixel-level degradation only: solid dark (R=G=B) or per-pixel uniform-noise
# rectangles, ellipses and rounded rectangles over the final student image; no
# shading, highlights, shadows or textures. No surface masks, colour estimates or
# object anchors: blocks may cover table, wall, arms or task objects. The optional
# idle-arm / gripper-front placement bias is PENDING organizer confirmation.
# ---------------------------------------------------------------------------
OCCLUSION_SHAPES = ('rect', 'ellipse', 'rounded_rect')
OCCLUSION_FILLS = ('dark', 'noise')
# Object centroids on real clean wrist frames lie at x 0.62-0.90, y 0.21-0.69 (README, V4).
WRIST_FRONT_REGION = (0.3, 0.15, 0.95, 0.85)


def _section(section, allowed, name):
    if not isinstance(section, dict):
        raise ValueError(f'{name} must be a mapping')
    unknown = set(section) - set(allowed)
    if unknown:
        raise ValueError(f'{name} has unknown keys {sorted(unknown)}')
    return section


def _number(value, name, lo, hi, integer=False, section='occlusion'):
    kinds = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not lo <= value <= hi:
        raise ValueError(f'{section}.{name} must be {"an integer" if integer else "a number"} in [{lo},{hi}]')
    return int(value) if integer else float(value)


def _interval(value, name, lo, hi, integer=False, strict=False, section='occlusion'):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{section}.{name} must be [min, max]')
    a, b = (_number(x, name, lo, hi, integer, section) for x in value)
    if a > b or (strict and a == b):
        raise ValueError(f'{section}.{name} must be increasing')
    return a, b


def occlusion_config(oc):
    """Validated V4 settings; None when absent or inactive, so V1/V2/V2b stay bitwise unchanged."""
    if oc is None:
        return None
    oc = _section(oc, ('p', 'cameras', 'count', 'area', 'aspect', 'shapes', 'rotation_deg', 'fill', 'bias'), 'occlusion')
    known = (HEAD_CAMERA, *WRIST_CAMERAS.values())
    cameras, shapes = oc.get('cameras', list(known)), oc.get('shapes', list(OCCLUSION_SHAPES))
    for name, values, allowed in (('cameras', cameras, known), ('shapes', shapes, OCCLUSION_SHAPES)):
        if (not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values)
                or len(set(values)) != len(values) or not set(values) <= set(allowed)):
            raise ValueError(f'occlusion.{name} must be distinct values from {allowed}')
    if not shapes:
        raise ValueError('occlusion.shapes must not be empty')
    fill = _section(oc.get('fill', {}), ('mode_p', 'dark_value'), 'occlusion.fill')
    mode_p = _section(fill.get('mode_p', {'dark': 0.7, 'noise': 0.3}), OCCLUSION_FILLS, 'occlusion.fill.mode_p')
    mode_p = {m: _number(mode_p.get(m, 0), f'fill.mode_p.{m}', 0, 1) for m in OCCLUSION_FILLS}
    if abs(sum(mode_p.values()) - 1) > 1e-6:
        raise ValueError('occlusion.fill.mode_p must sum to 1')
    bias = _section(oc.get('bias', {}), ('idle_focus_p', 'gripper_front_p', 'head_region_y', 'wrist_front_region'), 'occlusion.bias')
    region = bias.get('wrist_front_region', WRIST_FRONT_REGION)
    if not isinstance(region, (list, tuple)) or len(region) != 4:
        raise ValueError('occlusion.bias.wrist_front_region must be [x0, y0, x1, y1]')
    x0, x1 = _interval(region[0::2], 'bias.wrist_front_region x', 0, 1, strict=True)
    y0, y1 = _interval(region[1::2], 'bias.wrist_front_region y', 0, 1, strict=True)
    config = {
        'p': _number(oc.get('p', 0.5), 'p', 0, 1),
        'cameras': tuple(cameras),
        'count': _interval(oc.get('count', (1, 3)), 'count', 1, 16, integer=True),
        'area': _interval(oc.get('area', (0.02, 0.10)), 'area', 1e-4, 0.5),
        'aspect': _interval(oc.get('aspect', (0.5, 2.0)), 'aspect', 0.1, 10),
        'shapes': tuple(shapes),
        'rotation_deg': _number(oc.get('rotation_deg', 15), 'rotation_deg', 0, 90),
        'dark_p': mode_p['dark'],
        'dark_value': _interval(fill.get('dark_value', (0, 60)), 'fill.dark_value', 0, 255, integer=True),
        'bias': {'idle_focus_p': _number(bias.get('idle_focus_p', 0), 'bias.idle_focus_p', 0, 1),
                 'gripper_front_p': _number(bias.get('gripper_front_p', 0), 'bias.gripper_front_p', 0, 1),
                 'head_region_y': _interval(bias.get('head_region_y', (0.3, 1.0)), 'bias.head_region_y', 0, 1, strict=True),
                 'wrist_front_region': (x0, y0, x1, y1)},
    }
    return config if config['p'] > 0 and config['cameras'] else None


def occlusion_polygon(shape, area, aspect, corner, angle):
    """Centred outline (N,2) in pixels enclosing `area`; aspect = width/height before rotation."""
    if shape == 'rect':
        w, h = math.sqrt(area * aspect), math.sqrt(area / aspect)
        points = np.array([(-w, -h), (w, -h), (w, h), (-w, h)]) / 2
    elif shape == 'ellipse':
        w, h = math.sqrt(4 * area * aspect / math.pi), math.sqrt(4 * area / (math.pi * aspect))
        t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        points = np.stack((w / 2 * np.cos(t), h / 2 * np.sin(t)), -1)
    else:  # rounded_rect: corner radius = corner * half of the short side
        m = min(math.sqrt(aspect), 1 / math.sqrt(aspect))
        s = math.sqrt(area / (1 - (4 - math.pi) * (corner * m / 2) ** 2))
        w, h, r = s * math.sqrt(aspect), s / math.sqrt(aspect), corner * s * m / 2
        t = np.linspace(0, np.pi / 2, 9)
        points = np.concatenate([np.stack((sx * (w / 2 - r) + r * np.cos(start + t), sy * (h / 2 - r) + r * np.sin(start + t)), -1)
                                 for sx, sy, start in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 3 * np.pi / 2))])
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return points @ np.array([[c, s], [-s, c]])


def _centre(u, lo, hi, half, size):
    """Map u in [0,1) into [lo,hi] intersect [half,size-half], keeping the whole block inside the image."""
    a, b = max(lo, half), min(hi, size - half)
    if a > b:  # region narrower than the block: nearest feasible centre
        a = b = min(max((lo + hi) / 2, half), size - half) if 2 * half < size else size / 2
    return a + u * (b - a)


def plan_occlusion(oc, rng, h, w, region=None):
    """Blocks (outline normalised to [0,1], fill mode, dark value, noise seed). `region`
    (normalised x0,y0,x1,y1) bounds the centres. Every block consumes the same draws, so a
    placement bias moves blocks without changing their shape, size or fill."""
    x0, y0, x1, y1 = region or (0.0, 0.0, 1.0, 1.0)
    blocks = []
    for _ in range(int(rng.integers(oc['count'][0], oc['count'][1] + 1))):
        shape = oc['shapes'][int(rng.integers(len(oc['shapes'])))]
        area = rng.uniform(*oc['area']) * h * w
        aspect = math.exp(rng.uniform(*np.log(oc['aspect'])))
        angle, corner = rng.uniform(-oc['rotation_deg'], oc['rotation_deg']), rng.uniform(0.2, 0.5)
        u, v = rng.random(), rng.random()
        mode = 'dark' if rng.random() < oc['dark_p'] else 'noise'
        value, seed = int(rng.integers(oc['dark_value'][0], oc['dark_value'][1] + 1)), int(rng.integers(2**32))
        outline = occlusion_polygon(shape, area, aspect, corner, angle)
        bx, by = np.abs(outline).max(0)
        centre = (_centre(u, x0 * w, x1 * w, bx, w), _centre(v, y0 * h, y1 * h, by, h))
        blocks.append(((outline + centre) / (w, h), mode, value, seed))
    return blocks


def _coverage(outline, h, w, ss=4):
    """Pixel coverage of the block's bounding box from ss x ss supersampling: exactly 1 inside,
    fractional only on pixels the outline crosses (1-px anti-aliasing; cv2.LINE_AA blurs ~2 px)."""
    points = outline * (w, h)
    x0, y0 = np.maximum(np.floor(points.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(points.max(0)).astype(int) + 1, (w, h))
    mask = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    cv2.fillPoly(mask, [np.round((points - (x0, y0)) * ss * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    return mask.reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3), dtype=np.float32), (slice(y0, y1), slice(x0, x1))


def occlusion_alpha(outline, h, w):
    """Full-frame coverage of one block."""
    alpha = np.zeros((h, w), np.float32)
    crop, box = _coverage(outline, h, w)
    alpha[box] = crop
    return alpha


def occlude(image, blocks):
    """Paste blocks in order; inside a block every pixel is exactly the fill value."""
    out = image.copy()
    h, w = image.shape[:2]
    for outline, mode, value, seed in blocks:
        alpha, box = _coverage(outline, h, w)
        alpha = alpha[..., None]
        fill = (np.float32(value) if mode == 'dark'
                else np.random.default_rng(seed).integers(0, 256, alpha.shape[:2] + image.shape[2:]).astype(np.float32))
        out[box] = np.clip(np.rint(out[box] * (1 - alpha) + fill * alpha), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# V4: photometric degradations (rule interpretation 2.1.1 whitelist: colour temperature,
# slight motion blur, JPEG compression artefacts). Pixel-level only; no flare, lens glare or
# relighting (not whitelisted; relighting is blacklisted in 2.1.2). Applied after geometry and
# colour and before Cutout, so occlusion fill values stay exact.
# ---------------------------------------------------------------------------
PHOTOMETRIC = {'temperature': ('p', 'shift'), 'motion_blur': ('p', 'length', 'angle_deg'), 'jpeg': ('p', 'quality')}


def photometric_config(pc):
    """Validated V4 degradations; None when absent or all off, so V1/V2/V2b stay bitwise unchanged.
    A listed operation must give its own p; omitted operations are off."""
    if pc is None:
        return None
    pc = _section(pc, PHOTOMETRIC, 'photometric')
    ops = {op: _section(pc.get(op, {'p': 0}), keys, f'photometric.{op}') for op, keys in PHOTOMETRIC.items()}
    for op, section in ops.items():
        if 'p' not in section:
            raise ValueError(f'photometric.{op}.p is required')
    t, m, j = ops['temperature'], ops['motion_blur'], ops['jpeg']
    config = {
        'temperature': {'p': _number(t['p'], 'temperature.p', 0, 1, section='photometric'),
                        'shift': _interval(t.get('shift', (-0.15, 0.15)), 'temperature.shift', -0.5, 0.5, section='photometric')},
        # length in pixels at 320 px width; capped at 15 px to stay a slight blur
        'motion_blur': {'p': _number(m['p'], 'motion_blur.p', 0, 1, section='photometric'),
                        'length': _interval(m.get('length', (3, 7)), 'motion_blur.length', 1, 15, integer=True, section='photometric'),
                        'angle_deg': _interval(m.get('angle_deg', (0, 180)), 'motion_blur.angle_deg', 0, 180, section='photometric')},
        'jpeg': {'p': _number(j['p'], 'jpeg.p', 0, 1, section='photometric'),
                 'quality': _interval(j.get('quality', (40, 90)), 'jpeg.quality', 1, 100, integer=True, section='photometric')},
    }
    return config if any(op['p'] > 0 for op in config.values()) else None


def photometric_params(pc, rng):
    """Fired operations of one sample in pipeline order. Every operation draws its values whether
    or not it fires, so one probability never shifts another operation's parameters."""
    t, m, j = pc['temperature'], pc['motion_blur'], pc['jpeg']
    draws = (('temperature', rng.random() < t['p'], float(rng.uniform(*t['shift']))),
             ('motion_blur', rng.random() < m['p'],
              (int(rng.integers(m['length'][0], m['length'][1] + 1)), float(rng.uniform(*m['angle_deg'])))),
             ('jpeg', rng.random() < j['p'], int(rng.integers(j['quality'][0], j['quality'][1] + 1))))
    return {op: value for op, on, value in draws if on}


def motion_kernel(taps, angle_deg):
    """Linear motion-blur kernel: `taps` points 1 px apart through the centre along angle_deg
    (0 = horizontal, 90 = vertical), bilinearly splatted and normalised to sum 1."""
    r = (taps - 1) / 2
    c = math.ceil(r) + 1
    kernel = np.zeros((2 * c + 1, 2 * c + 1), np.float64)
    dx, dy = round(math.cos(math.radians(angle_deg)), 12), round(-math.sin(math.radians(angle_deg)), 12)
    for s in np.arange(taps) - r:
        x, y = c + s * dx, c + s * dy
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        kernel[y0:y0 + 2, x0:x0 + 2] += np.outer((1 - fy, fy), (1 - fx, fx))
    return (kernel / kernel.sum()).astype(np.float32)


def jpeg_roundtrip(image, quality):
    """Encode and decode at `quality`; OpenCV codecs are BGR, so convert both ways."""
    ok, data = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(image, params):
    """Fired V4 degradations on one RGB uint8 image: temperature -> motion blur -> JPEG."""
    out = np.ascontiguousarray(image)
    if 'temperature' in params:  # t > 0 warmer: R x (1+t), B x (1-t), G unchanged
        t = params['temperature']
        out = np.clip(np.rint(out * np.float32([1 + t, 1, 1 - t])), 0, 255).astype(np.uint8)
    if 'motion_blur' in params:  # length is given at 320 px width
        length, angle = params['motion_blur']
        taps = max(1, int(length * out.shape[1] / 320 + 0.5))
        out = cv2.filter2D(out, -1, motion_kernel(taps, angle), borderType=cv2.BORDER_REFLECT_101)
    if 'jpeg' in params:
        out = jpeg_roundtrip(out, params['jpeg'])
    return out


# ---------------------------------------------------------------------------
# V4b: global texture overlay. NOT FOR SUBMISSION until the organizer confirms in writing:
# rules 2.1.2 blacklists background texture replacement and style transfer, and a global
# overlay may be judged as either. One procedural texture per camera is blended over the
# WHOLE frame (no wall/table line, objects and arms included) with overlay_texture's
# luminance-preserving formula; enabling it requires texture.global_ack.
# ---------------------------------------------------------------------------
GLOBAL_ACK = 'PENDING_ORGANIZER_CONFIRMATION'
GLOBAL_ALPHA = (0.1, 0.3)
GLOBAL_SOURCES = ('procedural', 'procedural_v2')   # never asset folders


def check_global_texture(tc):
    """texture.mode global: procedural sources only, and p > 0 only with the explicit ack."""
    if tc.get('source', 'procedural') not in GLOBAL_SOURCES:
        raise ValueError(f'texture.mode global only supports sources {GLOBAL_SOURCES}')
    _interval(tc.get('alpha', GLOBAL_ALPHA), 'alpha', 0, 1, section='texture')
    if tc.get('p', .3) > 0 and tc.get('global_ack') != GLOBAL_ACK:
        raise ValueError(f'texture.mode global with p > 0 requires texture.global_ack: {GLOBAL_ACK} '
                         '(may count as rules 2.1.2 texture replacement; not for submission)')


# Hand-set colour ranges (RGB, darkest to lightest) for common table and wall finishes;
# not fitted to any dataset.
LIGHT = ((215, 214, 208), (250, 250, 247))
GREY = ((105, 106, 108), (195, 195, 195))
BEIGE = ((190, 172, 140), (238, 228, 208))
WOOD = (((92, 58, 34), (140, 94, 58)), ((150, 104, 62), (205, 160, 110)), ((205, 172, 130), (236, 212, 176)))
FABRIC = (((38, 46, 78), (72, 84, 124)), ((88, 92, 58), (130, 130, 88)), ((98, 40, 44), (142, 70, 70)), GREY, BEIGE)
CHIPS = (((55, 55, 55), (95, 95, 95)), ((228, 228, 222), (250, 250, 246)), ((146, 78, 52), (186, 112, 80)),
         ((186, 156, 88), (216, 186, 122)), ((108, 124, 108), (146, 162, 140)))


def _colour(rng, box, jitter=4.0):
    """A colour along a hand-set range (keeps its hue) with a small per-channel jitter."""
    lo, hi = np.float32(box[0]), np.float32(box[1])
    return lo + rng.random() * (hi - lo) + rng.uniform(-jitter, jitter, 3).astype(np.float32)


def _smooth(rng, cells, size):
    return cv2.resize(rng.random((cells, cells)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def _finish(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def wood_texture(rng, size=256):
    """Planks: growth rings around a distant pith (dark late-wood lines) plus streaks along the grain."""
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    planks = int(rng.integers(1, 5))
    index = np.minimum((y * planks).astype(int), planks - 1)
    cx, cy = rng.uniform(-1, 2, planks)[index], rng.uniform(-3, -1, planks)[index]
    r = np.sqrt(((x - cx) * rng.uniform(.05, .2)) ** 2 + (y - cy) ** 2)
    rings = (r * rng.uniform(12, 35) + _smooth(rng, 4, size) * rng.uniform(.5, 1.5)) % 1
    streak = cv2.resize(rng.random((size, 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    v = np.clip(.8 * rings ** rng.uniform(3, 6) + .35 * (streak - .5), 0, 1)
    seam = (y * planks) % 1 < 1.5 / size * planks if planks > 1 else np.zeros_like(y, bool)
    light = _colour(rng, WOOD[int(rng.integers(len(WOOD)))])
    image = light * (1 - v[..., None] * rng.uniform(.25, .45))
    image[seam] *= .6
    return _finish(image)


def marble_texture(rng, size=256):
    """Light stone with sharp turbulent veins and faint clouding."""
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    turbulence = sum(_smooth(rng, cells, size) / k for k, cells in ((1, 4), (2, 8), (4, 16), (8, 32)))
    a = rng.uniform(0, np.pi)
    t = (x * np.cos(a) + y * np.sin(a)) * rng.uniform(1, 3) + turbulence * rng.uniform(.3, .8)
    vein = (1 - np.abs(np.sin(np.pi * t))) ** rng.uniform(10, 30)
    base = _colour(rng, (LIGHT, BEIGE)[int(rng.integers(2))]) * (1 - .04 * turbulence[..., None])
    veins = _colour(rng, ((80, 82, 86), (165, 165, 165)))
    return _finish(base * (1 - vein[..., None]) + veins * vein[..., None])


def tile_texture(rng, size=256):
    """Square tiles (plain or checked) separated by grout lines, slight per-tile shade variation."""
    n = int(rng.integers(2, 9))
    y, x = np.mgrid[:size, :size]
    iy, ix = y * n // size, x * n // size
    first = _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    second = first if rng.random() < .6 else _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    shade = 1 + rng.normal(0, .025, (n, n)).astype(np.float32)[iy, ix]
    image = np.where(((iy + ix) % 2 == 0)[..., None], first, second) * shade[..., None]
    width = rng.uniform(1, 3.5)
    grout = ((y * n) % size < width * n) | ((x * n) % size < width * n)
    image[grout] = first * rng.choice([rng.uniform(.55, .8), rng.uniform(1.05, 1.15)])
    return _finish(image + rng.normal(0, 1.5, image.shape[:2])[..., None])


def weave_texture(rng, size=256):
    """Fabric: plain or twill weave of shaded threads in one or two colours."""
    t = int(rng.integers(3, 8))
    y, x = np.mgrid[:size, :size]
    over = ((x // t + y // t) % 2 == 0) if rng.random() < .5 else ((x // t - y // t) % 4 < 2)
    shade = np.where(over, np.sin(np.pi * (x % t + .5) / t), np.sin(np.pi * (y % t + .5) / t)).astype(np.float32)
    warp = _colour(rng, FABRIC[int(rng.integers(len(FABRIC)))])
    weft = warp * rng.uniform(.82, 1.0) if rng.random() < .8 else _colour(rng, FABRIC[int(rng.integers(len(FABRIC)))])
    fibre = 1 + rng.normal(0, .04, (size // t + 1, size // t + 1)).astype(np.float32)[y // t, x // t]
    image = np.where(over[..., None], warp, weft) * ((.72 + .28 * shade) * fibre)[..., None]
    return _finish(image)


def terrazzo_texture(rng, size=256):
    """Terrazzo chips or fine speckles on a plain base."""
    image = np.empty((size, size, 3), np.float32)
    image[:] = _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    image += rng.normal(0, 1.5, (size, size, 1))
    speckle = rng.random() < .4
    for _ in range(int(rng.integers(150, 500))):
        r = rng.uniform(.5, 1.5) if speckle else 1 + 6 * rng.random() ** 2
        axes = (max(1, round(r)), max(1, round(r * rng.uniform(.5, 1))))
        centre = (int(rng.integers(size)), int(rng.integers(size)))
        colour = _colour(rng, CHIPS[int(rng.integers(len(CHIPS)))]).tolist()
        cv2.ellipse(image, centre, axes, float(rng.uniform(0, 180)), 0, 360, colour, -1)
    return _finish(image)


def brushed_metal_texture(rng, size=256):
    """Neutral grey sheet with fine streaks along one direction and a broad sheen."""
    base = _colour(rng, ((138, 140, 144), (205, 206, 208)), 2)
    streak = cv2.resize(rng.normal(0, 1, (size, 4)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    fine = cv2.blur(rng.normal(0, 1, (size, size)).astype(np.float32), (31, 1))
    sheen = _smooth(rng, 2, size) - .5
    v = streak * rng.uniform(2, 6) + fine * rng.uniform(8, 16) + sheen * rng.uniform(10, 30)
    return _finish(base + v[..., None])


def plain_texture(rng, size=256):
    """Nearly solid surface: low grey noise and a faint large-scale variation."""
    box = (LIGHT, GREY, BEIGE, WOOD[2])[int(rng.integers(4))]
    v = rng.normal(0, rng.uniform(.5, 3), (size, size)) + (_smooth(rng, 3, size) - .5) * rng.uniform(0, 10)
    return _finish(_colour(rng, box) + v[..., None])


# procedural_v2 = the 8 'procedural' families (kinds 0-7, tiled as before) + these 7.
PROCEDURAL_V2 = (wood_texture, marble_texture, tile_texture, weave_texture, terrazzo_texture,
                 brushed_metal_texture, plain_texture)
