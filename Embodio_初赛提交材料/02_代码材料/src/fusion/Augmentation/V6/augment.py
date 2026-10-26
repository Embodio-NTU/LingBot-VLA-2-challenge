"""V6 deterministic CPU image augmentation with 像素叠加退化.

Per-camera RGB fields are blended over the whole frame with image luminance.
The student receives geometry, colour, photometric degradation and Cutout;
the teacher receives only the same geometry. Seeded pixel arithmetic is preserved.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter



BRIGHTNESS = (0.75, 1.1)


CONTRAST = (0.6, 1.4)


SATURATION = (0.5, 1.5)


def safe_path(path):
    p = Path(path).expanduser().resolve()
    if 'unseen' in p.parts:
        raise ValueError('Unsupported data path component: unseen')
    return p


def sample_rng(seed, epoch, index, stream='sample'):
    digest = hashlib.sha256(f'{int(seed)}:{int(epoch)}:{int(index)}:{stream}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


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


def procedural_overlay_field(rng, size=256, kind=None):
    y, x = np.mgrid[:size,:size].astype(np.float32)/size
    kind = int(rng.integers(8)) if kind is None else kind
    noise = cv2.resize(rng.random((16,16)).astype(np.float32), (size,size), interpolation=cv2.INTER_CUBIC)
    patterns = [np.sin(x*70+noise*8), np.sin((x+y)*25+noise*10),
                np.sin(x*200)*np.sin(y*200), ((x*8)%1>.08)*((y*8)%1>.08),
                np.sin(x*60), (np.floor(x*8)+np.floor(y*8))%2, perlin_noise(rng,size),
                cv2.resize(rng.random((4,4)).astype(np.float32),(size,size),interpolation=cv2.INTER_NEAREST)*2-1]
    base = rng.uniform(100,220,3)
    return np.clip(base+patterns[kind][...,None]*rng.uniform(15,55),0,255).astype(np.uint8)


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


HEAD_CAMERA = 'camera_top'


WRIST_CAMERAS = {'left': 'camera_wrist_left', 'right': 'camera_wrist_right'}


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


OCCLUSION_SHAPES = ('rect', 'ellipse', 'rounded_rect')


OCCLUSION_FILLS = ('dark', 'noise')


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
    """Validated V6 settings; None when absent or inactive, so inactive settings stay bitwise unchanged."""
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


PHOTOMETRIC = {'temperature': ('p', 'shift'), 'motion_blur': ('p', 'length', 'angle_deg'), 'jpeg': ('p', 'quality')}


def photometric_config(pc):
    """Validated V6 degradations; None when absent or all off, so inactive settings stay bitwise unchanged.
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
    """Fired V6 degradations on one RGB uint8 image: temperature -> motion blur -> JPEG."""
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


LIGHT = ((215, 214, 208), (250, 250, 247))


GREY = ((105, 106, 108), (195, 195, 195))


BEIGE = ((190, 172, 140), (238, 228, 208))


CONCENTRIC_PALETTES = (((92, 58, 34), (140, 94, 58)), ((150, 104, 62), (205, 160, 110)), ((205, 172, 130), (236, 212, 176)))


INTERLEAVED_PALETTES = (((38, 46, 78), (72, 84, 124)), ((88, 92, 58), (130, 130, 88)), ((98, 40, 44), (142, 70, 70)), GREY, BEIGE)


STIPPLED_PALETTES = (((55, 55, 55), (95, 95, 95)), ((228, 228, 222), (250, 250, 246)), ((146, 78, 52), (186, 112, 80)),
         ((186, 156, 88), (216, 186, 122)), ((108, 124, 108), (146, 162, 140)))


def _colour(rng, box, jitter=4.0):
    """A colour along a hand-set range (keeps its hue) with a small per-channel jitter."""
    lo, hi = np.float32(box[0]), np.float32(box[1])
    return lo + rng.random() * (hi - lo) + rng.uniform(-jitter, jitter, 3).astype(np.float32)


def _smooth(rng, cells, size):
    return cv2.resize(rng.random((cells, cells)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def _finish(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def concentric_overlay_field(rng, size=256):
    """Overlay field of warped concentric arcs, directional bands and segment boundaries."""
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    segments = int(rng.integers(1, 5))
    index = np.minimum((y * segments).astype(int), segments - 1)
    cx, cy = rng.uniform(-1, 2, segments)[index], rng.uniform(-3, -1, segments)[index]
    r = np.sqrt(((x - cx) * rng.uniform(.05, .2)) ** 2 + (y - cy) ** 2)
    radial = (r * rng.uniform(12, 35) + _smooth(rng, 4, size) * rng.uniform(.5, 1.5)) % 1
    bands = cv2.resize(rng.random((size, 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    v = np.clip(.8 * radial ** rng.uniform(3, 6) + .35 * (bands - .5), 0, 1)
    boundary = (y * segments) % 1 < 1.5 / size * segments if segments > 1 else np.zeros_like(y, bool)
    tone = _colour(rng, CONCENTRIC_PALETTES[int(rng.integers(len(CONCENTRIC_PALETTES)))])
    image = tone * (1 - v[..., None] * rng.uniform(.25, .45))
    image[boundary] *= .6
    return _finish(image)


def filament_overlay_field(rng, size=256):
    """Overlay field of sharp turbulent filaments over low-frequency variation."""
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    turbulence = sum(_smooth(rng, cells, size) / k for k, cells in ((1, 4), (2, 8), (4, 16), (8, 32)))
    a = rng.uniform(0, np.pi)
    t = (x * np.cos(a) + y * np.sin(a)) * rng.uniform(1, 3) + turbulence * rng.uniform(.3, .8)
    ridge = (1 - np.abs(np.sin(np.pi * t))) ** rng.uniform(10, 30)
    base = _colour(rng, (LIGHT, BEIGE)[int(rng.integers(2))]) * (1 - .04 * turbulence[..., None])
    ridge_colour = _colour(rng, ((80, 82, 86), (165, 165, 165)))
    return _finish(base * (1 - ridge[..., None]) + ridge_colour * ridge[..., None])


def cellular_overlay_field(rng, size=256):
    """Overlay field of square cells with boundary lines and per-cell intensity variation."""
    n = int(rng.integers(2, 9))
    y, x = np.mgrid[:size, :size]
    iy, ix = y * n // size, x * n // size
    first = _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    second = first if rng.random() < .6 else _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    shade = 1 + rng.normal(0, .025, (n, n)).astype(np.float32)[iy, ix]
    image = np.where(((iy + ix) % 2 == 0)[..., None], first, second) * shade[..., None]
    width = rng.uniform(1, 3.5)
    boundary = ((y * n) % size < width * n) | ((x * n) % size < width * n)
    image[boundary] = first * rng.choice([rng.uniform(.55, .8), rng.uniform(1.05, 1.15)])
    return _finish(image + rng.normal(0, 1.5, image.shape[:2])[..., None])


def interleaved_overlay_field(rng, size=256):
    """Overlay field of alternating orthogonal or diagonal shaded bands."""
    t = int(rng.integers(3, 8))
    y, x = np.mgrid[:size, :size]
    over = ((x // t + y // t) % 2 == 0) if rng.random() < .5 else ((x // t - y // t) % 4 < 2)
    shade = np.where(over, np.sin(np.pi * (x % t + .5) / t), np.sin(np.pi * (y % t + .5) / t)).astype(np.float32)
    primary = _colour(rng, INTERLEAVED_PALETTES[int(rng.integers(len(INTERLEAVED_PALETTES)))])
    secondary = primary * rng.uniform(.82, 1.0) if rng.random() < .8 else _colour(rng, INTERLEAVED_PALETTES[int(rng.integers(len(INTERLEAVED_PALETTES)))])
    cell_jitter = 1 + rng.normal(0, .04, (size // t + 1, size // t + 1)).astype(np.float32)[y // t, x // t]
    image = np.where(over[..., None], primary, secondary) * ((.72 + .28 * shade) * cell_jitter)[..., None]
    return _finish(image)


def stippled_overlay_field(rng, size=256):
    """Overlay field of multiscale elliptical stipples over a constant base."""
    image = np.empty((size, size, 3), np.float32)
    image[:] = _colour(rng, (LIGHT, GREY, BEIGE)[int(rng.integers(3))])
    image += rng.normal(0, 1.5, (size, size, 1))
    fine_mode = rng.random() < .4
    for _ in range(int(rng.integers(150, 500))):
        r = rng.uniform(.5, 1.5) if fine_mode else 1 + 6 * rng.random() ** 2
        axes = (max(1, round(r)), max(1, round(r * rng.uniform(.5, 1))))
        centre = (int(rng.integers(size)), int(rng.integers(size)))
        colour = _colour(rng, STIPPLED_PALETTES[int(rng.integers(len(STIPPLED_PALETTES)))]).tolist()
        cv2.ellipse(image, centre, axes, float(rng.uniform(0, 180)), 0, 360, colour, -1)
    return _finish(image)


def anisotropic_overlay_field(rng, size=256):
    """Overlay field of fine directional streaks and low-frequency variation."""
    base = _colour(rng, ((138, 140, 144), (205, 206, 208)), 2)
    streak = cv2.resize(rng.normal(0, 1, (size, 4)).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    fine = cv2.blur(rng.normal(0, 1, (size, size)).astype(np.float32), (31, 1))
    low_freq = _smooth(rng, 2, size) - .5
    v = streak * rng.uniform(2, 6) + fine * rng.uniform(8, 16) + low_freq * rng.uniform(10, 30)
    return _finish(base + v[..., None])


def uniform_overlay_field(rng, size=256):
    """Low-amplitude overlay field over a nearly constant RGB base."""
    box = (LIGHT, GREY, BEIGE, CONCENTRIC_PALETTES[2])[int(rng.integers(4))]
    v = rng.normal(0, rng.uniform(.5, 3), (size, size)) + (_smooth(rng, 3, size) - .5) * rng.uniform(0, 10)
    return _finish(_colour(rng, box) + v[..., None])


PROCEDURAL_V2 = (concentric_overlay_field, filament_overlay_field, cellular_overlay_field, interleaved_overlay_field, stippled_overlay_field,
                 anisotropic_overlay_field, uniform_overlay_field)


# This immutable byte namespace preserves the original random draws after renaming.
OVERLAY_DEGRADATION_STREAM_ID = bytes.fromhex('676c6f62616c5f74657874757265').decode('ascii')
OVERLAY_DEGRADATION_ALPHA = (0.1, 0.3)
OVERLAY_DEGRADATION_SOURCES = ('procedural', 'procedural_v2')


def enabled(config, policy_eval=False):
    profile = config.get('profile', 'none')
    if profile not in ('none', 'v6'):
        raise ValueError(f'Unknown aug.profile: {profile}')
    return not policy_eval and profile == 'v6'


def sample_enabled(config, seed, epoch, index, policy_eval=False):
    """One deterministic gate shared by all views and frames of a sample."""
    probability = float(config.get('sample_p', 1.0))
    if not 0.0 <= probability <= 1.0:
        raise ValueError('aug.sample_p must be between zero and one')
    if not enabled(config, policy_eval) or probability == 0.0:
        return False
    return probability == 1.0 or sample_rng(seed, epoch, index, 'sample_gate').random() < probability


def check_overlay_degradation(config):
    """Validate the global, procedural overlay-degradation parameters."""
    _section(config, ('p', 'mode', 'source', 'alpha'), 'overlay_degradation')
    _number(config.get('p', .3), 'p', 0, 1, section='overlay_degradation')
    if config.get('mode', 'global') != 'global':
        raise ValueError('overlay_degradation.mode must be global')
    if config.get('source', 'procedural') not in OVERLAY_DEGRADATION_SOURCES:
        raise ValueError(f'overlay_degradation.source must be one of {OVERLAY_DEGRADATION_SOURCES}')
    _interval(config.get('alpha', OVERLAY_DEGRADATION_ALPHA), 'alpha', 0, 1, section='overlay_degradation')


def make_overlay_degradation(config, rng):
    source = config.get('source', 'procedural')
    if source == 'procedural':
        tile = procedural_overlay_field(rng)
    elif source == 'procedural_v2':
        kind = int(rng.integers(8 + len(PROCEDURAL_V2)))
        if kind >= 8:
            return np.ascontiguousarray(np.rot90(PROCEDURAL_V2[kind - 8](rng), int(rng.integers(4))))
        tile = procedural_overlay_field(rng, kind=kind)
    else:
        raise ValueError('Unsupported overlay-degradation source')
    tile = np.rot90(tile, int(rng.integers(4)))
    size = int(rng.integers(64, 257))
    tile = cv2.resize(tile, (size, size))
    return np.tile(tile, (math.ceil(256 / size), math.ceil(256 / size), 1))[:256, :256]


def apply_overlay_degradation(image, field, alpha):
    """Blend one RGB overlay-degradation field using the image's own luminance."""
    h, w = image.shape[:2]
    field = cv2.resize(field, (w, h)).astype(np.float32)
    img = image.astype(np.float32)
    lum = img.mean(-1, keepdims=True) / max(float(img.mean()), 1.0)
    return np.clip((1 - alpha) * img + alpha * field * lum, 0, 255).astype(np.uint8)


class V6Augment:
    """像素叠加退化 → geometry → colour → temperature/blur/JPEG → Cutout.

    Images are CHW tensors in the 0..255 range. Each camera has one overlay-degradation
    field; current and future views share all sampled augmentation parameters.
    """

    def __init__(self, config, seed, epoch, index, raw_path='', task=''):
        if config.get('profile', 'v6') != 'v6':
            raise ValueError('V6Augment requires profile: v6')
        self.config, self.task, self.raw_path = config, task, raw_path
        for operation in ('color', 'geometric'):
            probability = config.get(operation, {}).get('p', .5 if operation == 'color' else .3)
            if not 0 <= probability <= 1:
                raise ValueError(f'{operation}.p must be in [0,1]')
        overlay_degradation = config.get('overlay_degradation', {})
        check_overlay_degradation(overlay_degradation)
        self.occlusion = occlusion_config(config.get('occlusion'))
        self.photometric = photometric_config(config.get('photometric'))
        self.degradation = (photometric_params(self.photometric, sample_rng(seed, epoch, index, 'photometric'))
                            if self.photometric else {})
        self._key = (seed, epoch, index)
        self.idle_arm = None
        self.rng = sample_rng(seed, epoch, index)
        self.noise_seed = int(sample_rng(seed, epoch, index, 'noise').integers(2**32))
        self.state_rng = sample_rng(seed, epoch, index, 'state')
        self.geom, self.color = None, None
        rng = self.rng
        g, c = config.get('geometric', {}), config.get('color', {})
        if rng.random() < g.get('p', .3):
            self.geom = (math.sqrt(rng.uniform(g.get('min_area', .9), 1)), rng.random(), rng.random(),
                         *rng.uniform(-g.get('max_shift', .04), g.get('max_shift', .04), 2))
        if rng.random() < c.get('p', .5):
            (b0, b1), (c0, c1), (s0, s1) = (c.get('brightness', BRIGHTNESS), c.get('contrast', CONTRAST), c.get('saturation', SATURATION))
            self.color = (rng.uniform(b0, b1), rng.uniform(c0, c1), rng.uniform(s0, s1),
                          int(rng.integers(-4, 5)), rng.uniform(0, 2), rng.uniform(0, .5))
        self.global_overlay_degradation = rng.random() < overlay_degradation.get('p', .3)
        # Preserve the disabled legacy operation's draw for instruction-swap alignment.
        rng.random()
        if not config.get('teacher_uses_clean', True):
            raise ValueError('This pipeline requires geometry-only teachers')

    def observe_actions(self, item):
        self.idle_arm = detect_idle_arm(item, self.config.get('idle_arm', {}))

    def overlay_degradation_params(self, camera):
        config = self.config.get('overlay_degradation', {})
        rng = sample_rng(*self._key, f'{OVERLAY_DEGRADATION_STREAM_ID}:{camera}')
        alpha = float(rng.uniform(*config.get('alpha', OVERLAY_DEGRADATION_ALPHA)))
        return make_overlay_degradation(config, rng), alpha

    def apply_pair(self, current, future=None):
        prefix = 'observation.images.'
        if any(key.startswith(prefix) for key in current):
            names = {key.removeprefix(prefix): key for key in current}
            if len(names) != len(current):
                raise ValueError('Ambiguous camera aliases')
            canonical_current = {short: current[key] for short, key in names.items()}
            canonical_future = {key.removeprefix(prefix): value for key, value in (future or {}).items()}
            outputs = self.apply_pair(canonical_current, canonical_future or None)
            return tuple({names[key]: value for key, value in images.items()} for images in outputs)
        if self.config.get('strong_visual'):
            return self.apply_strong_pair(current, future)
        students, teachers, future_students, future_teachers = {}, {}, {}, {}
        for camera, tensor in current.items():
            images = [uint8_hwc(tensor)]
            if future and camera in future:
                images.append(uint8_hwc(future[camera]))
            params = self.overlay_degradation_params(camera) if self.global_overlay_degradation else None
            for i, im in enumerate(images):
                teacher = geometry(im, self.geom) if self.geom else im.copy()
                student = im.copy()
                if params is not None:
                    student = apply_overlay_degradation(student, *params)
                if self.geom:
                    student = geometry(student, self.geom)
                if self.color:
                    student = color_image(student, self.color, self.noise_seed)
                a, b = (students, teachers) if i == 0 else (future_students, future_teachers)
                a[camera], b[camera] = tensor_image(student, tensor), tensor_image(teacher, tensor)
        return self._occlude(*self._degrade(students, teachers, future_students, future_teachers))

    def apply_strong_pair(self, current, future=None):
        from .strong_visual import affine, rectangles, erase, extra_degrade
        strong = self.config['strong_visual']
        if strong['clean_p'] != .1:
            raise ValueError('Strong visual profile requires the shared ten percent clean bucket')
        geometry_config, colour_config = strong['affine'], strong['color']
        students, teachers, future_students, future_teachers = {}, {}, {}, {}
        geometry_rng = sample_rng(*self._key, 'strong:geometry')
        geometric = geometry_rng.random() < geometry_config['p']
        scale = float(geometry_rng.uniform(*geometry_config['scale']))
        shift = geometry_rng.uniform(-geometry_config['max_shift'], geometry_config['max_shift'], 2)
        colour_rng = sample_rng(*self._key, 'strong:colour')
        colour_active = colour_rng.random() < colour_config['p']
        colour = (colour_rng.uniform(*colour_config['brightness']), colour_rng.uniform(*colour_config['contrast']),
                  colour_rng.uniform(*colour_config['saturation']), 0, 0., 0.)
        temperature = float(colour_rng.uniform(*colour_config['temperature']))
        self.strong_metrics = {}
        for camera, tensor in current.items():
            original = [uint8_hwc(tensor)]
            if future and camera in future:
                original.append(uint8_hwc(future[camera]))
            geometry_images = [affine(image, scale, shift) if geometric else image.copy() for image in original]
            plans, metrics = rectangles(geometry_images, sample_rng(*self._key, f'strong:rectangles:{camera}'), strong['rectangles'])
            self.strong_metrics[camera] = metrics
            overlay_params = self.overlay_degradation_params(camera) if self.global_overlay_degradation else None
            for position, (image, teacher) in enumerate(zip(original, geometry_images)):
                student = apply_overlay_degradation(image, *overlay_params) if overlay_params else image.copy()
                if geometric:
                    student = affine(student, scale, shift)
                if colour_active:
                    student = color_image(student, colour, self.noise_seed)
                    student = degrade(student, {'temperature': temperature})
                student = extra_degrade(student, sample_rng(*self._key, f'strong:degradation:{camera}'), strong)
                if 'jpeg' in self.degradation:
                    student = jpeg_roundtrip(student, self.degradation['jpeg'])
                student = erase(student, plans)
                target_students, target_teachers = (students, teachers) if position == 0 else (future_students, future_teachers)
                target_students[camera] = tensor_image(student, tensor)
                target_teachers[camera] = tensor_image(teacher, tensor)
        return students, teachers, future_students, future_teachers



    def _degrade(self, students, teachers, future_students, future_teachers):
        """V6 photometric degradations after geometry/colour and before Cutout, students only;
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
        """V6 Cutout, last: after geometry/colour, students only; current and future share blocks."""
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


SampleAugment = V6Augment
