"""Optional RGB-only image degradations for the strong-history comparison."""
import cv2
import numpy as np


def affine(image, scale, shift):
    height, width = image.shape[:2]
    matrix = np.array([[scale, 0, (1-scale)*width/2 + shift[0]*width],
                       [0, scale, (1-scale)*height/2 + shift[1]*height]], dtype=np.float32)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def protect_foreground(image):
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = max(2, min(height, width)//32)
    samples = np.concatenate((lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3),
                              lab[:, :border].reshape(-1, 3), lab[:, -border:].reshape(-1, 3)))
    palette = np.percentile(samples, [10, 30, 50, 70, 90], axis=0)
    distance = np.min(np.linalg.norm(lab[:, :, None] - palette[None, None], axis=-1), axis=-1)
    edges = cv2.Canny(image, 40, 100) > 0
    protected = (distance > 22) | edges
    protected = cv2.morphologyEx(protected.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    protected = cv2.dilate(protected, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(protected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(protected, contours, -1, 1, cv2.FILLED)
    return protected.astype(bool)


def rectangles(images, rng, config):
    height, width = images[0].shape[:2]
    protected = np.logical_or.reduce([protect_foreground(image) for image in images])
    if rng.random() >= config['p']:
        return [], dict(requested=False, applied=0, protected_fraction=float(protected.mean()))
    plans = []
    count = int(rng.integers(config['count'][0], config['count'][1] + 1))
    for _ in range(count):
        area = float(rng.uniform(*config['area'])) * height * width
        aspect = float(np.exp(rng.uniform(*np.log(config['aspect']))))
        box_width = min(width, max(1, round(np.sqrt(area*aspect))))
        box_height = min(height, max(1, round(np.sqrt(area/aspect))))
        for _ in range(64):
            left = int(rng.integers(width-box_width+1))
            top = int(rng.integers(height-box_height+1))
            if not protected[top:top+box_height, left:left+box_width].any():
                plans.append(dict(box=(left, top, box_width, box_height), mode=int(rng.integers(3)),
                    colour=rng.integers(0, 256, 3, dtype=np.uint8), seed=int(rng.integers(2**32))))
                break
    return plans, dict(requested=True, applied=len(plans), requested_count=count,
                       protected_fraction=float(protected.mean()))


def erase(image, plans):
    result = image.copy()
    for plan in plans:
        left, top, width, height = plan['box']
        patch = result[top:top+height, left:left+width]
        if plan['mode'] == 0:
            patch[:] = plan['colour']
        elif plan['mode'] == 1:
            small = cv2.resize(patch, (max(1, width//12), max(1, height//12)), interpolation=cv2.INTER_AREA)
            patch[:] = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
        else:
            patch[:] = np.random.default_rng(plan['seed']).integers(0, 256, patch.shape, dtype=np.uint8)
    return result


def extra_degrade(image, rng, config):
    result = image.copy()
    if rng.random() < config['gaussian_noise']['p']:
        result = np.clip(result.astype(np.float32) + rng.normal(0, rng.uniform(*config['gaussian_noise']['sigma']), result.shape), 0, 255).astype(np.uint8)
    if rng.random() < config['salt_pepper']['p']:
        mask = rng.random(result.shape[:2])
        amount = rng.uniform(*config['salt_pepper']['amount'])
        result[mask < amount/2] = 0
        result[(mask >= amount/2) & (mask < amount)] = 255
    blur_choice = rng.random()
    gaussian = config['gaussian_blur']
    motion = config['motion_blur']
    if gaussian['p'] + motion['p'] > 1:
        raise ValueError('Exclusive blur probabilities exceed one')
    if blur_choice < gaussian['p']:
        result = cv2.GaussianBlur(result, (gaussian['kernel'], gaussian['kernel']), float(rng.uniform(*gaussian['sigma'])))
    elif blur_choice < gaussian['p'] + motion['p']:
        from .augment import motion_kernel
        result = cv2.filter2D(result, -1, motion_kernel(int(rng.integers(motion['length'][0], motion['length'][1]+1)), float(rng.uniform(0, 180))),
                              borderType=cv2.BORDER_REFLECT_101)
    return result
