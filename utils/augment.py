"""
Endoscopy-plausible augmentation (H1).

Implemented directly on cv2/numpy rather than pulling in albumentations, so the
exact transform semantics are pinned in this repository and cannot drift with a
third-party release between now and camera-ready.

Permitted, because each produces a physically plausible colonoscopy frame:
  * flips and arbitrary rotation  -- endoscopic frames have no canonical up
  * shift / scale                 -- scope distance and framing vary
  * bounded elastic + grid warp   -- tissue deforms
  * photometric jitter, gamma     -- illumination and white balance vary
  * Gaussian noise, motion blur   -- sensor noise and scope motion
  * JPEG recompression            -- video/still encoding varies per centre

Deliberately excluded:
  * hue rotation beyond +-10 deg  -- pushes mucosa outside physiological colour
  * intensity inversion           -- no physical counterpart
  * Mixup / CutMix across cases   -- produces anatomically impossible frames
  * unconstrained cutout          -- can occlude the annotated polyp and would
                                     make the label wrong. The dropout here is
                                     MASK-AWARE: candidate patches overlapping
                                     the polyp are rejected.

Rotation and shift fill with black, matching the original RandomRotation(fill=0)
behaviour; endoscopic frames already carry black borders, so this is in-domain.
"""

import random

import cv2
import numpy as np

cv2.setNumThreads(0)  # dataloader workers already provide parallelism


def _affine(img, gt, angle, scale, dx, dy):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    m[0, 2] += dx * w
    m[1, 2] += dy * h
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    gt = cv2.warpAffine(gt, m, (w, h), flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, gt


def _elastic(img, gt, alpha, sigma):
    """Bounded elastic deformation; identical displacement field for both."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma) * alpha
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    mx = (xx + dx).astype(np.float32)
    my = (yy + dy).astype(np.float32)
    img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gt = cv2.remap(gt, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, gt


def _grid_distort(img, gt, num_steps=5, limit=0.25):
    """Piecewise grid warp; identical map for both."""
    h, w = img.shape[:2]

    def _axis(n, size):
        steps = 1 + np.random.uniform(-limit, limit, n + 1)
        edges = np.linspace(0, size, n + 1)
        warped = np.cumsum(np.diff(edges, prepend=0.0) * np.append(1.0, steps[1:]))
        warped = warped / warped[-1] * size
        return np.interp(np.arange(size), edges, warped).astype(np.float32)

    mx = np.tile(_axis(num_steps, w), (h, 1))
    my = np.tile(_axis(num_steps, h)[:, None], (1, w))
    img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gt = cv2.remap(gt, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, gt


def _photometric(img):
    """Brightness / contrast / saturation / bounded hue / gamma. Image only."""
    img = img.astype(np.float32)

    if random.random() < 0.8:
        img = img * random.uniform(0.75, 1.30)                       # brightness
    if random.random() < 0.8:
        mean = img.mean()
        img = (img - mean) * random.uniform(0.75, 1.30) + mean       # contrast
    img = np.clip(img, 0, 255)

    if random.random() < 0.7:
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        # hue is bounded to +-10 degrees (OpenCV hue is 0..179, so +-5 units)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-5, 5)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.75, 1.25), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    if random.random() < 0.3:
        g = random.uniform(0.75, 1.35)
        img = np.power(np.clip(img, 0, 255) / 255.0, g) * 255.0      # gamma

    return np.clip(img, 0, 255).astype(np.uint8)


def _sensor(img):
    """Noise / motion blur / JPEG recompression. Image only, at most one."""
    r = random.random()
    if r < 0.12:
        noise = np.random.normal(0, random.uniform(4, 14), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif r < 0.24:
        k = random.choice([3, 5, 7])
        kern = np.zeros((k, k), np.float32)
        if random.random() < 0.5:
            kern[k // 2, :] = 1.0 / k
        else:
            kern[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kern)
    elif r < 0.36:
        q = random.randint(40, 90)
        ok, enc = cv2.imencode('.jpg', img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    return np.ascontiguousarray(img)


def _mask_aware_dropout(img, gt, max_holes=6, max_frac=0.10, tries=12):
    """
    Occlusion that never covers annotated polyp tissue.

    A candidate patch is kept only if it has zero overlap with the mask, so the
    label stays correct by construction. This is why unconstrained cutout is
    excluded: it silently corrupts supervision on exactly the small polyps the
    unseen sets are hardest on.
    """
    h, w = img.shape[:2]
    fg = gt > 127
    for _ in range(random.randint(1, max_holes)):
        for _ in range(tries):
            ph = random.randint(8, max(9, int(h * max_frac)))
            pw = random.randint(8, max(9, int(w * max_frac)))
            y = random.randint(0, h - ph)
            x = random.randint(0, w - pw)
            if not fg[y:y + ph, x:x + pw].any():
                img[y:y + ph, x:x + pw] = 0
                break
    return img


def _specular(img, n_max=6):
    """
    Synthetic specular highlights (data-centric). Colonoscopy frames carry
    small saturated reflections from the light source on wet mucosa and on polyp
    surfaces; they are a known source of false positives. Each highlight is a
    small blurred ellipse blended towards white. Image only: highlights do not
    change what is polyp, so the mask is untouched.
    """
    h, w = img.shape[:2]
    # highlights only on tissue, never on the black frame border
    tissue = cv2.erode((img.max(2) > 40).astype(np.uint8), np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero(tissue)
    if len(ys) == 0:
        return img
    layer = np.zeros((h, w), np.float32)
    for _ in range(random.randint(1, n_max)):
        j = random.randrange(len(ys))
        cx, cy = int(xs[j]), int(ys[j])
        ax = random.randint(2, max(3, int(0.03 * w)))
        ay = random.randint(1, max(2, int(0.6 * ax)))
        cv2.ellipse(layer, (cx, cy), (ax, ay), random.uniform(0, 180), 0, 360, 1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), random.uniform(0.8, 2.0)) * tissue
    a = np.clip(layer * random.uniform(0.7, 1.0), 0, 1)[..., None]
    out = img.astype(np.float32) * (1 - a) + 255.0 * a
    return np.clip(out, 0, 255).astype(np.uint8)


class DomainAugment:
    """
    Geometric + photometric pipeline. Returns uint8 RGB image and uint8 mask.

    Data-centric options:
      zoomout_p  probability of a zoom-out affine (scale 0.60-0.85 instead of
                 0.85-1.20): the scope seen from farther away, which turns the
                 training set's mostly large polyps (median 9.6 % of the image,
                 5 % under 2 %) into the small ones that dominate ETIS (51 %
                 under 2 %) and ColonDB (26 %). The black fill matches the
                 black border of endoscopy frames.
      spec_p     probability of synthetic specular highlights (see _specular).
    """

    def __init__(self, trainsize, elastic_p=0.30, dropout_p=0.20, zoomout_p=0.0, spec_p=0.0):
        self.trainsize = trainsize
        self.elastic_p = elastic_p
        self.dropout_p = dropout_p
        self.zoomout_p = zoomout_p
        self.spec_p = spec_p

    def __call__(self, image_pil, gt_pil):
        img = np.asarray(image_pil.convert('RGB'), dtype=np.uint8).copy()
        gt = np.asarray(gt_pil.convert('L'), dtype=np.uint8).copy()

        # --- geometric: identical parameters applied to image and mask --------
        img, gt = _affine(
            img, gt,
            angle=random.uniform(-180.0, 180.0),
            scale=(random.uniform(0.60, 0.85) if random.random() < self.zoomout_p
                   else random.uniform(0.85, 1.20)),
            dx=random.uniform(-0.08, 0.08),
            dy=random.uniform(-0.08, 0.08))

        if random.random() < 0.5:
            img, gt = img[::-1].copy(), gt[::-1].copy()
        if random.random() < 0.5:
            img, gt = img[:, ::-1].copy(), gt[:, ::-1].copy()

        r = random.random()
        if r < self.elastic_p * 0.5:
            img, gt = _elastic(img, gt, alpha=float(min(img.shape[:2])) * 0.05, sigma=12.0)
        elif r < self.elastic_p:
            img, gt = _grid_distort(img, gt)

        # --- resize once, jointly --------------------------------------------
        size = (self.trainsize, self.trainsize)
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, size, interpolation=cv2.INTER_LINEAR)

        # --- photometric / sensor: image only ---------------------------------
        if random.random() < self.spec_p:
            img = _specular(img)
        img = _photometric(img)
        img = _sensor(img)

        if random.random() < self.dropout_p:
            img = _mask_aware_dropout(img, gt)

        return img, gt
