"""Measurable writing-style attributes (DHCD has no style labels, so we measure them).

  thickness  : ink area / skeleton length        (average stroke width in pixels)
  slant      : shear angle from 2nd-order moments (degrees, + = leaning right)
  size       : bounding-box area / image area
  width_ratio: bounding-box width / height

Attributes are also 'class-residualised' (z-scored within each character class) so that we
measure STYLE variation, not differences between characters.
"""
import numpy as np
from skimage.morphology import skeletonize

ATTRIBUTE_NAMES = ['thickness', 'slant', 'size', 'width_ratio']


def measure_one(img, thr=0.5):
    mask = img > thr
    area = mask.sum()
    if area < 5:
        return np.array([0.0, 0.0, 0.0, 1.0])
    skel = skeletonize(mask).sum()
    thickness = area / max(skel, 1)

    ys, xs = np.nonzero(mask)
    xc, yc = xs.mean(), ys.mean()
    mu11 = ((xs - xc) * (ys - yc)).sum()
    mu02 = ((ys - yc) ** 2).sum()
    # image rows grow downward, so a right-leaning stroke has negative mu11
    slant = np.degrees(np.arctan2(-mu11, mu02))

    h = ys.max() - ys.min() + 1
    w = xs.max() - xs.min() + 1
    size = (h * w) / img.size
    width_ratio = w / h
    return np.array([thickness, slant, size, width_ratio], dtype=np.float64)


def measure_batch(x):
    """x: (N, 32, 32) or (N, 1, 32, 32) array in [0,1] with ink = 1."""
    x = np.asarray(x)
    if x.ndim == 4:
        x = x[:, 0]
    return np.stack([measure_one(im) for im in x])


def residualise(attrs, labels):
    """z-score each attribute within each class -> pure style variation."""
    out = np.zeros_like(attrs, dtype=np.float64)
    for c in np.unique(labels):
        idx = labels == c
        a = attrs[idx]
        out[idx] = (a - a.mean(0)) / (a.std(0) + 1e-8)
    return out
