"""Loading the Devanagari Handwritten Character Dataset (DHCD).

Expected folder layout (as downloaded from UCI / Kaggle):

    DevanagariHandwrittenCharacterDataset/
        Train/character_1_ka/*.png ... digit_9/*.png
        Test/ character_1_ka/*.png ... digit_9/*.png

The first call converts the PNGs into a compressed .npz cache so later runs load in seconds.
All images are returned as float32 arrays in [0, 1] with INK = 1 (bright) and background = 0.
"""
import os
import re
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import TensorDataset

# Devanagari glyph for each DHCD class number (character_1 ... character_36, digit_0 ... digit_9)
CONSONANTS = ['क', 'ख', 'ग', 'घ', 'ङ', 'च', 'छ', 'ज', 'झ', 'ञ', 'ट', 'ठ', 'ड', 'ढ', 'ण', 'त', 'थ', 'द',
              'ध', 'न', 'प', 'फ', 'ब', 'भ', 'म', 'य', 'र', 'ल', 'व', 'श', 'ष', 'स', 'ह', 'क्ष', 'त्र', 'ज्ञ']
DIGITS = ['०', '१', '२', '३', '४', '५', '६', '७', '८', '९']


def _sort_key(name):
    """character_N_* sorted by N first, then digit_N by N."""
    m = re.match(r'character_(\d+)', name)
    if m:
        return (0, int(m.group(1)))
    m = re.match(r'digit_(\d+)', name)
    if m:
        return (1, int(m.group(1)))
    return (2, name)


def glyph_for(folder_name):
    m = re.match(r'character_(\d+)', folder_name)
    if m and 1 <= int(m.group(1)) <= 36:
        return CONSONANTS[int(m.group(1)) - 1]
    m = re.match(r'digit_(\d+)', folder_name)
    if m and 0 <= int(m.group(1)) <= 9:
        return DIGITS[int(m.group(1))]
    return folder_name


def _load_split(split_dir, class_names):
    xs, ys = [], []
    for label, cname in enumerate(class_names):
        files = sorted(glob.glob(os.path.join(split_dir, cname, '*.png')))
        for f in files:
            img = Image.open(f).convert('L')
            if img.size != (32, 32):
                img = img.resize((32, 32), Image.BILINEAR)
            xs.append(np.asarray(img, dtype=np.uint8))
            ys.append(label)
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def load_dhcd(root, cache='data/dhcd_cache.npz'):
    """Return dict with x_train, y_train, x_test, y_test (float32 in [0,1], ink=1) and class info."""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out['class_names'] = list(out['class_names'])
        out['glyphs'] = list(out['glyphs'])
    else:
        train_dir, test_dir = os.path.join(root, 'Train'), os.path.join(root, 'Test')
        if not os.path.isdir(train_dir):
            raise FileNotFoundError(f'Could not find {train_dir}. Point --data_root at the folder that '
                                    f'contains Train/ and Test/.')
        class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))],
                             key=_sort_key)
        print(f'Reading PNGs for {len(class_names)} classes (first run only)...')
        x_tr, y_tr = _load_split(train_dir, class_names)
        x_te, y_te = _load_split(test_dir, class_names)
        out = dict(x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te,
                   class_names=class_names, glyphs=[glyph_for(c) for c in class_names])
        if cache:
            os.makedirs(os.path.dirname(cache) or '.', exist_ok=True)
            np.savez_compressed(cache, **{k: np.asarray(v) for k, v in out.items()})
            print(f'Cached dataset to {cache}')

    for k in ['x_train', 'x_test']:
        x = out[k].astype(np.float32) / 255.0
        if x.mean() > 0.5:          # make ink bright, background dark
            x = 1.0 - x
        out[k] = x
    out['num_classes'] = len(out['class_names'])
    return out


def to_tensor_dataset(x, y):
    return TensorDataset(torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y))


def low_resource_subset(x, y, per_class, seed=0):
    """Keep `per_class` random training images of every class (simulates a low-resource OCR setting)."""
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        cidx = np.where(y == c)[0]
        idx.extend(rng.choice(cidx, size=min(per_class, len(cidx)), replace=False))
    idx = np.array(sorted(idx))
    return x[idx], y[idx]
