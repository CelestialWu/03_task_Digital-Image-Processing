"""Category-aware dataset access for MVTec LOCO AD (V2).

Keeps the V1 splicing-only helpers untouched; V2 works on several categories.
"""
from pathlib import Path
import numpy as np
from PIL import Image

from .common import ROOT

CATEGORIES = {
    'splicing_connectors': '接线连接器',
    'screw_bag': '螺丝袋',
    'breakfast_box': '早餐盒',
    'juice_bottle': '果汁瓶',
}
SPLITS = {
    'train': 'train/good',
    'validation': 'validation/good',
    'test_good': 'test/good',
    'logical': 'test/logical_anomalies',
    'structural': 'test/structural_anomalies',
}
TESTS = ('test_good', 'logical', 'structural')


def category_dir(category):
    return ROOT / 'data/raw' / category


def files(category, split):
    return sorted((category_dir(category) / SPLITS[split]).glob('*.png'))


def all_test_files(category):
    out = []
    for split in TESTS:
        out.extend(files(category, split))
    return out


def label_of(path):
    return Path(path).parent.name


def masks_for(category, path):
    """Return every original ground-truth region mask for an anomalous image."""
    path = Path(path)
    if path.parent.name == 'good':
        return []
    kind = path.parent.name
    d = category_dir(category) / 'ground_truth' / kind / path.stem
    return sorted(d.glob('*.png')) if d.exists() else []


def read_rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert('RGB')
        if size:
            im = im.resize(size, Image.Resampling.BILINEAR)
        return np.array(im)


def read_mask(path, size=None):
    with Image.open(path) as im:
        m = np.array(im.convert('L'))
    if size:
        import cv2
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    return m


def audit_category(category):
    """Counts and basic integrity checks used before any modelling."""
    out = {}
    for split in SPLITS:
        out[split] = len(files(category, split))
    bad = []
    for split in ('logical', 'structural'):
        for p in files(category, split):
            ms = masks_for(category, p)
            if not ms:
                bad.append(str(p.relative_to(ROOT)))
    out['missing_masks'] = bad
    return out
