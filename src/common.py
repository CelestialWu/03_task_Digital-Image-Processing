from pathlib import Path
import hashlib, json, random
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/splicing_connectors'

def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    import cv2
    cv2.setNumThreads(1)

def files(split):
    return sorted((DATA / split).glob('*/*.png'))

def read_rgb(path, size=None):
    with Image.open(path) as im:
        im = im.convert('RGB')
        if size: im = im.resize(size, Image.Resampling.BILINEAR)
        return np.array(im)

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def relative(path): return Path(path).relative_to(ROOT).as_posix()
