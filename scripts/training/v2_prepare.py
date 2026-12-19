"""Extract and cache V2 representations for one LOCO category.

Per image we cache: canonical-frame DINOv2 features, raw-frame DINOv2 and
ResNet18 features (for the V1 baselines), the foreground mask and the
canonicalisation record.  The canonical RGB is not cached; it is cheap to
recompute deterministically.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from src.common import ROOT, save_json, seed_all
from src.deep import Extractor
from src.v2_components import canonicalize, foreground_mask, working_image
from src.v2_data import SPLITS, category_dir, files, read_rgb

CONFIG = dict(working=[448, 224], extractor='dinov2-small', raw='resnet18-layer23',
              precision='float16->float32', version='v2.0')


def out_dir(cat, split):
    return ROOT / 'outputs/v2' / cat / 'features' / split


def extract_one(ex, rx, rgb):
    img = working_image(rgb)
    mask, info = foreground_mask(img)
    can, mcan, meta = canonicalize(img, mask)
    dino_can = ex(can).astype(np.float16)
    dino_raw = ex(rgb).astype(np.float16)
    resnet_raw = rx(rgb).astype(np.float16)
    return dict(dino_can=dino_can, dino_raw=dino_raw, resnet_raw=resnet_raw,
                can=can, mask=mcan.astype(np.uint8), meta=json.dumps(meta),
                info=json.dumps(info))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--splits', nargs='*', default=list(SPLITS))
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    seed_all(42)
    cat = a.category
    ex, rx = Extractor('dino'), Extractor('resnet')
    total, done, skipped = 0, 0, 0
    start = time.perf_counter()
    for split in a.splits:
        paths = files(cat, split)
        if a.limit:
            paths = paths[:a.limit]
        total += len(paths)
        d = out_dir(cat, split)
        d.mkdir(parents=True, exist_ok=True)
        meta_path = d / '_manifest.json'
        save_json(meta_path, dict(config=CONFIG, split=split, count=len(paths),
                                  files=[x.name for x in paths]))
        for i, path in enumerate(paths):
            dest = d / (path.stem + '.npz')
            if dest.exists():
                # cheap validity check: expected keys and non-empty arrays
                try:
                    with np.load(dest) as z:
                        if z['dino_can'].shape == (16, 32, 384):
                            skipped += 1
                            continue
                except Exception:
                    pass
            rec = extract_one(ex, rx, read_rgb(path))
            np.savez(dest, **rec)
            done += 1
            if done % 25 == 0:
                el = time.perf_counter() - start
                print(f'{cat}/{split} {i + 1}/{len(paths)} new={done} skip={skipped} '
                      f'{el:.0f}s', flush=True)
    save_json(ROOT / 'outputs/logs' / f'v2_prepare_{cat}.json',
              dict(category=cat, total=total, new=done, skipped=skipped,
                   seconds=time.perf_counter() - start, config=CONFIG))
    print(f'{cat}: total {total}, new {done}, skipped {skipped}, '
          f'{time.perf_counter() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
