"""V2 unified pipeline: V2 traditional, V2 deep, V1-style raw deep baselines,
score calibration and fusion."""
import json
from pathlib import Path

import joblib
import numpy as np

from .common import ROOT
from .deep import DeepNormal, Extractor, coreset, nearest_map
from .v2_components import canonicalize, foreground_mask, working_image

V2_METHODS = ['T0', 'T1', 'T2', 'C0', 'C1', 'C2', 'F_mean', 'F_max', 'F_w30', 'F_w70',
              'F_all', 'F_deep']
V1_METHODS = ['B0', 'B1', 'B2', 'D0', 'D1', 'D2']


def robust_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(median=float(np.median(values)),
                scale=float(max(np.quantile(values, .75) - np.quantile(values, .25), 1e-6)))


class V1RawBaseline:
    """V1 deep scoring, parameterised by category (no traditional branch)."""

    def __init__(self, deep, resnet_memory):
        self.deep = deep
        self.resnet_memory = resnet_memory
        self.calibration = None

    def raw(self, dino_feature, resnet_feature):
        raw, dm, labels, evidence = self.deep.predict_raw(dino_feature)
        rm = nearest_map(resnet_feature, self.resnet_memory)
        rs = float(np.sort(rm.ravel())[-max(1, rm.size // 100):].mean())
        return dict(deep_raw=raw, deep_maps=dm, resnet_score=rs, resnet_map=rm,
                    labels=labels, deep_evidence=evidence)

    def calibrate(self, records):
        cal = dict(components={}, map_scales={}, thresholds={})
        for key in ['local', 'hist', 'relation']:
            cal['components'][key] = robust_stats([r['deep_raw'][key] for r in records])
            cal['map_scales'][key] = float(max(np.quantile(
                np.concatenate([r['deep_maps'][key].ravel() for r in records]), .99), 1e-6))
        self.calibration = cal
        finished = [self.finish(r) for r in records]
        for m in V1_METHODS:
            cal['thresholds'][m] = float(np.quantile([r['scores'][m] for r in finished], .95))
        return cal

    def finish(self, r):
        cal = self.calibration
        z = {k: (v - cal['components'][k]['median']) / cal['components'][k]['scale']
             for k, v in r['deep_raw'].items()}
        nm = {k: r['deep_maps'][k] / cal['map_scales'][k] for k in r['deep_maps']}
        scores = dict(B0=r['resnet_score'],
                      B1=(z['local'] + z['hist']) / 2,
                      B2=(z['local'] + z['relation']) / 2,
                      D0=z['local'], D1=z['hist'], D2=z['relation'])
        maps = dict(B0=r['resnet_map'],
                    B1=(nm['local'] + nm['hist']) / 2,
                    B2=(nm['local'] + nm['relation']) / 2,
                    D0=nm['local'], D1=nm['hist'], D2=nm['relation'])
        return dict(scores=scores, maps=maps)


class V2Pipeline:
    def __init__(self, category, seed=42, k=8, n_proto=24, n_superpixels=160,
                 load_models=True):
        self.category = category
        self.seed = seed
        self.k = k
        self.n_proto = n_proto
        self.n_superpixels = n_superpixels
        self.base = ROOT / 'outputs/v2' / category
        self.calibration = None
        self.extractors = {}
        if load_models:
            self.deep = joblib.load(self.base / 'checkpoints/deep.joblib')
            self.trad = joblib.load(self.base / 'checkpoints/traditional.joblib')
            v1_deep = joblib.load(self.base / 'checkpoints/v1_deep.joblib')
            v1_resnet = joblib.load(self.base / 'checkpoints/v1_resnet.joblib')
            self.base_v1 = V1RawBaseline(v1_deep, v1_resnet)

    # ---- feature extraction -------------------------------------------------
    def _extractor(self, kind):
        if kind not in self.extractors:
            self.extractors[kind] = Extractor(kind)
        return self.extractors[kind]

    def prepare(self, rgb):
        img = working_image(rgb)
        mask, info = foreground_mask(img)
        can, mcan, meta = canonicalize(img, mask)
        return dict(rgb=rgb, img=img, mask=mask, info=info, can=can,
                    mcan=mcan, meta=meta)

    def raw(self, rgb=None, prepared=None, fcan=None, fraw=None, rraw=None):
        p = prepared or self.prepare(rgb)
        fcan = fcan if fcan is not None else self._extractor('dino')(p['can']).astype(np.float16).astype(np.float32)
        fraw = fraw if fraw is not None else self._extractor('dino')(p['rgb']).astype(np.float16).astype(np.float32)
        rraw = rraw if rraw is not None else self._extractor('resnet')(p['rgb']).astype(np.float16).astype(np.float32)
        deep, ddesc = self.deep.predict(fcan, p['can'], p['mcan'], p['meta'])
        trad, tdesc = self.trad.predict(p['can'], p['mcan'], p['meta'])
        base = self.base_v1.raw(fraw, rraw)
        return dict(prepared=p, deep=deep, trad=trad, base=base,
                    descriptors=dict(deep=ddesc, traditional=tdesc))

    # ---- calibration / fusion ----------------------------------------------
    def load_calibration(self, cal):
        self.calibration = cal
        self.base_v1.calibration = cal.get('v1')

    def calibrate(self, records):
        cal = dict(branches={}, thresholds={}, pixel_thresholds={},
                   map_scales={}, v1=None, normal_count=len(records))
        for key, get in [('T2', lambda r: r['trad']['scores']['T2']),
                         ('C0', lambda r: r['deep']['scores']['C0'])]:
            cal['branches'][key] = robust_stats([get(r) for r in records])
        cal['v1'] = self.base_v1.calibrate([r['base'] for r in records])
        cal['thresholds'].update(cal['v1']['thresholds'])
        # map scales are needed by finish() to build the fusion maps
        for key, get in [('T2', lambda r: r['trad']['heats']['T2']),
                         ('C0', lambda r: r['deep']['heats']['C0'])]:
            cal['map_scales'][key] = float(max(np.quantile(
                np.concatenate([get(r).ravel() for r in records]), .99), 1e-6))
        self.calibration = cal
        finished = [self.finish(r, thresholds=False) for r in records]
        for m in V2_METHODS:
            cal['thresholds'][m] = float(np.quantile([r['scores'][m] for r in finished], .95))
        # pixel thresholds on each method's native map grid
        for m in ['T0', 'T1', 'T2', 'C0', 'C1', 'C2'] + V1_METHODS:
            cal['pixel_thresholds'][m] = float(np.quantile(
                np.concatenate([r['maps'][m].ravel() for r in finished]), .99))
        return cal

    def _z(self, r, key):
        c = self.calibration['branches'][key]
        value = r['trad']['scores']['T2'] if key == 'T2' else r['deep']['scores']['C0']
        return (value - c['median']) / c['scale']

    def finish(self, r, thresholds=True):
        zT = self._z(r, 'T2')
        zD = self._z(r, 'C0')
        scores = dict(T0=r['trad']['scores']['T0'], T1=r['trad']['scores']['T1'],
                      T2=r['trad']['scores']['T2'], C0=r['deep']['scores']['C0'],
                      C1=r['deep']['scores']['C1'], C2=r['deep']['scores']['C2'],
                      F_mean=(zT + zD) / 2, F_max=max(zT, zD),
                      F_w30=0.3 * zT + 0.7 * zD, F_w70=0.7 * zT + 0.3 * zD)
        base = self.base_v1.finish(r['base'])
        scores.update(base['scores'])
        scores['F_deep'] = (zD + scores['B2']) / 2
        scores['F_all'] = (zT + zD + scores['B2']) / 3
        maps = dict(T0=r['trad']['heats']['T0'], T1=r['trad']['heats']['T1'],
                    T2=r['trad']['heats']['T2'], C0=r['deep']['heats']['C0'],
                    C1=r['deep']['heats']['C1'], C2=r['deep']['heats']['C2'])
        maps.update(base['maps'])
        if self.calibration:
            a = maps['T2'] / self.calibration['map_scales']['T2']
            b = maps['C0'] / self.calibration['map_scales']['C0']
            maps['F_mean'] = (a + b) / 2
            maps['F_max'] = np.maximum(a, b)
        out = dict(scores=scores, maps=maps)
        if thresholds and self.calibration:
            out['decisions'] = {m: bool(scores[m] > self.calibration['thresholds'][m])
                                for m in V2_METHODS + V1_METHODS}
        return out
