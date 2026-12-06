"""V2 traditional pipeline: colour quantisation + morphology + connected
components + geometric / relational features + normal prototype comparison.

This is a category-agnostic traditional method: it uses only classical digital
image processing (LAB colour space, K-means colour quantisation, morphology,
connected-component analysis, region attributes) and a normal template bank.
It complements the category-specific V1 A2 rule set and can run on every LOCO
category without hand-written product rules.
"""
import cv2
import numpy as np
from sklearn.cluster import KMeans

from .v2_components import _despeckle, _connected_components, component_attributes, describe
from .v2_model import CompositionModel


class ColorQuantizer:
    def fit(self, items, k=4, seed=42):
        pix = []
        for can, mask, _ in items:
            lab = cv2.cvtColor(can, cv2.COLOR_RGB2LAB).reshape(-1, 3)
            v = lab[mask.reshape(-1)]
            if len(v) > 3000:
                v = v[::max(1, len(v) // 3000)]
            pix.append(v)
        pix = np.concatenate(pix, 0).astype(np.float32)
        self.k = k
        self.model = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(pix)
        self.centers = self.model.cluster_centers_.astype(np.float32)
        return self

    def label_map(self, can, mask):
        lab = cv2.cvtColor(can, cv2.COLOR_RGB2LAB).astype(np.float32)
        d = ((lab[..., None, :] - self.centers[None, None]) ** 2).sum(-1)
        q = d.argmin(-1).astype(np.int16)
        q[~mask] = -1
        cleaned = np.full_like(q, -1)
        ker = np.ones((3, 3), np.uint8)
        for k in range(self.k):
            m = (q == k).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker, iterations=1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
            cleaned[(m > 0) & mask] = k
        holes = mask & (cleaned < 0)
        if holes.any() and (cleaned >= 0).any():
            from scipy import ndimage
            iy, ix = ndimage.distance_transform_edt(cleaned < 0, return_indices=True)[1]
            cleaned[holes] = cleaned[iy[holes], ix[holes]]
        cleaned[~mask] = -1
        cleaned = _despeckle(cleaned, mask, min_frac=0.005)
        return cleaned, _connected_components(cleaned, mask)


class TraditionalV2:
    def __init__(self, k=4, seed=42, n_proto=24):
        self.k = k
        self.seed = seed
        self.n_proto = n_proto
        self.names = None
        self.model = None

    def _descriptor(self, can, mask, meta):
        lm, comps = self.quantizer.label_map(can, mask)
        attrs = component_attributes(can, lm, comps, self.k)
        d, names, _ = describe(attrs, lm, meta, self.k)
        return d, names, lm, comps, attrs

    def fit(self, items):
        """items: list of (canonical_rgb, mask, meta)."""
        self.quantizer = ColorQuantizer().fit(items, self.k, self.seed)
        self.template = np.median(np.stack([c.astype(np.float32) for c, _, _ in items]), 0)
        descs, names = [], None
        for can, mask, meta in items:
            d, names, _, _, _ = self._descriptor(can, mask, meta)
            descs.append(d)
        self.names = names
        self.model = CompositionModel(self.n_proto, self.seed, self.k).fit(descs, names)
        return self

    def predict(self, can, mask, meta):
        d, names, lm, comps, attrs = self._descriptor(can, mask, meta)
        s = self.model.score(d)
        template_map = np.abs(can.astype(np.float32) - self.template).mean(2) / 255.0
        t0 = float(np.sort(template_map.ravel())[-max(1, template_map.size // 100):].mean())
        heats, label_scores = {}, {}
        for key in ('c0', 'c1', 'c2'):
            heats[key], label_scores[key] = self.model.component_heat(
                lm, comps, s[key + '_contrib'], self.k)
        return dict(scores=dict(T0=t0, T1=s['c0'], T2=s['c2']),
                    heats=dict(T0=template_map, T1=heats['c0'], T2=heats['c2']),
                    label_map=lm, components=comps, attributes=attrs,
                    component_score=label_scores['c2'],
                    explanation=self.model.explain(d, score_key='c2')), d
