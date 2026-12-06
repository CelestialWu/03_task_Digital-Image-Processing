"""V2 deep method: DINOv2 composition map + component attributes + relations."""
import numpy as np

from .v2_components import Segmenter, component_attributes, describe
from .v2_model import CompositionModel


class DeepV2:
    def __init__(self, k=8, seed=42, n_proto=24, n_superpixels=160):
        self.k = k
        self.seed = seed
        self.n_proto = n_proto
        self.n_superpixels = n_superpixels
        self.segmenter = Segmenter(k, seed, n_superpixels)
        self.model = None

    def _representation(self, feature, can, mask, meta):
        lm, comps, seg = self.segmenter.segment(can, mask, feature, self.n_superpixels)
        attrs = component_attributes(can, lm, comps, self.k)
        d, names, _ = describe(attrs, lm, meta, self.k)
        return d, names, lm, comps, attrs

    def fit(self, features, items, normal_paths=None):
        """features: list of 16x32xD arrays; items: list of (can, mask, meta)."""
        self.segmenter.fit(features)
        descs, names = [], None
        for f, (can, mask, meta) in zip(features, items):
            d, names, _, _, _ = self._representation(f, can, mask, meta)
            descs.append(d)
        self.names = names
        self.model = CompositionModel(self.n_proto, self.seed, self.k).fit(descs, names, normal_paths)
        return self

    def predict(self, feature, can, mask, meta):
        d, names, lm, comps, attrs = self._representation(feature, can, mask, meta)
        s = self.model.score(d)
        heats, label_scores = {}, {}
        for key in ('c0', 'c1', 'c2'):
            heats[key], label_scores[key] = self.model.component_heat(
                lm, comps, s[key + '_contrib'], self.k)
        return dict(scores=dict(C0=s['c0'], C1=s['c1'], C2=s['c2']),
                    heats=dict(C0=heats['c0'], C1=heats['c1'], C2=heats['c2']),
                    label_map=lm, components=comps, attributes=attrs,
                    component_score=label_scores['c2'],
                    explanation=self.model.explain(d, score_key='c2')), d
