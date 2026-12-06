"""V2 normal model over component descriptors and explicit relations.

Scores are distances to the normal training descriptor bank (k-nearest
neighbours in standardised descriptor space), which preserves the multimodal
normality (e.g. 2/3/5-lever connectors) better than a smoothed prototype.
Three nested representations are reported:
  * C0  position-invariant composition (area / count / colour / presence);
  * C1  C0 + spatial patch histogram (2x4 cells) + component geometry;
  * C2  C1 + explicit pairwise relations.
"""
import numpy as np


def _dim_masks(names):
    comp, geom, rel, glob = [], [], [], []
    for i, n in enumerate(names):
        if n.startswith(('area[', 'count[', 'color[', 'present[')):
            comp.append(i)
        elif n.startswith(('centroid[', 'spread[', 'part[')):
            geom.append(i)
        elif n.startswith('rel['):
            rel.append(i)
        else:
            glob.append(i)
    return dict(comp=np.array(comp), geom=np.array(geom), rel=np.array(rel), glob=np.array(glob))


class CompositionModel:
    def __init__(self, n_proto=24, seed=42, k=8, knn=5):
        self.n_proto = n_proto
        self.seed = seed
        self.k = k
        self.knn = knn

    def fit(self, descriptors, names, normal_paths=None):
        D = np.asarray(descriptors, np.float64)
        self.names = list(names)
        self.dims = _dim_masks(names)
        self.median = np.median(D, axis=0)
        q75, q25 = np.percentile(D, 75, axis=0), np.percentile(D, 25, axis=0)
        self.scale = np.maximum(q75 - q25, 1e-3)
        self.Z_train = self._z(D)
        self.normal_paths = list(normal_paths) if normal_paths is not None else None
        return self

    def _z(self, D):
        return np.clip((np.asarray(D, np.float64) - self.median) / self.scale, -12, 12)

    def _score(self, z, dims):
        if len(dims) == 0:
            return 0.0, 0, np.zeros_like(z)
        Z = self.Z_train[:, dims]
        d = np.linalg.norm(Z - z[dims], axis=1)
        k = min(self.knn, len(d))
        idx = np.argsort(d)[:k]
        return float(d[idx].mean()), int(idx[0]), np.abs(z - self.Z_train[int(idx[0])])

    def score(self, descriptor):
        z = self._z(descriptor)
        out = {}
        for key, dims in [('C0', np.r_[self.dims['comp'], self.dims['glob']]),
                          ('C1', np.r_[self.dims['comp'], self.dims['glob'], self.dims['geom']]),
                          ('C2', np.r_[self.dims['comp'], self.dims['glob'], self.dims['geom'], self.dims['rel']])]:
            s, idx, contrib = self._score(z, dims)
            out[key.lower()] = s
            out[key.lower() + '_ref'] = idx
            out[key.lower() + '_contrib'] = contrib
        out['z'] = z
        return out

    def explain(self, descriptor, top=8, score_key='c2'):
        z = self._z(descriptor)
        dims = {'c0': np.r_[self.dims['comp'], self.dims['glob']],
                'c1': np.r_[self.dims['comp'], self.dims['glob'], self.dims['geom']],
                'c2': np.r_[self.dims['comp'], self.dims['glob'], self.dims['geom'], self.dims['rel']]}[score_key]
        s, idx, contrib = self._score(z, dims)
        order = np.argsort(contrib[dims])[::-1][:top]
        items = []
        for j in order:
            i = int(dims[j])
            ref = self.Z_train[idx, i]
            items.append(dict(feature=self.names[i], value=float(z[i]),
                              reference=float(ref), deviation=float(contrib[i])))
        return dict(reference_index=idx,
                    reference_path=(self.normal_paths[idx] if self.normal_paths else None),
                    score=float(s), items=items)

    def component_heat(self, label_map, components, contributions, k=None, sigma=6):
        """Map per-dimension deviations onto component labels -> pixel heatmap."""
        import cv2
        k = k or self.k
        score = np.zeros(k, np.float64)
        wsum = np.zeros(k, np.float64)
        for i, name in enumerate(self.names):
            lab = None
            if name.startswith(('area[', 'count[', 'color[', 'present[',
                                'centroid[', 'spread[')):
                lab = int(name.split('[')[1].split(']')[0])
            elif name.startswith('part['):
                lab = int(name.split(',')[2].split(']')[0])
            elif name.startswith('rel['):
                parts = name.split('[')[1].split(']')[0].split(',')
                score[int(parts[0])] += contributions[i]
                score[int(parts[1])] += contributions[i]
                wsum[int(parts[0])] += 1
                wsum[int(parts[1])] += 1
            if lab is not None:
                score[lab] += contributions[i]
                wsum[lab] += 1
        score = score / np.maximum(wsum, 1)
        heat = np.zeros(label_map.shape, np.float32)
        for c in components:
            heat[label_map == c['label']] = score[c['label']]
        heat[label_map < 0] = 0
        return cv2.GaussianBlur(heat, (0, 0), sigma), score
