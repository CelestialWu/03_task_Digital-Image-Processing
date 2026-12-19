"""Normal component memory with explicit unseen-label handling."""
import numpy as np


class ComponentMemory:
    def fit(self, train):
        t = np.asarray(train, dtype=np.float64).reshape(-1, 9, 384)
        self.references = []
        for label in range(8):
            x = t[:, label]
            norms = np.linalg.norm(x, axis=1)
            self.references.append(x[norms > 1e-8] / norms[norms > 1e-8, None])
        return self

    def score(self, pooled):
        q = np.asarray(pooled, dtype=np.float64).reshape(-1, 9, 384)
        if not np.isfinite(q).all():
            raise ValueError('nonfinite component features')
        distances = []
        unknown = np.zeros(len(q), dtype=int)
        for label, t in enumerate(self.references):
            x = q[:, label]
            norm = np.linalg.norm(x, axis=1)
            present = norm > 1e-8
            out = np.zeros(len(q))
            if len(t):
                similarity = x[present] / norm[present, None] @ t.T
                out[present] = np.clip(1 - similarity.max(1), 0, 2)
            else:
                out[present] = 1.0
                unknown += present
            distances.append(out)
        return np.max(distances, axis=0), unknown


def normal_scale(validation):
    q, median, h = np.percentile(validation, [25, 50, 75])
    return float(median), float(max(h - q, 1e-6))


def standardize(values, stats):
    return (np.asarray(values) - stats[0]) / stats[1]
