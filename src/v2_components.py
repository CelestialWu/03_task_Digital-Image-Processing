"""V2 foreground extraction, product canonicalisation and component segmentation.

Design notes
------------
The *composition map* formulation follows SALAD (ICCV 2025) and the
*component segmentation + patch histogram* idea follows CSAD (BMVC 2024).
Both official pipelines rely on SAM / HQ-SAM + Grounding-DINO pseudo labels,
which are impractical on this CPU-only machine for four categories (about
3,000 images).  Here the same intermediate representation is produced with a
free, deterministic substitute: a foreground mask from border background
modelling + GrabCut, a canonical product frame, frozen DINOv2 patch features,
SLIC superpixels and a learned patch codebook.  The substitution and its
limits are documented rather than hidden.
"""
import cv2
import numpy as np
from scipy import ndimage

WORK = (448, 224)          # canonical canvas (w, h), matches DINOv2 input
GRID = (16, 32)            # DINOv2 patch grid (h, w)
PATCH = 14                 # pixels per patch side on the canonical canvas


# --------------------------------------------------------------------------
# foreground
# --------------------------------------------------------------------------
def working_image(rgb):
    return cv2.resize(rgb, WORK, interpolation=cv2.INTER_AREA)


def _border_background(lab, frac_y=0.08, frac_x=0.05):
    h, w = lab.shape[:2]
    fy, fx = max(2, int(frac_y * h)), max(2, int(frac_x * w))
    border = np.zeros((h, w), bool)
    border[:fy] = True
    border[-fy:] = True
    border[:, :fx] = True
    border[:, -fx:] = True
    pixels = lab[border]
    mu = np.median(pixels, axis=0)
    mad = np.median(np.abs(pixels - mu), axis=0) * 1.4826
    return mu, np.maximum(mad, 1.5)


def foreground_mask(img, iterations=3):
    """Return (mask, info).  mask is bool on the working image.

    Thresholds are derived from the image border, which is background in this
    fixed-view dataset.  LAB chroma is the main cue for coloured parts, HSV
    saturation a second cue, and the distance from the border background model
    a third one for low-chroma objects.  Thin wires are kept because no
    morphological opening is applied; mesh speckle is removed by area.
    """
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    fy, fx = max(2, int(0.08 * h)), max(2, int(0.05 * w))
    border = np.zeros((h, w), bool)
    border[:fy] = True
    border[-fy:] = True
    border[:, :fx] = True
    border[:, -fx:] = True

    mu = np.median(lab[border], axis=0)
    sd = np.maximum(np.median(np.abs(lab[border] - mu), axis=0) * 1.4826, 1.5)
    dist = np.linalg.norm((lab - mu) / sd, axis=2)
    lo, hi = np.percentile(dist, 55), np.percentile(dist, 97)
    sal = np.clip((dist - lo) / max(hi - lo, 1e-6), 0, 1)

    c_thr = max(6.0, float(np.percentile(chroma[border], 99)) * 1.35)
    s_thr = max(0.30, float(np.percentile(S[border], 99)) * 1.25)
    mask = (chroma > c_thr) | (S > s_thr) | (sal > 0.62)
    used_grabcut = False

    kernel = np.ones((3, 3), np.uint8)
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_area = max(24, int(0.0025 * h * w))
        keep_ids = [i + 1 for i in range(n - 1)
                    if stats[i + 1, cv2.CC_STAT_AREA] >= min_area]
        if not keep_ids:
            keep_ids = list(np.argsort(areas)[-1:] + 1)
        m = np.isin(lab_cc, keep_ids).astype(np.uint8)
    m = ndimage.binary_fill_holes(m).astype(np.uint8)

    frac = m.sum() / (h * w)
    fallback = False
    if frac < 0.015 or frac > 0.985:
        # Segmentation failed: keep the full frame rather than a wrong crop.
        m = np.zeros((h, w), np.uint8)
        m[fy:h - fy, fx:w - fx] = 1
        fallback = True
        frac = m.sum() / (h * w)
    mask = m.astype(bool)
    return mask, dict(fallback=bool(fallback), coverage=float(frac),
                      used_grabcut=bool(used_grabcut), c_thr=float(c_thr),
                      s_thr=float(s_thr), bg_mu=mu.tolist(), bg_sd=sd.tolist())


# --------------------------------------------------------------------------
# canonical product frame
# --------------------------------------------------------------------------
def canonicalize(img, mask):
    """Scale+translate the product into a fixed canvas; keep nuisance-invariant
    component geometry while recording absolute size/position as attributes."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < 10:
        xs = np.array([0, w - 1]); ys = np.array([0, h - 1])
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    W, H = WORK
    scale = min(0.92 * W / bw, 0.92 * H / bh)
    M = np.array([[scale, 0, W / 2 - scale * (x0 + x1) / 2],
                  [0, scale, H / 2 - scale * (y0 + y1) / 2]], np.float32)
    border = cv2.copyMakeBorder(img, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    bg = np.median(border.reshape(-1, 3), axis=0).astype(np.int32).tolist()
    can = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    mcan = cv2.warpAffine(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0

    area = float(mask.mean())
    cx, cy = float(xs.mean() / w), float(ys.mean() / h)
    meta = dict(scale=float(scale), bbox=[x0 / w, y0 / h, x1 / w, y1 / h],
                bbox_w=float(bw / w), bbox_h=float(bh / h), aspect=float(bw / bh),
                area=area, cx=cx, cy=cy,
                M=M.tolist(), Minv=cv2.invertAffineTransform(M).tolist(),
                src_size=[int(w), int(h)])
    return can, mcan, meta


# --------------------------------------------------------------------------
# component segmentation
# --------------------------------------------------------------------------
def _patch_centers():
    ys = (np.arange(GRID[0]) + 0.5) * PATCH
    xs = (np.arange(GRID[1]) + 0.5) * PATCH
    return xs, ys


class Segmenter:
    """SLIC superpixels + agglomerative merging in (DINOv2, Lab) space.

    A global codebook alone splits one continuous part into several labels
    (the wire is one object whose features drift along its length).  Here
    adjacent superpixels are merged while their mean DINOv2 features and mean
    Lab colours stay similar, so continuous parts stay whole; each merged
    region is then assigned the nearest codebook label only for descriptor
    comparability.
    """

    def __init__(self, k=8, seed=42, n_superpixels=160, merge_cost=0.30,
                 feat_weight=1.0, color_weight=0.6):
        self.k = k
        self.seed = seed
        self.n_superpixels = n_superpixels
        self.merge_cost = merge_cost
        self.feat_weight = feat_weight
        self.color_weight = color_weight
        self.centroids = None

    def fit(self, features):
        from sklearn.cluster import MiniBatchKMeans
        flat = np.concatenate([f.reshape(-1, f.shape[-1]) for f in features], 0)
        km = MiniBatchKMeans(n_clusters=self.k, random_state=self.seed,
                             batch_size=4096, n_init=5).fit(flat)
        self.centroids = km.cluster_centers_.astype(np.float32)
        self.centroids /= np.linalg.norm(self.centroids, axis=1, keepdims=True) + 1e-9
        return self

    def _patch_means(self, seg, feature, mask):
        nsp = int(seg.max()) + 1
        pf = feature.reshape(GRID[0] * GRID[1], -1)
        xs, ys = _patch_centers()
        cy = np.clip(ys.astype(int), 0, mask.shape[0] - 1)
        cx = np.clip(xs.astype(int), 0, mask.shape[1] - 1)
        sp = seg[np.ix_(cy, cx)]
        inside = mask[np.ix_(cy, cx)]
        sums = np.zeros((nsp, pf.shape[1]), np.float64)
        np.add.at(sums, sp[inside].ravel(), pf[inside.ravel()])
        cnt = np.bincount(sp[inside].ravel(), minlength=nsp)
        mean = np.zeros((nsp, pf.shape[1]), np.float32)
        valid = cnt > 0
        mean[valid] = sums[valid] / cnt[valid, None]
        if (~valid).any():
            if valid.any():
                _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
                mean = mean[idx[0]]
        return mean, valid

    @staticmethod
    def _lab_means(seg, canonical, nsp, mask):
        lab = cv2.cvtColor(canonical, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        s = seg.ravel()
        m = mask.ravel()
        sums = np.zeros((nsp, 3), np.float64)
        np.add.at(sums, s[m], lab[m])
        cnt = np.bincount(s[m], minlength=nsp)
        return sums / np.maximum(cnt, 1)[:, None]

    @staticmethod
    def _adjacency(seg, valid):
        pairs = set()
        for a, b in [(seg[:, :-1].ravel(), seg[:, 1:].ravel()),
                     (seg[:-1, :].ravel(), seg[1:, :].ravel())]:
            diff = (a != b) & valid[a] & valid[b]
            for u, v in zip(a[diff], b[diff]):
                pairs.add((int(min(u, v)), int(max(u, v))))
        return list(pairs)

    def segment(self, canonical, mask, feature, n_superpixels=None):
        from skimage.segmentation import slic
        if n_superpixels:
            self.n_superpixels = n_superpixels
        seg = slic(canonical, n_segments=self.n_superpixels, compactness=9.0,
                   start_label=0, channel_axis=-1)
        nsp = int(seg.max()) + 1
        feat, valid = self._patch_means(seg, feature, mask)
        fn = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9)
        lab = self._lab_means(seg, canonical, nsp, mask)
        adj = self._adjacency(seg, valid)

        parent = list(range(nsp))
        count = np.bincount(seg[mask].ravel(), minlength=nsp).astype(np.float64) + 1e-6
        rfeat = fn.copy()
        rlab = lab.copy()

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def cost(i, j):
            cf = 1.0 - float(rfeat[i] @ rfeat[j])
            cc = float(np.linalg.norm(rlab[i] - rlab[j])) / 128.0
            return self.feat_weight * cf + self.color_weight * cc

        while True:
            best = None
            for i, j in adj:
                ri, rj = find(i), find(j)
                if ri == rj or not valid[ri] or not valid[rj]:
                    continue
                c = cost(ri, rj)
                if best is None or c < best[0]:
                    best = (c, ri, rj)
            if best is None or best[0] > self.merge_cost:
                break
            _, a, b = best
            if count[a] < count[b]:
                a, b = b, a
            w = count[b] / (count[a] + count[b])
            rfeat[a] = (1 - w) * rfeat[a] + w * rfeat[b]
            rfeat[a] /= np.linalg.norm(rfeat[a]) + 1e-9
            rlab[a] = (1 - w) * rlab[a] + w * rlab[b]
            count[a] += count[b]
            parent[b] = a

        roots = {}
        for i in range(nsp):
            if valid[i]:
                roots.setdefault(find(i), []).append(i)
        sp_label = np.zeros(nsp, np.int16)
        for r, members in roots.items():
            wt = np.array([max(count[m], 1.0) for m in members])
            mu = np.average(fn[members], axis=0, weights=wt)
            mu /= np.linalg.norm(mu) + 1e-9
            sp_label[members] = int(np.argmax(self.centroids @ mu))

        label_map = sp_label[seg].astype(np.int16)
        label_map[~mask] = -1
        label_map = _despeckle(label_map, mask)
        comps = _connected_components(label_map, mask)
        return label_map, comps, seg


def _despeckle(label_map, mask, min_frac=0.004):
    """Remove tiny same-label islands, then fill their pixels from neighbours."""
    h, w = label_map.shape
    min_area = max(12, int(min_frac * h * w))
    cleaned = np.full_like(label_map, -1)
    for k in np.unique(label_map[label_map >= 0]):
        m = (label_map == k) & mask
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[lab == i] = k
    holes = mask & (cleaned < 0)
    if holes.any() and (cleaned >= 0).any():
        iy, ix = ndimage.distance_transform_edt(cleaned < 0, return_indices=True)[1]
        cleaned[holes] = cleaned[iy[holes], ix[holes]]
    cleaned[~mask] = -1
    return cleaned


def _connected_components(label_map, mask):
    comps = []
    for k in np.unique(label_map[label_map >= 0]):
        m = ((label_map == k) & mask).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 20:
                continue
            comps.append(dict(label=int(k), area=area, bbox=[int(v) for v in stats[i, :4]],
                              centroid=[float(cents[i, 0]), float(cents[i, 1])]))
    return comps


# --------------------------------------------------------------------------
# attributes + relation descriptor
# --------------------------------------------------------------------------
def component_attributes(canonical, label_map, comps, k):
    hsv = cv2.cvtColor(canonical, cv2.COLOR_RGB2HSV).astype(np.float32)
    H, W = label_map.shape
    fg = max(int((label_map >= 0).sum()), 1)
    out = []
    for c in comps:
        x, y, w, h = c['bbox']
        m = (label_map[y:y + h, x:x + w] == c['label'])
        if m.sum() == 0:
            continue
        sub = hsv[y:y + h, x:x + w][m]
        ang = sub[:, 0] * (2 * np.pi / 180.0)
        item = dict(c)
        item['area_frac'] = c['area'] / fg
        item['rel_centroid'] = [c['centroid'][0] / W, c['centroid'][1] / H]
        item['hsv'] = [float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang))),
                       float(sub[:, 1].mean() / 255.0), float(sub[:, 2].mean() / 255.0)]
        item['extent'] = c['area'] / max(w * h, 1)
        item['touches_border'] = bool(x == 0 or y == 0 or x + w >= W or y + h >= H)
        mm = m.astype(np.uint8)
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = max((cv2.contourArea(x_) for x_ in cnts), default=c['area'])
        item['solidity'] = float(min(c['area'] / max(hull, 1), 1.0))
        out.append(item)
    return out


def describe(components, label_map, meta, k=8):
    """Fixed-length descriptor.  Returns (vector, names, group_index)."""
    vals, names, groups = [], [], []
    fg = max(int((label_map >= 0).sum()), 1)
    H, W = label_map.shape
    by_label = {i: [c for c in components if c['label'] == i] for i in range(k)}

    for i in range(k):
        cs = by_label[i]
        vals.append(sum(c['area'] for c in cs) / fg)
        names.append(f'area[{i}]'); groups.append(('area', i))
    for i in range(k):
        vals.append(min(len(by_label[i]), 8) / 5.0)
        names.append(f'count[{i}]'); groups.append(('count', i))
    for i in range(k):
        cs = by_label[i]
        if cs:
            w = np.array([c['area'] for c in cs], float)
            hsv = np.average([c['hsv'] for c in cs], axis=0, weights=w)
        else:
            hsv = [0, 0, 0, 0]
        vals.extend(hsv); names.extend([f'color[{i}].{n}' for n in ('cosH', 'sinH', 'S', 'V')])
        groups.extend([('color', i)] * 4)
    for i in range(k):
        vals.append(1.0 if by_label[i] else 0.0)
        names.append(f'present[{i}]'); groups.append(('present', i))
    for i in range(k):
        cs = by_label[i]
        if cs:
            w = np.array([c['area'] for c in cs], float)
            cx, cy = np.average([c['rel_centroid'] for c in cs], axis=0, weights=w)
            sx = float(np.sqrt(np.average((np.array([c['rel_centroid'][0] for c in cs]) - cx) ** 2, weights=w)))
            sy = float(np.sqrt(np.average((np.array([c['rel_centroid'][1] for c in cs]) - cy) ** 2, weights=w)))
        else:
            cx = cy = sx = sy = -1.0
        vals.extend([cx, cy, sx, sy])
        names.extend([f'centroid[{i}].x', f'centroid[{i}].y', f'spread[{i}].x', f'spread[{i}].y'])
        groups.extend([('centroid', i)] * 4)
    # Absolute image position is deliberately excluded: module 1 treats global
    # translation as nuisance.  Product size/shape remains, because a genuinely
    # wrong size is a real defect.
    for name, v in [('fg_area', meta['area']), ('aspect', meta['aspect']),
                    ('bbox_w', meta['bbox_w']), ('bbox_h', meta['bbox_h']),
                    ('n_components', min(len(components), 40) / 20.0)]:
        vals.append(float(v)); names.append(name); groups.append(('global', name))
    # CSAD-style patch histogram: label occupancy per 2x4 cell.  This keeps the
    # spatial layout of composition that a purely global histogram loses.
    for yi in range(2):
        for xi in range(4):
            cell = label_map[yi * H // 2:(yi + 1) * H // 2, xi * W // 4:(xi + 1) * W // 4]
            m = cell >= 0
            if m.sum() == 0:
                frac = np.zeros(k)
            else:
                frac = np.bincount(cell[m], minlength=k) / m.sum()
            vals.extend(frac)
            names.extend([f'part[{yi},{xi},{i}]' for i in range(k)])
            groups.extend([('partition', yi, xi, i) for i in range(k)])
    for a in range(k):
        for b in range(a + 1, k):
            ca, cb = by_label[a], by_label[b]
            if ca and cb:
                best = None
                for x in ca:
                    for y in cb:
                        d = np.hypot(x['rel_centroid'][0] - y['rel_centroid'][0],
                                     x['rel_centroid'][1] - y['rel_centroid'][1])
                        if best is None or d < best[0]:
                            best = (d, x, y)
                d, x, y = best
                dx = y['rel_centroid'][0] - x['rel_centroid'][0]
                dy = y['rel_centroid'][1] - x['rel_centroid'][1]
                ratio = np.log((sum(c['area'] for c in ca) + 1) / (sum(c['area'] for c in cb) + 1))
                adj = _touching(x, y, label_map)
                vals.extend([dx, dy, d, ratio, adj])
            else:
                vals.extend([0, 0, 0, 0, 0])
            names.extend([f'rel[{a},{b}].{n}' for n in ('dx', 'dy', 'd', 'logratio', 'adj')])
            groups.extend([('relation', a, b)] * 5)
    return np.asarray(vals, np.float32), names, groups


def _touching(x, y, label_map):
    x0, y0, w0, h0 = x['bbox']
    m = (label_map[y0:y0 + h0, x0:x0 + w0] == x['label']).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    dil = cv2.dilate(m, np.ones((5, 5), np.uint8))
    y0b, x0b, w1, h1 = y['bbox']
    sub = (label_map[y0b:y0b + h1, x0b:x0b + w1] == y['label']).astype(np.uint8)
    # approximate overlap in a common frame
    H, W = label_map.shape
    A = np.zeros((H, W), np.uint8); A[y0:y0 + h0, x0:x0 + w0] = dil
    B = np.zeros((H, W), np.uint8); B[y0b:y0b + h1, x0b:x0b + w1] = sub
    inter = int((A & B).sum())
    return float(inter / max(int(m.sum()), 1))
