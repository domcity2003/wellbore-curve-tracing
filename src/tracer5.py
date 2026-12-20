"""Curve builder v5 (layered): mask + per-pixel curve-identity embedding -> curves.
1. mask pixels are grouped into layers by clustering their embedding (mean shift): one layer ~ one curve (or a few curves of one look);
2. each layer is traced on its own with the v4 builder (tangles of different curves no longer fuse, crossings vanish);
3. curves from all layers are returned (longest first, at most 300).
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import tracer4 as T4

P = dict(T4.P, BW=1.0, MIN_LAYER=150, SUB=150000, MAXLAYERS=60, FUSE=1)


def layers_from_embedding(mask, emb, p):
    """Returns (ys, xs, label) for the mask pixels; label = cluster index (-1 = dropped)."""
    from sklearn.cluster import MeanShift
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return ys, xs, np.zeros(0, int)
    E = emb[ys, xs].astype(np.float32) / 255.0 * 8.0 - 4.0
    rng = np.random.default_rng(0)
    sub = rng.choice(len(E), min(len(E), p["SUB"]), replace=False)
    ms = MeanShift(bandwidth=p["BW"], bin_seeding=True, min_bin_freq=max(20, len(sub) // 2000), cluster_all=False, max_iter=60)
    ms.fit(E[sub])
    cen = ms.cluster_centers_
    if len(cen) == 0:
        return ys, xs, np.zeros(len(ys), int)
    d, lab = cKDTree(cen).query(E)
    cnt = np.bincount(lab, minlength=len(cen))
    order = np.argsort(-cnt)[:p["MAXLAYERS"]]
    keep = np.zeros(len(cen), bool); keep[order] = cnt[order] >= p["MIN_LAYER"]
    lab = np.where(keep[lab] & (d < 3 * p["BW"]), lab, -1)
    return ys, xs, lab


def curves_from_maps(prob, emb, image, thr, p=P):
    mask = T4.drop_fat(prob >= int(thr * 255), p.get("FAT", 0))
    ys, xs, lab = layers_from_embedding(mask, emb, p)
    out = []
    for k in np.unique(lab[lab >= 0]):
        sel = lab == k; y, x = ys[sel], xs[sel]
        y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1
        m = np.zeros((y1 - y0, x1 - x0), bool); m[y - y0, x - x0] = True
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0     # re-close 1 px holes where other curves cut it
        cs = [[None if q is None else [q[0] + int(x0), q[1] + int(y0)] for q in c] for c in T4.curves_from_mask(m, image[y0:y1, x0:x1], p)]
        if p["FUSE"] and cs:                      # a layer is one curve: join its pieces (top to bottom) instead of emitting each as a new curve
            cs.sort(key=lambda c: next(q[1] for q in c if q is not None)); fused = []
            for c in cs: fused += ([None] if fused else []) + c
            cs = [fused]
        out += cs
    def length(c):
        a = np.array([q for q in c if q is not None], float)
        return float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
    out.sort(key=length, reverse=True)
    return out[:p["MAX_CURVES"]]
