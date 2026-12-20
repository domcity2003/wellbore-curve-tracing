"""Curve builder v6 = v5 with LOCAL layers.
The metric matches curves inside 1,600-row windows aligned to multiples of 1,600, so a curve only has to keep one identity inside
its window. The identity embedding is only consistent locally anyway (trained on 256 px crops), so here:
1. every 1,600-row window is clustered on its own (mean shift on the embedding of its mask pixels);
2. a layer is split into side-by-side groups (pieces whose x-ranges are far apart are different curves, e.g. two tracks);
3. each group is traced with the v4 builder and its pieces are fused into one curve (top to bottom, gaps as null).
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import tracer4 as T4

P = dict(T4.P, BW=1.5, MIN_LAYER=60, SUB=40000, MAXLAYERS=40, FUSE=1, WIN=1600, XGAP=40, MIN_BIN=10, MIN_PIECE=0)


def mean_shift_binned(E, bw, min_freq, iters=30):
    """Flat-kernel mean shift on a histogram of the points (bins of bw/4), all seeds at once with numpy.
    Same idea as sklearn MeanShift(bin_seeding=True) but ~50x faster for our sizes. Returns cluster centres."""
    def key(q):
        return ((q.astype(np.int64) + 512) * (1024 ** np.arange(q.shape[1], dtype=np.int64))).sum(1)
    u, inv, cnt = np.unique(key(np.floor(E / (bw / 4))), return_inverse=True, return_counts=True)
    pts = np.zeros((len(u), E.shape[1]), np.float64)
    for d in range(E.shape[1]): pts[:, d] = np.bincount(inv, weights=E[:, d], minlength=len(u))
    pts /= cnt[:, None]
    w = cnt.astype(np.float64)
    # seeds: coarse bins (size bw) with enough points
    qs = np.floor(E / bw).astype(np.int64)
    _, first, cs = np.unique(key(qs), return_index=True, return_counts=True)
    seeds = (qs[first[cs >= min_freq]] + 0.5) * bw
    if len(seeds) == 0:
        return np.zeros((0, E.shape[1]))
    bw2 = bw * bw; tree = cKDTree(pts)
    def shift(S):
        nb = tree.query_ball_point(S, bw)
        out = np.empty_like(S); st = np.zeros(len(S))
        for i, ix in enumerate(nb):
            if ix:
                ww = w[ix]; st[i] = ww.sum(); out[i] = ww @ pts[ix] / st[i]
        return out, st
    for _ in range(iters):
        new, st = shift(seeds)
        ok = st > 0; moved = np.abs(new[ok] - seeds[ok]).max() if ok.any() else 0
        seeds = new[ok]
        if len(seeds):                                     # seeds that met (same bw/10 cell) continue as one
            _, fi = np.unique(key(np.floor(seeds / (bw / 10))), return_index=True); seeds = seeds[np.sort(fi)]
        if len(seeds) == 0 or moved < 1e-3 * bw:
            break
    if len(seeds) == 0:
        return seeds
    _, strength = shift(seeds)
    order = np.argsort(-strength); keep = []
    for i in order:                                        # drop near-duplicate centres, strongest first
        if all(((seeds[i] - seeds[j]) ** 2).sum() > bw2 for j in keep):
            keep.append(i)
    return seeds[keep]


def _layers(E, p):
    if p.get("FASTMS", 1):
        cen = mean_shift_binned(E, p["BW"], max(p["MIN_BIN"], min(len(E), p["SUB"]) // 2000))
        if len(cen) == 0:
            return np.zeros(len(E), int)
        d, lab = cKDTree(cen).query(E)
        cnt = np.bincount(lab, minlength=len(cen)); order = np.argsort(-cnt)[:p["MAXLAYERS"]]
        keep = np.zeros(len(cen), bool); keep[order] = cnt[order] >= p["MIN_LAYER"]
        return np.where(keep[lab] & (d < 3 * p["BW"]), lab, -1)
    from sklearn.cluster import MeanShift
    rng = np.random.default_rng(0)
    sub = rng.choice(len(E), min(len(E), p["SUB"]), replace=False)
    ms = MeanShift(bandwidth=p["BW"], bin_seeding=True, min_bin_freq=max(p["MIN_BIN"], len(sub) // 2000), cluster_all=False, max_iter=60)
    ms.fit(E[sub]); cen = ms.cluster_centers_
    if len(cen) == 0:
        return np.zeros(len(E), int)
    d, lab = cKDTree(cen).query(E)
    cnt = np.bincount(lab, minlength=len(cen)); order = np.argsort(-cnt)[:p["MAXLAYERS"]]
    keep = np.zeros(len(cen), bool); keep[order] = cnt[order] >= p["MIN_LAYER"]
    return np.where(keep[lab] & (d < 3 * p["BW"]), lab, -1)


def _xgroups(x, gap):
    """Split pixel x-coordinates into groups separated by empty x-gaps wider than gap."""
    u = np.unique(x)
    cut = np.flatnonzero(np.diff(u) > gap)
    if len(cut) == 0:
        return np.zeros(len(x), int)
    bounds = u[cut]
    return np.searchsorted(bounds, x, side="left")


def _trace(m, img, x0, y0, p):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    cs = [[None if q is None else [q[0] + int(x0), q[1] + int(y0)] for q in c] for c in T4.curves_from_mask(m, img, p)]
    if p["FUSE"] and cs:
        cs.sort(key=lambda c: next(q[1] for q in c if q is not None)); fused = []
        for c in cs: fused += ([None] if fused else []) + c
        cs = [fused]
    return cs


def curves_from_maps(prob, emb, image, thr, p=P):
    mask = T4.drop_fat(prob >= int(thr * 255), p.get("FAT", 0))
    H = mask.shape[0]; W = p["WIN"]; out = []
    for wy in range(0, H, W):
        band = mask[wy:wy + W]
        ys, xs = np.nonzero(band)
        if len(ys) < p["MIN_LAYER"]:
            continue
        E = emb[wy + ys, xs].astype(np.float32) / 255.0 * 8.0 - 4.0
        lab = _layers(E, p)
        for k in np.unique(lab[lab >= 0]):
            sel = lab == k; y, x = ys[sel], xs[sel]
            g = _xgroups(x, p["XGAP"])
            for j in np.unique(g):
                s2 = g == j; yy, xx = y[s2], x[s2]
                if len(yy) < p["MIN_LAYER"]:
                    continue
                y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
                m = np.zeros((y1 - y0, x1 - x0), bool); m[yy - y0, xx - x0] = True
                out += _trace(m, image[wy + y0:wy + y1, x0:x1], x0, wy + y0, p)
    def length(c):
        a = np.array([q for q in c if q is not None], float)
        return float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
    return pack(out, p)


def pack(curves, p=P):
    """The well limit is 300 curves, but windows are scored apart: curve pieces that sit in DIFFERENT windows can share one
    output curve (joined by a null gap) without changing the score. Pack each window's pieces into slots 0, 1, 2..."""
    W = p["WIN"]; per = {}
    for c in curves:
        pts = [q for q in c if q is not None]
        if len(pts) < 2: continue
        a = np.array(pts, float); L = float(np.hypot(*np.diff(a, axis=0).T).sum())
        if L <= max(0, p.get("MIN_PIECE", 0)): continue          # short pieces are mostly false curves (each costs 0.5 in the score)
        per.setdefault(int(a[:, 1].min()) // W, []).append((L, c))
    slots, slen, LMAX = [], [], 1.5e6                     # keep each output curve well under the 2,000,000 px limit
    for w in sorted(per):
        free = [k for k in range(len(slots)) if slen[k] < LMAX]
        for j, (L, c) in enumerate(sorted(per[w], key=lambda t: -t[0])):
            if j < len(free): k = free[j]
            elif len(slots) < p["MAX_CURVES"]: slots.append([]); slen.append(0.0); k = len(slots) - 1
            else: break
            slots[k] += ([None] if slots[k] else []) + c; slen[k] += L
    return slots
