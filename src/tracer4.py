"""Curve builder v4 (v3 + fat-blob removal + vectorised matching): pixel mask -> separate curves.

A plain skeleton approach makes every connected blob ONE curve, so two curves that cross are merged (costly).
Here: (1) the skeleton is cut at junctions into thin chains, each ordered along its own length;
(2) chain ENDS (either end, any direction) are matched to other chain ends by continuity: the end must point at the
other end, the other end must point back, colours agree, gap is small; (3) matched chains form one curve each.
"""
import numpy as np, cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

P = dict(MIN_CHAIN=10, MIN_TRACK=100, MAX_CURVES=300, GAP_MAX=1500, COL_MAX=160, DEV0=40.0, DEV_GAP=0.15,
         W_GAP=0.03, W_COL=0.1, W_DIR=15.0, W_LAT=1.0, SLOPE_PTS=20, YSCALE=0.1, BRIDGE=12, SCRIB=4.0, FAT=21)


def drop_fat(mask, k):
    """Curves are thin lines; solid predicted blobs are not curves and make thinning take minutes. Remove them."""
    if k <= 0:
        return mask
    m8 = mask.astype(np.uint8)
    fat = cv2.morphologyEx(m8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if not fat.any():
        return mask
    fat = cv2.dilate(fat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask & (fat == 0)


def skeleton(mask):
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask.astype(np.uint8) * 255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN) > 0
    from skimage.morphology import skeletonize          # Kaggle (Linux) fallback when OpenCV has no contrib modules
    return skeletonize(mask)


def chains_from_mask(mask, p):
    """Thin chains of the skeleton, each ordered along its length. Returns (xs, ys, [index arrays], [component of each], junction density per component)."""
    H, W = mask.shape
    ys, xs = np.nonzero(skeleton(drop_fat(mask, p.get("FAT", 0)))); n = len(ys)
    if n < p["MIN_CHAIN"]:
        return xs, ys, [], [], None
    key = ys.astype(np.int64) * W + xs
    ea, eb = [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1
        hit = key[pos] == nk
        ea.append(np.flatnonzero(ok)[hit]); eb.append(pos[hit])
    a = np.concatenate(ea); b = np.concatenate(eb)
    # junction = crossing number >= 3 (a plain neighbour count flags every staircase corner and chops lines up)
    sk = np.zeros((H + 2, W + 2), bool); sk[ys + 1, xs + 1] = True
    ring = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    nb = np.stack([sk[ys + 1 + dy, xs + 1 + dx] for dy, dx in ring], 1)
    junc = (~nb & np.roll(nb, -1, 1)).sum(1) >= 3
    keep = ~junc[a] & ~junc[b]
    _, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    dens = 1000.0 * np.bincount(comp, weights=junc) / np.maximum(np.bincount(comp), 1)   # junctions per 1000 skeleton px
    G = coo_matrix((np.ones(keep.sum(), np.float32), (a[keep], b[keep])), shape=(n, n)).tocsr()
    _, chain = connected_components(G, directed=False)
    idx = np.flatnonzero(~junc)
    if len(idx) == 0:
        return xs, ys, [], [], None
    ch = chain[idx]
    o = np.lexsort((xs[idx], ys[idx], ch)); idx, ch = idx[o], ch[o]
    st = np.flatnonzero(np.r_[True, ch[1:] != ch[:-1]]); en = np.r_[st[1:], len(idx)]
    big = (en - st) >= p["MIN_CHAIN"]; st, en = st[big], en[big]
    if len(st) == 0:
        return xs, ys, [], [], None
    d1 = dijkstra(G, directed=False, indices=idx[st], min_only=True, unweighted=True)   # double sweep: find a true end
    ends = np.array([idx[s0:e0][np.argmax(d1[idx[s0:e0]])] for s0, e0 in zip(st, en)])
    d2 = dijkstra(G, directed=False, indices=ends, min_only=True, unweighted=True)
    segs, segc = [], []
    for s0, e0 in zip(st, en):
        g = idx[s0:e0]
        if len(g) > 1.6 * (d2[g].max() + 1):                  # a blob / mesh, not a thin path: skip
            continue
        g = g[np.argsort(d2[g], kind="stable")]
        jump = np.flatnonzero(np.maximum(np.abs(np.diff(xs[g])), np.abs(np.diff(ys[g]))) > 2) + 1   # ordering broke: split
        for part in np.split(g, jump):
            if len(part) >= p["MIN_CHAIN"]:
                segs.append(part); segc.append(int(comp[part[0]]))
    return xs, ys, segs, segc, dens


def curves_from_mask(mask, image, p=P):
    xs, ys, segs, segc, dens = chains_from_mask(mask, p)
    m = len(segs)
    if m == 0:
        return []
    k = p["SLOPE_PTS"]
    pt = np.zeros((m, 2, 2)); u = np.zeros((m, 2, 2)); col = np.zeros((m, 3)); size = np.zeros(m, np.int64)
    for i, g in enumerate(segs):
        x, y = xs[g].astype(float), ys[g].astype(float); kk = min(k, len(g) - 1)
        for e, (a0, a1) in enumerate(((0, kk), (len(g) - 1, len(g) - 1 - kk))):   # end 0 = first pixel, end 1 = last pixel
            v = np.array([x[a0] - x[a1], y[a0] - y[a1]]); u[i, e] = v / max(np.hypot(*v), 1e-6); pt[i, e] = (x[a0], y[a0])
        col[i] = np.median(image[ys[g], xs[g]].astype(float), axis=0); size[i] = len(g)
    # candidate end-to-end links via a spatial index (y squeezed, so long vertical gaps are still near)
    flat = pt.reshape(-1, 2); sq = flat * np.array([1.0, p["YSCALE"]])
    tree = cKDTree(sq); rad = p["GAP_MAX"] * p["YSCALE"]
    pr = tree.query_pairs(rad, output_type="ndarray")
    cand = []
    if len(pr):
        q, r = pr[:, 0], pr[:, 1]; i, e, j, f = q // 2, q % 2, r // 2, r % 2
        keep = j != i; q, r, i, e, j, f = q[keep], r[keep], i[keep], e[keep], j[keep], f[keep]
        d = flat[r] - flat[q]; dist = np.hypot(d[:, 0], d[:, 1]); cd = np.linalg.norm(col[i] - col[j], axis=1)
        ok = (dist <= p["GAP_MAX"]) & (cd <= p["COL_MAX"])
        q, r, i, e, j, f, d, dist, cd = q[ok], r[ok], i[ok], e[ok], j[ok], f[ok], d[ok], dist[ok], cd[ok]
        ui, uj = u[i, e], u[j, f]; uu = (ui * uj).sum(1); near = dist < 1.5
        dn = d / np.maximum(dist, 1e-9)[:, None]
        ahead = (ui * dn).sum(1); back = -(uj * dn).sum(1)
        lat = dist * (np.sqrt(np.maximum(1 - ahead ** 2, 0)) + np.sqrt(np.maximum(1 - back ** 2, 0))) / 2
        lat = np.where(near, 0.0, lat); dirc = 1 + uu
        ok = near | ((ahead >= 0) & (back >= 0))
        ok &= lat <= p["DEV0"] + p["DEV_GAP"] * dist
        cost = p["W_LAT"] * lat + p["W_GAP"] * dist + p["W_COL"] * cd + p["W_DIR"] * dirc
        cand = list(zip(cost[ok].tolist(), i[ok].tolist(), e[ok].tolist(), j[ok].tolist(), f[ok].tolist()))
    cand.sort()
    link = {}                                              # (segment, end) -> (segment, end)
    root = list(range(m))
    def fr(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x
    for _, i, e, j, f in cand:
        if (i, e) in link or (j, f) in link:
            continue
        ri, rj = fr(i), fr(j)
        if ri == rj:
            continue
        root[ri] = rj; link[(i, e)] = (j, f); link[(j, f)] = (i, e)
    seen = np.zeros(m, bool); tracks = []
    for s in range(m):                                     # walk each path from one of its free ends
        if seen[s] or ((s, 0) in link and (s, 1) in link):
            continue
        cur, enter, seq = s, (0 if (s, 0) not in link else 1), []
        while True:
            seen[cur] = True; seq.append((cur, enter)); ex = 1 - enter
            if (cur, ex) not in link:
                break
            cur, enter = link[(cur, ex)]
            if seen[cur]:
                break
        tracks.append(seq)
    # scribbles (dense overlapping spikes) cannot be split into chains: every track touching one is fused into one curve
    scrib = {c for c in set(segc) if dens[c] > p["SCRIB"]}
    if scrib:
        grp = list(range(len(tracks)))
        def gf(x):
            while grp[x] != x:
                grp[x] = grp[grp[x]]; x = grp[x]
            return x
        owner = {}
        for ti, t in enumerate(tracks):
            for c, _ in t:
                if segc[c] in scrib:
                    if segc[c] in owner: grp[gf(ti)] = gf(owner[segc[c]])
                    else: owner[segc[c]] = ti
        merged = {}
        for ti, t in enumerate(tracks):
            merged.setdefault(gf(ti), []).append(t)
        tracks = [sum(sorted(ts, key=lambda t: min(ys[segs[c][0]] for c, _ in t)), []) for ts in merged.values()]
    tracks = [(int(sum(size[c] for c, _ in t)), t) for t in tracks]
    tracks = sorted([t for t in tracks if t[0] >= p["MIN_TRACK"]], key=lambda t: -t[0])[:p["MAX_CURVES"]]
    out = []
    for _, t in tracks:
        cur, last = [], None
        for c, enter in t:
            g = segs[c] if enter == 0 else segs[c][::-1]
            pts = cv2.approxPolyDP(np.column_stack([xs[g], ys[g]]).astype(np.float32).reshape(-1, 1, 2), 1.0, False).reshape(-1, 2)
            pts = np.rint(pts).astype(int)
            if last is not None and np.hypot(*(pts[0] - last)) > p["BRIDGE"]:
                cur.append(None)                           # a real gap (dashed line), not a junction crossing
            cur += pts.tolist(); last = pts[-1]
        out.append(cur)
    return out
