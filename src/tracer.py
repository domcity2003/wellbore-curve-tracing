"""Curve builder v2: pixel mask -> separate curves.

Differs from a plain skeleton approach in one key way: that treats every connected skeleton blob as one piece, so two
curves that cross become ONE curve (a merge, which costs points). Here the skeleton is cut at every junction into
chains, and chains are re-joined by continuity (direction + colour + gap), so crossing curves pass straight through.
"""
import numpy as np, cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

P = dict(MIN_CHAIN=10, MIN_TRACK=100, MAX_CURVES=300, GAP_MAX=1500, COL_MAX=160, DEV0=40.0, DEV_GAP=0.15,
         W_GAP=0.03, W_COL=0.1, W_SLOPE=5.0, SLOPE_PTS=20)


def skeleton(mask):
    return cv2.ximgproc.thinning(mask.astype(np.uint8) * 255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN) > 0


def curves_from_mask(mask, image, p=P):
    H, W = mask.shape
    ys, xs = np.nonzero(skeleton(mask))
    n = len(ys)
    if n < p["MIN_CHAIN"]:
        return []
    key = ys.astype(np.int64) * W + xs
    ea, eb = [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk); pos[pos >= n] = n - 1
        hit = key[pos] == nk
        ea.append(np.flatnonzero(ok)[hit]); eb.append(pos[hit])
    a = np.concatenate(ea); b = np.concatenate(eb)
    # junction test = crossing number (number of 0->1 steps around the 8 neighbours); a plain neighbour count
    # wrongly flags every staircase corner of a 1 px line as a junction and chops lines into tiny chains.
    sk = np.zeros((H + 2, W + 2), bool); sk[ys + 1, xs + 1] = True
    ring = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    nb = np.stack([sk[ys + 1 + dy, xs + 1 + dx] for dy, dx in ring], 1)
    trans = (~nb & np.roll(nb, -1, 1)).sum(1)
    deg = np.where(trans >= 3, 3, 1)                         # 3 = junction pixel, 1 = ordinary
    keep = (deg[a] < 3) & (deg[b] < 3)                       # edges not touching a junction pixel
    G = coo_matrix((np.ones(keep.sum(), np.float32), (a[keep], b[keep])), shape=(n, n)).tocsr()
    _, chain = connected_components(G, directed=False)
    idx = np.flatnonzero(deg < 3)                            # junction pixels belong to no chain
    if len(idx) == 0:
        return []
    ch = chain[idx]
    o = np.lexsort((xs[idx], ys[idx], ch)); idx, ch = idx[o], ch[o]
    st = np.flatnonzero(np.r_[True, ch[1:] != ch[:-1]]); en = np.r_[st[1:], len(idx)]
    big = (en - st) >= p["MIN_CHAIN"]; st, en = st[big], en[big]
    if len(st) == 0:
        return []
    # order every chain along its own length: double sweep (top pixel -> farthest end e -> distance from e)
    d1 = dijkstra(G, directed=False, indices=idx[st], min_only=True, unweighted=True)
    ends = np.empty(len(st), np.int64)
    for q, (s0, e0) in enumerate(zip(st, en)):
        g = idx[s0:e0]; ends[q] = g[np.argmax(d1[g])]
    d2 = dijkstra(G, directed=False, indices=ends, min_only=True, unweighted=True)
    segs = []
    for s0, e0 in zip(st, en):
        g = idx[s0:e0]
        if len(g) > 1.6 * (d2[g].max() + 1):                 # not a thin path (a blob / mesh): ordering would zig-zag, skip
            continue
        g = g[np.argsort(d2[g], kind="stable")]
        jump = np.flatnonzero(np.maximum(np.abs(np.diff(xs[g])), np.abs(np.diff(ys[g]))) > 2) + 1   # ordering broke: split there
        for part in np.split(g, jump):
            if len(part) < p["MIN_CHAIN"]:
                continue
            if ys[part[0]] > ys[part[-1]]:
                part = part[::-1]                            # always run top -> bottom
            segs.append(part)
    m = len(segs)
    if m == 0:
        return []
    k = p["SLOPE_PTS"]
    tx = np.empty(m); ty = np.empty(m); bx = np.empty(m); by = np.empty(m); ts = np.empty(m); bs = np.empty(m)
    col = np.empty((m, 3)); size = np.empty(m, np.int64)
    for i, g in enumerate(segs):
        x, y = xs[g].astype(float), ys[g].astype(float); kk = min(k, len(g) - 1)
        tx[i], ty[i], bx[i], by[i] = x[0], y[0], x[-1], y[-1]
        ts[i] = np.clip((x[kk] - x[0]) / max(y[kk] - y[0], 1.0), -3, 3)           # slope dx/dy at the top end
        bs[i] = np.clip((x[-1] - x[-1 - kk]) / max(y[-1] - y[-1 - kk], 1.0), -3, 3)
        col[i] = np.median(image[ys[g], xs[g]].astype(float), axis=0); size[i] = len(g)
    # candidate links: bottom end of i -> top end of j
    by_top = np.argsort(ty); tys = ty[by_top]; cand = []
    for i in range(m):
        js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + p["GAP_MAX"], side="right")]
        js = js[js != i]
        if len(js) == 0:
            continue
        gap = np.maximum(ty[js] - by[i], 0)
        pred = bx[i] + np.clip(bs[i], -1, 1) * np.minimum(gap, 60)
        dev = np.abs(tx[js] - pred)
        cd = np.linalg.norm(col[js] - col[i], axis=1)
        sm = np.abs(bs[i] - ts[js])
        ok = (dev <= p["DEV0"] + p["DEV_GAP"] * gap) & (cd <= p["COL_MAX"])
        cost = dev + p["W_GAP"] * gap + p["W_COL"] * cd + p["W_SLOPE"] * np.minimum(sm, 1.0)
        cand += [(c, i, int(j)) for c, j in zip(cost[ok], js[ok])]
    cand.sort()
    nxt = -np.ones(m, np.int64); prv = -np.ones(m, np.int64)
    root = list(range(m))
    def fr(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x
    for _, i, j in cand:
        if nxt[i] >= 0 or prv[j] >= 0:
            continue
        ri, rj = fr(i), fr(j)
        if ri == rj:
            continue
        root[ri] = rj; nxt[i] = j; prv[j] = i
    heads = [i for i in range(m) if prv[i] < 0]
    tracks = []
    for h in heads:
        seq, c = [], h
        while c >= 0:
            seq.append(c); c = nxt[c]
        tracks.append(seq)
    tracks = [(int(sum(size[c] for c in t)), t) for t in tracks]
    tracks = sorted([t for t in tracks if t[0] >= p["MIN_TRACK"]], key=lambda t: -t[0])[:p["MAX_CURVES"]]
    out = []
    for _, t in tracks:
        cur = []
        for pos, c in enumerate(t):
            g = segs[c]
            pts = cv2.approxPolyDP(np.column_stack([xs[g], ys[g]]).astype(np.float32).reshape(-1, 1, 2), 1.0, False).reshape(-1, 2)
            if pos > 0 and ty[c] - by[t[pos - 1]] > 12:     # a real gap (dashed line), not a junction crossing
                cur.append(None)
            cur += np.rint(pts).astype(int).tolist()
        out.append(cur)
    return out
