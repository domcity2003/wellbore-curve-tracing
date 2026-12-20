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


"""Curve builder v6 = v5 with LOCAL layers.
The metric matches curves inside 1,600-row windows aligned to multiples of 1,600, so a curve only has to keep one identity inside
its window. The identity embedding is only consistent locally anyway (trained on 256 px crops), so here:
1. every 1,600-row window is clustered on its own (mean shift on the embedding of its mask pixels);
2. a layer is split into side-by-side groups (pieces whose x-ranges are far apart are different curves, e.g. two tracks);
3. each group is traced with the v4 builder and its pieces are fused into one curve (top to bottom, gaps as null).
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import types; T4 = types.SimpleNamespace(drop_fat=drop_fat, curves_from_mask=curves_from_mask, P=dict(P))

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




# ===== ROGII V3 inference (Kaggle GPU): pretrained ResNet34 U-Net (mask + identity) -> per-window layered builder, checkpointed with a time budget =====
import json, os, sys, time, zipfile, copy
from multiprocessing import Pool
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
E = os.environ.get
D = 4; PROCS = min(4, os.cpu_count() or 1); TILE, OVERLAP = 1024, 32

def find(name):
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len("/kaggle/input"):].count(os.sep) > 2: dirnames[:] = []
    raise FileNotFoundError(name)

# Two variants: the same model maps go through the builder twice with different settings (variant a, b).
SAVE_MAPS = int(E("SAVE_MAPS", 1)); TTA = int(E("TTA", 1)); os.makedirs("/tmp/maps", exist_ok=True)
VARIANTS = json.loads(E("VARIANTS", '[{"thr": 0.8, "BW": 1.5, "MIN_PIECE": 800}, {"thr": 0.8, "BW": 1.5, "MIN_PIECE": 1500}]'))

def post(args):
    path, pp, _ = args
    try:
        image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(pp + ".p.npy"); emb = np.load(pp + ".e.npy")
        os.remove(pp + ".p.npy"); os.remove(pp + ".e.npy")
        if SAVE_MAPS:                                        # compact copy for local re-building: prob < 0.5 and its embedding zeroed
            keep = prob >= 128; np.savez_compressed(f"/tmp/maps/{os.path.basename(pp)}.npz", p=np.where(keep, prob, 0).astype(np.uint8), e=np.where(keep[..., None], emb, 0).astype(np.uint8))
    except Exception as ex:
        print("load failed", path, repr(ex)[:100], flush=True); return ["[]"] * len(VARIANTS)
    res = []
    for v in VARIANTS:
        try:
            cs = curves_from_maps(prob, emb, image, v["thr"], dict(P, **{k: x for k, x in v.items() if k != "thr"}))
            keep = []
            for c in cs:
                q = np.array([pt for pt in c if pt is not None], float)
                if len(q) >= 2 and np.hypot(*np.diff(q, axis=0).T).sum() < 1.9e6: keep.append(c)
            res.append(json.dumps(keep, separators=(",", ":")))
        except Exception as ex:
            print("post failed", path, v, repr(ex)[:100], flush=True); res.append("[]")
    return res

POOL = Pool(PROCS)                                           # fork workers BEFORE CUDA is touched

import subprocess
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.m = smp.Unet(E("ENC", "resnet34"), encoder_weights=None, in_channels=3, classes=1 + D)
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m((x - s.mean) / s.std)
GPUS = list(range(torch.cuda.device_count())); dev = "cuda:0" if GPUS else "cpu"
amp = torch.bfloat16 if (dev != "cpu" and torch.cuda.is_bf16_supported()) else torch.float16
net = Net(); net.load_state_dict(torch.load(os.path.join(os.path.dirname(find("unet_v3.pt")), "unet_v3.pt"), map_location="cpu")); net.eval()
devices = [f"cuda:{g}" for g in GPUS] or ["cpu"]; nets = [copy.deepcopy(net).to(d).eval() for d in devices]
print("weights loaded; devices", devices, flush=True)

@torch.no_grad()
def predict(image, k=0):
    d, m = devices[k], nets[k]; H, W, _ = image.shape; side = TILE + 2 * OVERLAP
    prob = np.zeros((H, W), np.uint8); emb = np.zeros((H, W, D), np.uint8)
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP); crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        t = torch.from_numpy(batch).to(d).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=amp, enabled=(d != "cpu")):
            o = m(t).float()
            pr = torch.sigmoid(o[:, 0])
            if TTA: pr = (pr + torch.sigmoid(m(t.flip(3)).float()[:, 0]).flip(2)) / 2      # mirror pass: average curve probability only
        p = (pr * 255).round().byte().cpu().numpy()
        e = ((o[:, 1:].clamp(-4, 4) + 4) / 8 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]
            prob[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]; emb[y:y + hh, x:x + ww] = e[j, oy:oy + hh, ox:ox + ww]
    return prob, emb
from concurrent.futures import ThreadPoolExecutor
GPU_THREADS = [ThreadPoolExecutor(1) for _ in devices]
def gpu_job(path, k):
    image = np.asarray(Image.open(path).convert("RGB")); pp = f"/tmp/prob/{os.path.basename(path)[:-4]}"; p, e = predict(image, k)
    np.save(pp + ".p.npy", p); np.save(pp + ".e.npy", e); return pp
def trace_many(paths, thr):
    os.makedirs("/tmp/prob", exist_ok=True); out, waiting, CH = {}, [], len(devices) * PROCS
    for c0 in range(0, len(paths), CH):
        chunk = paths[c0:c0 + CH]
        futs = [GPU_THREADS[i % len(devices)].submit(gpu_job, p, i % len(devices)) for i, p in enumerate(chunk)]
        for p, r in waiting: out[p] = r.get()
        waiting = [(p, POOL.apply_async(post, ((p, f.result(), thr),))) for p, f in zip(chunk, futs)]
        print(f"  {c0 + len(chunk)}/{len(paths)}", flush=True)
    for p, r in waiting: out[p] = r.get()
    return [out[p] for p in paths]

BUDGET = float(E("BUDGET_H", 8.0)) * 3600; T0 = time.time()
paths = sorted(f"{d}/{f}" for d in (find("test_images_01"), find("test_images_02")) for f in os.listdir(d) if f.endswith(".tif"))
if int(E("TEST_LIMIT", 0)): paths = paths[:int(E("TEST_LIMIT", 0))]
SHARD, NSHARD = int(E("SHARD", 0)), int(E("NSHARD", 2)); paths = paths[SHARD::NSHARD]; print("shard", SHARD, "of", NSHARD, len(paths), "wells", flush=True)
THR = float(E("THR", 0.4)); rows = {}; STEP = 64
for s in range(0, len(paths), STEP):
    if time.time() - T0 > BUDGET: print("time budget reached, remaining wells left empty", flush=True); break
    chunk = paths[s:s + STEP]
    for p, r in zip(chunk, trace_many(chunk, THR)): rows[os.path.basename(p)[:-4]] = r
    if SAVE_MAPS:                                            # bundle this chunk's maps into one stored zip (keeps the output file count small)
        with zipfile.ZipFile(f"/kaggle/working/maps_{SHARD}_{s // STEP:03d}.zip", "w", zipfile.ZIP_STORED) as z:
            for f in os.listdir("/tmp/maps"): z.write(f"/tmp/maps/{f}", f); os.remove(f"/tmp/maps/{f}")
    json.dump(rows, open("/kaggle/working/rows.json", "w")); print(f"CHECKPOINT {len(rows)}/{len(paths)} {time.time() - T0:.0f}s", flush=True)
sample = pd.read_csv(find("sample_submission.csv"), dtype={"id": str})
for j, tag in enumerate("ab"[:len(VARIANTS)]):
    out = pd.DataFrame({"id": sample["id"], "curves": [rows[i][j] if i in rows else "[]" for i in sample["id"]]})
    fn = f"/kaggle/working/submission_{tag}.csv.zip"
    with zipfile.ZipFile(fn, "w", zipfile.ZIP_DEFLATED) as z: z.writestr("submission.csv", out.to_csv(index=False))
    print("DONE", tag, VARIANTS[j], len(out), "wells,", len(rows), "traced,", f"{os.path.getsize(fn) / 1e6:.0f} MB", f"{time.time() - T0:.0f}s", flush=True)
