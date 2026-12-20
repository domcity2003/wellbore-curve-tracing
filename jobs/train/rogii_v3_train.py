# ===== ROGII V3 training (Kaggle GPU, internet on): pretrained ResNet34 U-Net, curve mask + identity embedding =====
# Changes vs V2: ImageNet-pretrained encoder, ~2.5x more training wells, scale/colour/grey augmentation, vectorised
# discriminative loss (V2's per-crop python loop made an epoch take 25 min), training length set from a time budget,
# and an on-Kaggle validation score (official metric + layered builder) on 60 batch-12 wells.
import json, os, sys, time, zlib, copy, subprocess
from multiprocessing import Pool
if os.name == "nt": from multiprocessing.pool import ThreadPool as Pool          # local smoke test only (no fork on Windows)
import numpy as np, pandas as pd, cv2
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp
E = os.environ.get
SEED = int(E("SEED", 0))
BATCHES = E("BATCHES", ",".join(f"b{k:02d}" for k in range(1, 12))).split(",")
WPB, CROPS, POSITIVE, C = int(E("WPB", 250)), int(E("CROPS", 16)), 12, 256
TRAIN_H = float(E("TRAIN_H", 5.0)); MAX_EPOCHS = int(E("MAX_EPOCHS", 40)); D = 4; DRAW = 5
ENC = E("ENC", "resnet34"); BS = int(E("BS", 48))
PROCS = min(4, os.cpu_count() or 1); TILE, OVERLAP = 1024, 32
DV, DD = 0.5, 1.5
LOCAL_VAL = "fde67e61 f7056751 f8e9202e fce59a97 fc0579f5 fc041068 f5f09b2c f08db1c4 f107033c faa07c27 fd72976d f2c09b3b ff949511 f8020715 fd7e327a f33e487b feba2a60 f69a67e5 f0c0bbef f79429e8 fd500561 f1bc2c1e fdcfaa0f f286a821 f58bfa9d fed320d2 f807a29d fa702ab9 fecd1620 fc15a24b".split()
N_VAL = int(E("N_VAL", 60)); SAVE_MAPS = int(E("SAVE_MAPS", 1))
T_START = time.time()

def find(name):
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        if name in dirnames or name in filenames: return os.path.join(dirpath, name)
        if dirpath[len("/kaggle/input"):].count(os.sep) > 2: dirnames[:] = []
    raise FileNotFoundError(name)

def parse_parts(curves_json):
    """[(k, float32 array of one continuous part)], k = curve id 1..K."""
    out = []
    for k, c in enumerate(json.loads(curves_json), 1):
        cur = []
        for q in c + [None]:
            if q is None:
                if len(cur) > 1: out.append((k, np.asarray(cur, np.float32)))
                cur = []
            else: cur.append(q)
    return out

def instances(parts, y0, x0, h, w, s):
    """Curve ids drawn in crop coordinates (source window starts at y0, x0; scale s = output px per source px)."""
    inst16 = np.zeros((h, w), np.int16); hs, ws = h / s, w / s
    for k, a in parts:
        near = np.flatnonzero((a[:, 1] > y0 - 60) & (a[:, 1] < y0 + hs + 60))
        if len(near) < 2: continue
        b = a[near[0]:near[-1] + 1]
        if b[:, 0].max() < x0 - 20 or b[:, 0].min() > x0 + ws + 20: continue
        pts = np.rint((b - np.array([x0, y0], np.float32)) * s).astype(np.int32)
        cv2.polylines(inst16, [pts], False, int(k), DRAW)
    u, inv = np.unique(inst16, return_inverse=True)
    return np.minimum(inv.reshape(h, w), 255).astype(np.uint8)

def crops_of(args):
    batch, wid, zones, curves_json = args
    rng = np.random.default_rng(zlib.crc32(wid.encode()))
    xs_ = np.full((CROPS, C, C, 3), 255, np.uint8); yz_ = np.zeros((CROPS, C, C), np.uint8); is_ = np.zeros((CROPS, C, C), np.uint8)
    try:
        X = np.asarray(Image.open(f"{find('train_images_' + batch)}/{wid}.tif").convert("RGB"))
        M = np.asarray(Image.open(f"{find('train_masks_' + batch)}/{wid}.png")) > 0
    except Exception:
        return xs_, yz_, is_
    parts = parse_parts(curves_json)
    H, W = M.shape
    Z = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in zones: Z[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = 1
    yy, xx = np.nonzero(M[::2, ::2] & (Z[::2, ::2] > 0)); zy, zx = np.nonzero(Z[::8, ::8])
    if len(zy) == 0: return xs_, yz_, is_
    for t in range(CROPS):
        s = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))      # output px per source px
        cs = int(round(C / s))
        if t < POSITIVE and len(yy):
            j = rng.integers(len(yy)); y0 = int(yy[j]) * 2 - int(rng.integers(cs // 8, cs - cs // 8)); x0 = int(xx[j]) * 2 - int(rng.integers(cs // 8, cs - cs // 8))
        else:
            j = rng.integers(len(zy)); y0 = int(zy[j]) * 8 - int(rng.integers(0, cs)); x0 = int(zx[j]) * 8 - int(rng.integers(0, cs))
        y0 = max(0, min(y0, H - cs)) if H >= cs else 0; x0 = max(0, min(x0, W - cs)) if W >= cs else 0
        h, w_ = min(cs, H - y0), min(cs, W - x0)
        oh, ow = min(C, int(round(h * s))), min(C, int(round(w_ * s)))
        xs_[t, :oh, :ow] = cv2.resize(X[y0:y0 + h, x0:x0 + w_], (ow, oh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        m = cv2.resize(M[y0:y0 + h, x0:x0 + w_].astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) > 0.25
        zz = cv2.resize(Z[y0:y0 + h, x0:x0 + w_], (ow, oh), interpolation=cv2.INTER_NEAREST)
        yz_[t, :oh, :ow] = m.astype(np.uint8) | (zz << 1)
        is_[t, :oh, :ow] = instances(parts, y0, x0, oh, ow, s)
    return xs_, yz_, is_

def curves_of(batch):
    df = pd.read_csv(find(f"train_curves_{batch}.csv"), usecols=["id", "zone", "curves"], dtype={"id": str})
    return {i: (json.loads(z), c) for i, z, c in zip(df["id"], df["zone"], df["curves"])}

def post(args):
    """Worker: builder on saved maps -> curves json."""
    path, pp, thr = args
    try:
        image = np.asarray(Image.open(path).convert("RGB")); prob = np.load(pp + ".p.npy"); emb = np.load(pp + ".e.npy")
        cs = curves_from_maps(prob, emb, image, thr)
        return json.dumps(cs, separators=(",", ":"))
    except Exception as ex:
        print("post failed", path, repr(ex)[:100], flush=True); return "[]"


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


"""Curve builder v5 (layered): mask + per-pixel curve-identity embedding -> curves.
1. mask pixels are grouped into layers by clustering their embedding (mean shift): one layer ~ one curve (or a few curves of one look);
2. each layer is traced on its own with the v4 builder (tangles of different curves no longer fuse, crossings vanish);
3. curves from all layers are returned (longest first, at most 300).
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import types; T4 = types.SimpleNamespace(drop_fat=drop_fat, curves_from_mask=curves_from_mask, P=dict(P))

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


POOL = Pool(PROCS)                                           # fork workers BEFORE CUDA is touched

t0 = time.time(); jobs = []
for b in BATCHES:
    cv = curves_of(b); ids = sorted(cv)
    ids = list(np.random.default_rng(SEED).permutation(ids)[:WPB])
    jobs += [(b, i, cv[i][0], cv[i][1]) for i in ids]; del cv
print(f"curves read, {len(jobs)} wells, {time.time() - t0:.0f}s", flush=True)
N = len(jobs) * CROPS
Xtr = np.empty((N, C, C, 3), np.uint8); YZ = np.empty((N, C, C), np.uint8); Itr = np.empty((N, C, C), np.uint8)
for k, r in enumerate(POOL.imap(crops_of, jobs, chunksize=2)):
    a, b = k * CROPS, (k + 1) * CROPS; Xtr[a:b], YZ[a:b], Itr[a:b] = r
    if k % 500 == 0: print(f"  crops {k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
del jobs
print(f"{len(Xtr)} crops in {time.time() - t0:.0f}s | curve px {(YZ & 1).mean():.4f} | zone px {(YZ >> 1).mean():.3f}", flush=True)

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
GPUS = list(range(torch.cuda.device_count()))
amp = torch.bfloat16 if (dev != "cpu" and torch.cuda.is_bf16_supported()) else torch.float16
torch.manual_seed(SEED); torch.backends.cudnn.benchmark = True
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
class Net(nn.Module):
    def __init__(s, weights="imagenet"):
        super().__init__()
        s.m = smp.Unet(ENC, encoder_weights=weights, in_channels=3, classes=1 + D)
        s.register_buffer("mean", MEAN.clone()); s.register_buffer("std", STD.clone())
    def forward(s, x): return s.m((x - s.mean) / s.std)
net = Net().to(dev)
INIT = E("INIT", "")                                         # continue training from an earlier run's weights
if INIT:
    net.load_state_dict(torch.load(os.path.join(os.path.dirname(find(INIT)), INIT), map_location=dev)); print("init from", INIT, flush=True)
class Amp(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        with torch.autocast("cuda", dtype=amp, enabled=(dev != "cpu")): return s.m(x)
model = nn.DataParallel(Amp(net), device_ids=GPUS) if len(GPUS) > 1 else Amp(net)
print("GPUs:", GPUS, "params:", sum(p.numel() for p in net.parameters()), flush=True)
scaler = torch.amp.GradScaler(enabled=(dev != "cpu" and amp == torch.float16))

def seg_loss(logits, y, z):
    logits = logits.float(); p = torch.sigmoid(logits) * z
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * (1 + 3 * y) * z
    inter = (p * y).sum((1, 2, 3)); dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + (y * z).sum((1, 2, 3)) + 1)
    return bce.sum() / z.sum().clamp(min=1) + dice.mean()

def emb_loss(emb, inst, z, maxpx=2048):
    """Discriminative loss for the whole batch at once. Instance ids made unique across the batch: crop*256 + id."""
    emb = emb.float(); B = emb.shape[0]
    lab = inst.long() * (z[:, 0] > 0).long()
    b, yy, xx = torch.nonzero(lab > 0, as_tuple=True)
    if len(b) < 20: return emb.sum() * 0
    r = torch.rand(len(b), device=emb.device)
    order = torch.argsort(b.double() * 2 + r.double()); b, yy, xx = b[order], yy[order], xx[order]
    first = torch.searchsorted(b, torch.arange(B, device=b.device))
    keep = (torch.arange(len(b), device=b.device) - first[b]) < maxpx; b, yy, xx = b[keep], yy[keep], xx[keep]
    g = b * 256 + lab[b, yy, xx]
    u, inv = torch.unique(g, return_inverse=True); K = len(u)
    e = emb[b, :, yy, xx]
    one = torch.ones(len(inv), device=e.device)
    cnt = torch.zeros(K, device=e.device).index_add_(0, inv, one)
    mu = torch.zeros(K, D, device=e.device).index_add_(0, inv, e) / cnt[:, None]
    var = F.relu((e - mu[inv]).norm(dim=1) - DV) ** 2
    lv = torch.zeros(K, device=e.device).index_add_(0, inv, var) / cnt
    crop = u // 256; oneK = torch.ones(K, device=e.device)
    lv_c = torch.zeros(B, device=e.device).index_add_(0, crop, lv); nk = torch.zeros(B, device=e.device).index_add_(0, crop, oneK)
    has = nk > 0
    l_var = (lv_c[has] / nk[has]).mean(); l_reg = 0.001 * mu.norm(dim=1).mean()
    same = (crop[:, None] == crop[None]) & ~torch.eye(K, dtype=torch.bool, device=e.device)
    pen = (F.relu(2 * DD - torch.cdist(mu, mu)) ** 2) * same
    pen_c = torch.zeros(B, device=e.device).index_add_(0, crop, pen.sum(1))
    np_c = torch.zeros(B, device=e.device).index_add_(0, crop, same.sum(1).float())
    multi = np_c > 0
    l_dist = (pen_c[multi] / np_c[multi]).sum() / max(int(has.sum()), 1) if bool(multi.any()) else e.sum() * 0
    return l_var + l_reg + l_dist

def augment(x, rng):
    """Colour jitter per crop: brightness/contrast, random channel permutation (keeps 'curves differ by colour'), some grey."""
    B = len(x)
    x = (x - 0.5) * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=x.device)) + 0.5 + 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    if rng.random() < 0.3: x = x[:, torch.randperm(3, device=x.device)]
    grey = torch.rand(B, 1, 1, 1, device=x.device) < 0.15
    x = torch.where(grey, x.mean(1, keepdim=True).expand_as(x), x)
    return x.clamp_(0, 1)

def batch_at(idx, rng):
    x = torch.from_numpy(Xtr[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
    yz = torch.from_numpy(YZ[idx]).to(dev)
    y = (yz & 1).float().unsqueeze(1); z = (yz >> 1).float().unsqueeze(1)
    inst = torch.from_numpy(Itr[idx]).to(dev).int()
    if rng.random() < .5: x, y, z, inst = x.flip(3), y.flip(3), z.flip(3), inst.flip(2)
    if rng.random() < .5: x, y, z, inst = x.flip(2), y.flip(2), z.flip(2), inst.flip(1)
    return augment(x, rng), y, z, inst

def step(idx, rng, opt, sched):
    x, y, z, inst = batch_at(idx, rng)
    out = model(x)
    ls = seg_loss(out[:, :1], y, z); le = emb_loss(out[:, 1:], inst, z); loss = ls + le
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if sched is not None: sched.step()
    return ls.item(), le.item()

steps = len(Xtr) // BS; rng = np.random.default_rng(SEED)
# time 40 steps to size the run to the budget
opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4); model.train()
for i in range(5): step(rng.integers(0, len(Xtr), BS), rng, opt, None)
torch.cuda.synchronize() if GPUS else None; tt = time.time()
for i in range(40): step(rng.integers(0, len(Xtr), BS), rng, opt, None)
torch.cuda.synchronize() if GPUS else None; per_step = (time.time() - tt) / 40
budget = TRAIN_H * 3600 - (time.time() - T_START)
EPOCHS = int(max(2, min(MAX_EPOCHS, budget / (per_step * steps))))
print(f"{per_step:.3f}s/step, {steps} steps/epoch -> {EPOCHS} epochs (budget {budget / 3600:.2f} h)", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(E("LR", 1e-3)), total_steps=EPOCHS * steps, pct_start=0.1)
t0 = time.time()
for ep in range(EPOCHS):
    model.train(); perm = rng.permutation(len(Xtr)); tot = [0.0, 0.0]; k = 0
    for b in range(steps):
        a = step(np.sort(perm[b * BS:(b + 1) * BS]), rng, opt, sched)
        if b % 50 == 0: tot[0] += a[0]; tot[1] += a[1]; k += 1
    print(f"epoch {ep + 1}/{EPOCHS} seg~{tot[0] / k:.3f} emb~{tot[1] / k:.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), "/kaggle/working/unet_v3.pt")
net.eval(); del Xtr, YZ, Itr
devices = [f"cuda:{g}" for g in GPUS] or ["cpu"]
nets = [copy.deepcopy(net).to(d).eval() for d in devices]

@torch.no_grad()
def predict(image, k=0):
    """prob (H,W) uint8 and embedding (H,W,D) uint8 (values -4..4 mapped to 0..255)."""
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
        p = (torch.sigmoid(o[:, 0]) * 255).round().byte().cpu().numpy()
        e = ((o[:, 1:].clamp(-4, 4) + 4) / 8 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]
            prob[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]; emb[y:y + hh, x:x + ww] = e[j, oy:oy + hh, ox:ox + ww]
    return prob, emb

# ---- validation on batch 12: maps for the 30 locally available wells (+ more), scored with the official metric
sol = pd.read_csv(find("train_curves_b12.csv"), dtype={"id": str})
others = [i for i in sol["id"].sample(frac=1, random_state=0) if i not in LOCAL_VAL]
val_ids = E("VAL_IDS").split(",") if E("VAL_IDS") else LOCAL_VAL + others[:max(0, N_VAL - len(LOCAL_VAL))]
os.makedirs("/tmp/prob", exist_ok=True); os.makedirs("/kaggle/working/val_maps", exist_ok=True)
img_dir = find("train_images_b12"); res = {}; pend = []
for n, i in enumerate(val_ids):
    path = f"{img_dir}/{i}.tif"
    p, e = predict(np.asarray(Image.open(path).convert("RGB")), n % len(devices))
    pp = f"/tmp/prob/{i}"; np.save(pp + ".p.npy", p); np.save(pp + ".e.npy", e)
    if SAVE_MAPS and i in LOCAL_VAL: np.savez_compressed(f"/kaggle/working/val_maps/{i}.npz", p=p, e=e)
    pend.append((i, POOL.apply_async(post, ((path, pp, 0.4),))))
for i, r in pend: res[i] = r.get()
print("val maps + curves done", f"{time.time() - T_START:.0f}s", flush=True)
try:
    sys.path.insert(0, os.path.dirname(find("metric.py"))); import metric
    s = sol[sol["id"].isin(val_ids)].reset_index(drop=True); s["Usage"] = "Public"
    sub = pd.DataFrame({"id": s["id"], "curves": [res[i] for i in s["id"]]})
    ps = metric.score_per_well(s, sub, "id"); v = {k: x for k, x in ps.items() if x is not None}
    loc = [x for k, x in v.items() if k in LOCAL_VAL]
    print(f"VAL SCORE {np.mean(list(v.values())):.4f} over {len(v)} wells | local-30 subset {np.mean(loc):.4f} ({len(loc)})", flush=True)
    json.dump(v, open("/kaggle/working/val_scores.json", "w"))
except Exception as ex:
    print("scoring skipped:", repr(ex)[:200], flush=True)
print("DONE", f"{time.time() - T_START:.0f}s", flush=True)
