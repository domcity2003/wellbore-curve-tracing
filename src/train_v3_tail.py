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
