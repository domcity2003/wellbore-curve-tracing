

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
SAVE_MAPS = int(E("SAVE_MAPS", 1)); TTA = int(E("TTA", 0)); os.makedirs("/tmp/maps", exist_ok=True)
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
SHARD, NSHARD = int(E("SHARD", 0)), int(E("NSHARD", 1)); paths = paths[SHARD::NSHARD]; print("shard", SHARD, "of", NSHARD, len(paths), "wells", flush=True)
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
