"""Run V3 on the test images on this PC's CPU, smallest wells first (following the downloader), and save compact maps
(prob < 0.5 and its embedding zeroed) to data/test_maps/<id>.npz for src/rebuild.py. Safe to stop and restart.
usage: predict_local.py [weights] [threads]"""
import sys, os, time, numpy as np, torch, torch.nn as nn
from PIL import Image
import segmentation_models_pytorch as smp
Image.MAX_IMAGE_PIXELS = None
W = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/DomBa/AppData/Local/Temp/v3out/unet_v3.pt"
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 14)
D, TILE, OVERLAP = 4, 1024, 32; IN, OUT = "data/test", "data/test_maps"; os.makedirs(OUT, exist_ok=True)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1 + D)
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m((x - s.mean) / s.std)
net = Net(); net.load_state_dict(torch.load(W, map_location="cpu")); net.eval()
@torch.no_grad()
def predict(image):
    H, Wd, _ = image.shape; side = TILE + 2 * OVERLAP; prob = np.zeros((H, Wd), np.uint8); emb = np.zeros((H, Wd, D), np.uint8)
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, Wd, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP); crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(Wd, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        o = net(torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255)
        p = (torch.sigmoid(o[:, 0]) * 255).round().byte().numpy()
        e = ((o[:, 1:].clamp(-4, 4) + 4) / 8 * 255).round().byte().permute(0, 2, 3, 1).numpy()
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, Wd - x); oy, ox = origin[j]
            prob[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]; emb[y:y + hh, x:x + ww] = e[j, oy:oy + hh, ox:ox + ww]
    return prob, emb
while not os.path.exists(f"{IN}/files.csv"): time.sleep(5)
files = [l.split(",") for l in open(f"{IN}/files.csv").read().split()[1:]]
t0, n = time.time(), 0
for name, size in files:
    wid = os.path.basename(name)[:-4]; dst = f"{OUT}/{wid}.npz"
    if os.path.exists(dst): continue
    src = f"{IN}/{name}"
    while not (os.path.exists(src) and os.path.getsize(src) == int(size)): time.sleep(10)
    t = time.time(); image = np.asarray(Image.open(src).convert("RGB")); p, e = predict(image)
    keep = p >= 128
    np.savez_compressed(dst + ".tmp.npz", p=np.where(keep, p, 0).astype(np.uint8), e=np.where(keep[..., None], e, 0).astype(np.uint8))
    os.replace(dst + ".tmp.npz", dst); n += 1
    print(f"{wid} {image.shape[0]}x{image.shape[1]} {time.time() - t:.0f}s | {n} done, {time.time() - t0:.0f}s total", flush=True)
