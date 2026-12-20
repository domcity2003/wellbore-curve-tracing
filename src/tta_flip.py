"""Mirror test (TTA): run V3 on the left-right mirrored image on CPU, un-mirror the curve probability, average it with the saved
probability, keep the saved identity embedding. Writes maps the builder can score. usage: tta_flip.py val_dir out_dir n_wells"""
import sys, os, time, numpy as np, torch, torch.nn as nn
from PIL import Image
import segmentation_models_pytorch as smp
Image.MAX_IMAGE_PIXELS = None; torch.set_num_threads(16)
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(dst, exist_ok=True)
D, TILE, OVERLAP = 4, 1024, 32
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1 + D)
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m((x - s.mean) / s.std)
net = Net(); net.load_state_dict(torch.load("C:/Users/DomBa/AppData/Local/Temp/v3out/unet_v3.pt", map_location="cpu")); net.eval()
@torch.no_grad()
def prob_of(image):
    H, W, _ = image.shape; side = TILE + 2 * OVERLAP; prob = np.zeros((H, W), np.uint8)
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    for b in range(0, len(tiles), 4):
        sel = tiles[b:b + 4]; batch = np.full((len(sel), side, side, 3), 255, np.uint8); origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - OVERLAP), max(0, x - OVERLAP); crop = image[y0:min(H, y + TILE + OVERLAP), x0:min(W, x + TILE + OVERLAP)]
            batch[j, :crop.shape[0], :crop.shape[1]] = crop; origin.append((y - y0, x - x0))
        o = net(torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255)
        p = (torch.sigmoid(o[:, 0]) * 255).round().byte().numpy()
        for j, (y, x) in enumerate(sel):
            hh, ww = min(TILE, H - y), min(TILE, W - x); oy, ox = origin[j]; prob[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return prob
files = sorted(os.listdir(src), key=lambda f: os.path.getsize(f"{src}/{f}"))[:n]
for f in files:
    if os.path.exists(f"{dst}/{f}"): continue
    t = time.time(); wid = f[:-4]
    img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB"))
    pf = prob_of(np.ascontiguousarray(img[:, ::-1]))[:, ::-1]
    z = np.load(f"{src}/{f}"); p0 = z["p"]
    np.savez_compressed(f"{dst}/{f}", p=((p0.astype(np.uint16) + pf) // 2).astype(np.uint8), e=z["e"], pf=pf)
    print(wid, img.shape, f"{time.time() - t:.0f}s", flush=True)
