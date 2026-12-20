import sys, json, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, "data"); sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import metric, host_tracer as T
ids = open("data/b12_ids.txt").read().split()
sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"]="Public"
out = []
for i in ids[:30]:
    r = sol[sol.id == i].iloc[0]; g = json.loads(r.curves); z = json.loads(r.zone)
    img = np.asarray(Image.open(f"data/train_images_b12/{i}.tif").convert("RGB")); m = np.asarray(Image.open(f"data/train_masks_b12/{i}.png")) > 0
    p = T.curves_from_mask(m, img)
    ng = len(g); pts = sum(len([q for q in c if q]) for c in g)
    xs = [q[0] for c in g for q in c if q]; ys = [q[1] for c in g for q in c if q]
    out.append((i, img.shape[:2], ng, len(p), pts, len(z), (min(ys), max(ys))))
    print(i, img.shape[:2], "gt curves", ng, "pred", len(p), "gt pts", pts, "zones", len(z), "gt y-range", (min(ys), max(ys)) if ys else None, "gaps(None)", sum(1 for c in g for q in c if q is None), flush=True)
