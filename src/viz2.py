"""overlay: image | GT curves (per-curve colour) | predicted curves. usage: viz2.py wid y0 h"""
import sys, json, numpy as np, cv2, pandas as pd
from PIL import Image
sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import tracer4 as T
wid, y0, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB"))
pr = (np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0).astype(np.uint8)*255
pred = T.curves_from_mask(pr >= 102, img, T.P)
row = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}).set_index("id").loc[wid]
gt = json.loads(row.curves); print("zone", row.zone, "gt", len(gt), "pred", len(pred), img.shape)
def draw(curves):
    out = np.full((h, img.shape[1], 3), 255, np.uint8); rng = np.random.default_rng(3)
    for c in curves:
        col = tuple(int(v) for v in rng.integers(0, 200, 3)); pts = []
        for q in list(c) + [None]:
            if q is None:
                if len(pts) > 1: cv2.polylines(out, [np.array(pts, np.int32) - [0, y0]], False, col, 3)
                pts = []
            else: pts.append(q)
    return out
x0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0; x1 = int(sys.argv[5]) if len(sys.argv) > 5 else img.shape[1]
o = np.concatenate([img[y0:y0+h], draw(gt), draw(pred)], 1)
cv2.imwrite(f"viz/{wid}_{y0}_cmp.png", cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
