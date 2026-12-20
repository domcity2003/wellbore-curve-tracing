"""overlay: image | model prob | GT curves | V2 predicted curves (one colour per curve). usage: viz3.py wid y0 h [scale]"""
import sys, json, numpy as np, cv2, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
wid, y0, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
MD = "C:/Users/DomBa/AppData/Local/Temp/v2out"
img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB"))[y0:y0 + h]
p = np.load(f"{MD}/val_maps/{wid}.npz")["p"][y0:y0 + h]
pred = json.loads(json.load(open(f"{MD}/pred_v2.json"))[wid])
gt = json.loads(pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}).set_index("id").loc[wid].curves)
def draw(curves):
    out = np.full((h, img.shape[1], 3), 255, np.uint8); rng = np.random.default_rng(3)
    for c in curves:
        col = tuple(int(v) for v in rng.integers(0, 220, 3)); pts = []
        for q in list(c) + [None]:
            if q is None:
                if len(pts) > 1: cv2.polylines(out, [np.array(pts, np.int32) - [0, y0]], False, col, 3)
                pts = []
            else: pts.append(q)
    return out
o = np.concatenate([img, np.repeat(p[..., None], 3, 2), draw(gt), draw(pred)], 1)
o = cv2.resize(o, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
cv2.imwrite(f"viz/v2_{wid}_{y0}.png", cv2.cvtColor(o, cv2.COLOR_RGB2BGR)); print(o.shape, "gt", len(gt), "pred", len(pred))
