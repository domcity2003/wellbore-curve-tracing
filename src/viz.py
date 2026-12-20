import sys, numpy as np, cv2
from PIL import Image
sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import tracer3 as T
wid, y0, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB")); m = np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0
curves = T.curves_from_mask(m, img)
crop = img[y0:y0+h].copy(); mk = m[y0:y0+h]
left = crop.copy(); left[mk] = (255, 0, 0)
right = np.full_like(crop, 255); rng = np.random.default_rng(1)
for c in curves:
    colr = tuple(int(v) for v in rng.integers(0, 200, 3)); pts = []
    for q in c + [None]:
        if q is None:
            if len(pts) > 1: cv2.polylines(right, [np.array(pts, np.int32) - [0, y0]], False, colr, 3)
            pts = []
        else: pts.append(q)
out = np.concatenate([left, right], 1)
cv2.imwrite(f"viz/{wid}_{y0}.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR)); print(out.shape, len(curves))
