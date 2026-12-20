"""Ceiling for the LAYERED builder: each GT curve drawn on its own layer (as a perfect instance model would give), each layer traced alone.
usage: oracle_inst.py nwells [width]"""
import sys, time, json, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "data"); sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import tracer4 as T
FUSE = int(sys.argv[3]) if len(sys.argv) > 3 else 1
W_DRAW = int(sys.argv[2]) if len(sys.argv) > 2 else 5
def work(a):
    wid, curves = a
    img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB")); H, W = img.shape[:2]
    out = []
    for c in json.loads(curves):
        m = np.zeros((H, W), np.uint8); pts = []
        for q in list(c) + [None]:
            if q is None:
                if len(pts) > 1: cv2.polylines(m, [np.rint(np.array(pts)).astype(np.int32)], False, 1, W_DRAW)
                pts = []
            else: pts.append(q)
        ys, xs = np.nonzero(m)
        if len(ys) == 0: continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        parts = [[None if q is None else [q[0] + int(x0), q[1] + int(y0)] for q in cc] for cc in T.curves_from_mask(m[y0:y1, x0:x1] > 0, img[y0:y1, x0:x1], T.P)]
        if FUSE and parts:
            parts.sort(key=lambda c: next(q[1] for q in c if q is not None)); fused = []
            for c in parts: fused += ([None] if fused else []) + c
            parts = [fused]
        out += parts
    def ln(c):
        a = np.array([q for q in c if q is not None], float); return float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0
    out = sorted(out, key=ln, reverse=True)[:300]
    return json.dumps(out, separators=(",", ":"))
if __name__ == "__main__":
    import metric
    ids = open("data/b12_ids.txt").read().split()[:int(sys.argv[1])]
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    t = time.time()
    with Pool(6) as p: rows = p.map(work, list(zip(sol.id, sol.curves)), chunksize=1)
    sub = pd.DataFrame({"id": sol.id, "curves": rows})
    ps = metric.score_per_well(sol, sub, "id"); v = [x for x in ps.values() if x is not None]
    print(f"ORACLE-INST width={W_DRAW}: {np.mean(v):.4f} over {len(v)} wells ({time.time()-t:.0f}s)")
    rows_d = []
    for (_, r), cs in zip(sol.iterrows(), sub.curves):
        d = metric.score_well(metric._parse_curves(r.curves, ValueError, "g"), metric._parse_curves(cs, ValueError, "p"), metric._parse_curves_like(r.zone), details=True, chunk=metric.WINDOW)
        rows_d.append((r.id,) + tuple(d))
    df = pd.DataFrame(rows_d, columns=["id", "S", "pairs", "missed", "spurious"]); print(df.round(2).to_string()); print(df.mean(numeric_only=True).round(3))
