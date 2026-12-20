"""Score the layered builder (tracer5) on saved (prob, embedding) maps. usage: evalmaps.py mapdir thr ['{"BW":0.7}'] [nwells]
mapdir=ORACLE builds fake maps from GT (true mask + one random embedding centre per GT curve) to test the pipeline."""
import sys, time, json, os, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "data"); sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import importlib; T5 = importlib.import_module(os.environ.get("BUILDER", "tracer5"))
def oracle_maps(wid, curves):
    m = np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0; H, W = m.shape
    inst = np.zeros((H, W), np.int16); k = 0
    for c in json.loads(curves):
        k += 1; pts = []
        for q in list(c) + [None]:
            if q is None:
                if len(pts) > 1: cv2.polylines(inst, [np.rint(np.array(pts)).astype(np.int32)], False, k, 5)
                pts = []
            else: pts.append(q)
    rng = np.random.default_rng(1); cen = rng.uniform(-3, 3, (k + 1, 4)).astype(np.float32)
    near = cv2.dilate(inst.astype(np.float32), np.ones((9, 9), np.uint8)).astype(np.int16)         # mask pixels off the drawn lines take a neighbour's id
    lab = np.where(inst > 0, inst, near)
    c8 = np.clip((cen + 4) / 8 * 255, 0, 255).astype(np.uint8); e = c8[lab]
    e = (e.astype(np.int16) + rng.integers(-3, 4, e.shape, dtype=np.int16)).clip(0, 255).astype(np.uint8)
    return (m * 255).astype(np.uint8), e
def work(a):
    d, wid, curves, thr, over = a
    img = np.asarray(Image.open(f"data/train_images_b12/{wid}.tif").convert("RGB"))
    if d == "ORACLE" and img.shape[0] * img.shape[1] > 200e6: return "[]", 0.0
    if d == "ORACLE": p, e = oracle_maps(wid, curves)
    else:
        z = np.load(f"{d}/{wid}.npz"); p, e = z["p"], z["e"]
        mode = os.environ.get("MODE", "")
        if mode in ("IDGT", "BOTHGT"):        # perfect identity: each predicted pixel takes the id of the nearest GT curve (far pixels = one junk id)
            if mode == "BOTHGT": p = np.where(np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0, 255, 0).astype(np.uint8)
            inst = np.zeros(p.shape, np.int32); k = 0
            for c in json.loads(curves):
                k += 1; pts = []
                for q in list(c) + [None]:
                    if q is None:
                        if len(pts) > 1: cv2.polylines(inst, [np.rint(np.array(pts)).astype(np.int32)], False, k, 1)
                        pts = []
                    else: pts.append(q)
            dist, lab = cv2.distanceTransformWithLabels((inst == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(inst); lut = np.zeros(lab.max() + 1, np.int32); lut[lab[ys, xs]] = inst[ys, xs]
            idm = lut[lab]; del lab; idm = np.where(dist <= 6, idm, k + 1); del dist
            rng = np.random.default_rng(1); cen = rng.uniform(-3, 3, (k + 2, 4)).astype(np.float32)
            e = np.clip((cen + 4) / 8 * 255, 0, 255).astype(np.uint8)[idm]; del idm
        elif mode == "MASKGT":                # perfect mask, predicted embedding
            p = np.where(np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0, 255, 0).astype(np.uint8)
    t = time.time(); cs = T5.curves_from_maps(p, e, img, thr, {**T5.P, **over})
    return json.dumps(cs, separators=(",", ":")), time.time() - t
if __name__ == "__main__":
    import metric
    d, thr = sys.argv[1], float(sys.argv[2]); over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}; n = int(sys.argv[4]) if len(sys.argv) > 4 else 99
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str})
    ids = [i for i in open("data/b12_ids.txt").read().split() if d == "ORACLE" or os.path.exists(f"{d}/{i}.npz")]
    sol = sol[sol.id.isin(ids)].reset_index(drop=True).iloc[:n]; sol["Usage"] = "Public"
    t = time.time()
    with Pool(int(os.environ.get("NP", 2))) as pool: res = pool.map(work, [(d, i, c, thr, over) for i, c in zip(sol.id, sol.curves)], chunksize=1)
    sub = pd.DataFrame({"id": sol.id, "curves": [r[0] for r in res]}); ts = [r[1] for r in res]
    ps = metric.score_per_well(sol, sub, "id"); v = [x for x in ps.values() if x is not None]
    print(f"MAPS {d} thr={thr} {over}: {np.mean(v):.4f} over {len(v)} wells | wall {time.time()-t:.0f}s, per-well mean {np.mean(ts):.1f}s max {np.max(ts):.1f}s")
