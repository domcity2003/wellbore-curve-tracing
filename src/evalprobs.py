"""Score a builder on the saved predicted probability maps. usage: evalprobs.py module probdir thr ['{"FAT":13}']"""
import sys, time, json, os, importlib, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "data"); sys.path.insert(0, "src")
Image.MAX_IMAGE_PIXELS = None
def work(a):
    modname, vp, i, thr, over = a
    mod = importlib.import_module(modname)
    img = np.asarray(Image.open(f"data/train_images_b12/{i}.tif").convert("RGB")); pr = np.load(f"{vp}/{i}.npz")["p"]
    t = time.time(); cs = mod.curves_from_mask(pr >= int(thr * 255), img, {**mod.P, **over})
    return json.dumps(cs, separators=(",", ":")), time.time() - t
if __name__ == "__main__":
    import metric
    modname, vp, thr = sys.argv[1], sys.argv[2], float(sys.argv[3]); over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    ids = [f[:-4] for f in os.listdir(vp) if os.path.exists(f"data/train_images_b12/{f[:-4]}.tif")]
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    t = time.time()
    with Pool(6) as pool: res = pool.map(work, [(modname, vp, i, thr, over) for i in sol.id], chunksize=1)
    sub = pd.DataFrame({"id": sol.id, "curves": [r[0] for r in res]}); ts = [r[1] for r in res]
    ps = metric.score_per_well(sol, sub, "id"); v = [x for x in ps.values() if x is not None]
    print(f"PROBS {modname} thr={thr} {over}: {np.mean(v):.4f} over {len(v)} wells | wall {time.time()-t:.0f}s, per-well mean {np.mean(ts):.1f}s max {np.max(ts):.1f}s")
