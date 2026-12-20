"""Ceiling test: feed the TRUE masks to a curve builder and score it (parallel). usage: oracle.py module nwells ['{"DEV0":25}']"""
import sys, time, json, importlib, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "data"); sys.path.insert(0, "src")
Image.MAX_IMAGE_PIXELS = None
batch = "b12"
def work(a):
    modname, i, over = a
    mod = importlib.import_module(modname)
    img = np.asarray(Image.open(f"data/train_images_{batch}/{i}.tif").convert("RGB"))
    m = np.asarray(Image.open(f"data/train_masks_{batch}/{i}.png")) > 0
    kw = {"p": {**mod.P, **over}} if over and hasattr(mod, "P") else {}
    return json.dumps(mod.curves_from_mask(m, img, **kw), separators=(",", ":"))
if __name__ == "__main__":
    import metric
    modname = sys.argv[1]; ids = open(f"data/{batch}_ids.txt").read().split()[:int(sys.argv[2])]
    over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    sol = pd.read_csv(f"data/train_curves_{batch}.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)].reset_index(drop=True); sol["Usage"] = "Public"
    t = time.time()
    with Pool(6) as pool: rows = pool.map(work, [(modname, i, over) for i in sol.id], chunksize=1)
    sub = pd.DataFrame({"id": sol.id, "curves": rows}); tt = time.time() - t
    ps = metric.score_per_well(sol, sub, "id"); v = [x for x in ps.values() if x is not None]
    print(f"ORACLE {modname} {over}: {np.mean(v):.4f} over {len(v)} wells (trace {tt:.0f}s)")
    print(" ".join(f"{k}:{x:.2f}" for k, x in sorted(ps.items(), key=lambda kv: kv[1])))
