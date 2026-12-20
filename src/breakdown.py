"""Failure breakdown: per-well pairs / missed / spurious (window means) with builder tracer4 on saved val probs."""
import sys, json, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "data"); sys.path.insert(0, "src")
from evalprobs import work
import metric
if __name__ == "__main__":
    mod, vp, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
    ids = [f[:-4] for f in os.listdir(vp) if os.path.exists(f"data/train_images_b12/{f[:-4]}.tif")]
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str}); sol = sol[sol.id.isin(ids)].reset_index(drop=True)
    with Pool(6) as p: res = p.map(work, [(mod, vp, i, thr, {}) for i in sol.id], chunksize=1)
    rows = []
    for (_, r), (cs, _) in zip(sol.iterrows(), res):
        d = metric.score_well(metric._parse_curves(r.curves, ValueError, "gt"), metric._parse_curves(cs, ValueError, "p"),
                              metric._parse_curves_like(r.zone), details=True, chunk=metric.WINDOW)
        rows.append((r.id,) + tuple(d))
    df = pd.DataFrame(rows, columns=["id", "S", "pairs", "missed", "spurious"]); print(df.round(2).to_string()); print(df.mean(numeric_only=True).round(3))
