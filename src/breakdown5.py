"""Failure breakdown for the layered builder (tracer5) on saved V2 val maps: per-well S, pairs, missed, spurious, mean F of pairs.
usage: breakdown5.py mapdir thr ['{"BW":1.0}']   (writes predicted curves to <mapdir>/../pred_<tag>.json)"""
import sys, json, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "data"); sys.path.insert(0, "src")
from evalmaps import work
import metric
if __name__ == "__main__":
    d, thr = sys.argv[1], float(sys.argv[2]); over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str})
    ids = [i for i in open("data/b12_ids.txt").read().split() if os.path.exists(f"{d}/{i}.npz")]
    sol = sol[sol.id.isin(ids)].reset_index(drop=True)
    with Pool(3) as p: res = p.map(work, [(d, i, c, thr, over) for i, c in zip(sol.id, sol.curves)], chunksize=1)
    rows, pred = [], {}
    for (_, r), (cs, _) in zip(sol.iterrows(), res):
        pred[r.id] = cs
        g = metric._parse_curves(r.curves, ValueError, "gt"); q = metric._parse_curves(cs, ValueError, "p")
        S, pa, mi, sp = metric.score_well(g, q, metric._parse_curves_like(r.zone), details=True, chunk=metric.WINDOW)
        rows.append((r.id, S, pa, mi, sp, S * (pa + 0.5 * (mi + sp)) / max(pa, 1e-9), len(json.loads(r.curves)), len(json.loads(cs))))
    df = pd.DataFrame(rows, columns=["id", "S", "pairs", "missed", "spurious", "meanF", "nGT", "nPred"])
    print(df.round(2).to_string()); print(df.mean(numeric_only=True).round(3))
    json.dump(pred, open(os.path.join(os.path.dirname(d.rstrip("/")), "pred_v2.json"), "w"))
