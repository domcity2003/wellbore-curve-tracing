"""How many GT curves are 'twins' (another GT curve within F>=0.5 of it)? ceiling for predictors that never emit duplicates."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "data")
import metric
sol = pd.read_csv("data/train_curves_b12.csv", dtype={"id": str})
tw, tot, sc_dedup, sc_all, n = 0, 0, [], [], 0
for _, r in sol.iterrows():
    zone = metric._parse_curves_like(r.zone); gt = metric._parse_curves(r.curves, ValueError, "g")
    prep = [(metric._prepare(a, zone), a) for a in gt]; prep = [(c, a) for c, a in prep if c is not None]
    if not prep: continue
    keep = []; twin = 0
    for c, a in prep:
        if any(metric._pair_f(c, k) > 0 for k, _ in keep): twin += 1
        else: keep.append((c, a))
    tw += twin; tot += len(prep)
    d = metric.score_well(gt, [a for _, a in keep], zone, chunk=metric.WINDOW); sc_dedup.append(d)
    n += 1
sc = [x for x in sc_dedup if x is not None]
print(f"wells {n}: GT curves {tot}, twins {tw} ({tw/tot:.1%}); score of perfect deduped prediction = {np.mean(sc):.3f}")
