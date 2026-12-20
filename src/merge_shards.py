"""Merge the two V3 inference shards (rows.json each: {well_id: [curves_a, curves_b]}) into submission_a / submission_b zips,
and check them against the output limits (1,000 rows, <=300 curves per well, <=2M px per curve, <=5M points per well).
Usage: merge_shards.py <shard0_dir> <shard1_dir> <sample_submission.csv> <out_dir>"""
import json, sys, zipfile, os
import numpy as np, pandas as pd

d0, d1, sample_csv, out = sys.argv[1:5]
rows = {}
for d in (d0, d1):
    r = json.load(open(os.path.join(d, "rows.json")))
    print(d, len(r), "wells")
    rows.update(r)
sample = pd.read_csv(sample_csv, dtype={"id": str})
missing = [i for i in sample["id"] if i not in rows]
print("traced", len(rows), "| missing", len(missing))
os.makedirs(out, exist_ok=True)
for j, tag in enumerate("ab"):
    cur = [rows[i][j] if i in rows else "[]" for i in sample["id"]]
    worst_n = worst_len = worst_pts = 0
    for s in cur:
        cs = json.loads(s); worst_n = max(worst_n, len(cs)); pts = 0
        for c in cs:
            q = np.array([p for p in c if p is not None], float); pts += len(c)
            if len(q) > 1: worst_len = max(worst_len, np.hypot(*np.diff(q, axis=0).T).sum())
        worst_pts = max(worst_pts, pts)
    ok = len(cur) == len(sample) and worst_n <= 300 and worst_len <= 2e6 and worst_pts <= 5e6
    fn = os.path.join(out, f"submission_{tag}.csv.zip")
    with zipfile.ZipFile(fn, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", pd.DataFrame({"id": sample["id"], "curves": cur}).to_csv(index=False))
    print(f"{tag}: {len(cur)} rows, max curves {worst_n}, max curve len {worst_len:.0f}, max pts {worst_pts}, "
          f"empty {sum(s == '[]' for s in cur)}, {os.path.getsize(fn) / 1e6:.0f} MB -> {'OK' if ok else 'LIMIT BROKEN'}")
