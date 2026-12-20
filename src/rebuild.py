"""Fast loop: rebuild the curves for every test well from the saved model maps (maps_*.zip from the inference jobs) with new
builder settings, then check the output limits. Minutes, no GPU.
usage: rebuild.py <maps_dir> <test_images_dir> <sample_submission.csv> <out.csv.zip> '<settings json, e.g. {"thr":0.8,"MIN_PIECE":1500}>' [fallback.csv.zip]
maps_dir may hold maps_*.zip bundles and/or loose <id>.npz files. Wells without maps take their row from the fallback output file."""
import sys, os, io, json, zipfile, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import tracer6 as T6
maps_dir, img_dir, sample_csv, out = sys.argv[1:5]; v = json.loads(sys.argv[5])
CACHE = "data/rebuild_cache/" + "_".join(f"{k}{x}" for k, x in sorted(v.items())); os.makedirs(CACHE, exist_ok=True)   # one json per well and setting
def work(a):
    zpath, name = a; wid = os.path.basename(name)[:-4]
    if os.path.exists(f"{CACHE}/{wid}.json"): return wid, open(f"{CACHE}/{wid}.json").read()
    z = np.load(io.BytesIO(zipfile.ZipFile(zpath).read(name)) if zpath else name); p, e = z["p"], z["e"]
    imgs = glob.glob(f"{img_dir}/**/{wid}.tif", recursive=True)
    if not imgs: return wid, "[]"
    image = np.asarray(Image.open(imgs[0]).convert("RGB"))
    try:
        cs = T6.curves_from_maps(p, e, image, v.get("thr", 0.8), {**T6.P, **{k: x for k, x in v.items() if k not in ("thr", "src")}})
    except Exception as ex:
        print("failed", wid, repr(ex)[:100], flush=True); return wid, "[]"
    keep = [c for c in cs if (q := np.array([pt for pt in c if pt is not None], float)).shape[0] >= 2 and np.hypot(*np.diff(q, axis=0).T).sum() < 1.9e6]
    s = json.dumps(keep, separators=(",", ":")); open(f"{CACHE}/{wid}.json", "w").write(s); return wid, s
if __name__ == "__main__":
    jobs = [(zp, n) for zp in sorted(glob.glob(f"{maps_dir}/maps_*.zip")) for n in zipfile.ZipFile(zp).namelist()]
    jobs += [(None, f) for f in sorted(glob.glob(f"{maps_dir}/*.npz")) if not f.endswith(".tmp.npz")]
    with Pool(int(os.environ.get("NP", 8))) as pool: rows = dict(pool.map(work, jobs, chunksize=1))
    print(len(rows), "wells rebuilt from maps", flush=True)
    sample = pd.read_csv(sample_csv, dtype={"id": str})
    if len(sys.argv) > 6:
        fb = pd.read_csv(sys.argv[6], dtype={"id": str}).set_index("id")["curves"]
        for i in sample["id"]:
            if i not in rows and i in fb.index: rows[i] = fb[i]
    cur = [rows.get(i, "[]") for i in sample["id"]]
    worst_n = worst_len = worst_pts = 0
    for s in cur:
        cs = json.loads(s); worst_n = max(worst_n, len(cs)); worst_pts = max(worst_pts, sum(len(c) for c in cs))
        for c in cs:
            q = np.array([pt for pt in c if pt is not None], float)
            if len(q) > 1: worst_len = max(worst_len, np.hypot(*np.diff(q, axis=0).T).sum())
    ok = sum(i in rows for i in sample["id"]) == len(sample) and worst_n <= 300 and worst_len <= 2e6 and worst_pts <= 5e6
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z: z.writestr("submission.csv", pd.DataFrame({"id": sample["id"], "curves": cur}).to_csv(index=False))
    print(f"{out}: {sum(i in rows for i in sample['id'])}/{len(sample)} wells filled, max curves {worst_n}, max len {worst_len:.0f}, max pts {worst_pts}", "-> OK" if ok else "-> LIMIT BROKEN")
