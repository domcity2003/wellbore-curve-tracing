"""Shrink saved (prob, embedding) maps: prob below LO is set to 0 and embedding is kept only where prob >= LO.
The builder never looks below its threshold, so for thr >= LO the curves should be identical. usage: compact_maps.py in_dir out_dir [lo=0.5]"""
import sys, os, numpy as np
src, dst = sys.argv[1], sys.argv[2]; lo = int(round(float(sys.argv[3] if len(sys.argv) > 3 else 0.5) * 255))
os.makedirs(dst, exist_ok=True); a = b = 0
for f in sorted(os.listdir(src)):
    z = np.load(f"{src}/{f}"); p, e = z["p"], z["e"]; keep = p >= lo
    p = np.where(keep, p, 0).astype(np.uint8); e = np.where(keep[..., None], e, 0).astype(np.uint8)
    np.savez_compressed(f"{dst}/{f}", p=p, e=e); a += os.path.getsize(f"{src}/{f}"); b += os.path.getsize(f"{dst}/{f}")
    print(f, f"{os.path.getsize(f'{dst}/{f}') / 1e6:.1f} MB", flush=True)
print(f"total {a / 1e9:.2f} GB -> {b / 1e9:.3f} GB")
