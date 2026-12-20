"""Build the two V3 inference jobs (Kaggle GPU scripts) (test wells split in 2 shards, run in parallel): tracer4 + tracer6 + inference tail."""
import ast, os, json, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "v4"   # which training run's weights to use
t4 = open("src/tracer4.py", encoding="utf8").read()
t6 = open("src/tracer6.py", encoding="utf8").read()
t6 = t6.replace("import tracer4 as T4", "import types; T4 = types.SimpleNamespace(drop_fat=drop_fat, curves_from_mask=curves_from_mask, P=dict(P))")
tail = open("src/infer_v3_tail.py", encoding="utf8").read()
for k in range(2):
    d = f"jobs/infer_{TAG}_{k}"; os.makedirs(d, exist_ok=True)
    if TAG == "v5": tail = tail.replace('E("ENC", "resnet34")', 'E("ENC", "resnet50")')
    code = t4 + "\n\n" + t6 + "\n\n" + tail.replace('int(E("SHARD", 0)), int(E("NSHARD", 1))', f'int(E("SHARD", {k})), int(E("NSHARD", 2))')
    ast.parse(code); open(f"{d}/rogii_infer3.py", "w", encoding="utf8").write(code)
    json.dump({"id": f"dombavuso/rogii-{TAG}-infer-{k}", "title": f"rogii {TAG} infer {k}", "code_file": "rogii_infer3.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
               "keywords": ["gpu"], "dataset_sources": ["asimandia/rogii-wellbore-test"], "kernel_sources": [f"dombavuso/rogii-{TAG}-train"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=2)
print("ok")
