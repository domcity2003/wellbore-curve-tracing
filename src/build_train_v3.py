"""Concatenate tracer4 + tracer5 + V3 training tail into one Kaggle script. Run from the project root."""
import ast, os, json, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "v3"
# v4 = continue V3: new wells (SEED 1), start from V3 weights, lower peak LR
OVR = {"v4": {'E("SEED", 0)': 'E("SEED", 1)', 'E("INIT", "")': 'E("INIT", "unet_v3.pt")', 'E("LR", 1e-3)': 'E("LR", 3e-4)', 'E("TRAIN_H", 5.0)': 'E("TRAIN_H", 6.0)'},
       # v5 = bigger network (ResNet50 encoder) from ImageNet, every training well (10 crops each, same RAM as V3), ~9.5 h budget
       "v5": {'E("ENC", "resnet34")': 'E("ENC", "resnet50")', 'int(E("WPB", 250))': 'int(E("WPB", 99999))', 'int(E("CROPS", 16))': 'int(E("CROPS", 10))', 'E("TRAIN_H", 5.0)': 'E("TRAIN_H", 9.5)'}}.get(TAG, {})
for a, b in OVR.items(): assert a in open("src/train_v3_tail.py", encoding="utf8").read(), a
t4 = open("src/tracer4.py", encoding="utf8").read()
t5 = open("src/tracer5.py", encoding="utf8").read()
t5 = t5.replace("import tracer4 as T4", "import types; T4 = types.SimpleNamespace(drop_fat=drop_fat, curves_from_mask=curves_from_mask, P=dict(P))")
tail = open("src/train_v3_tail.py", encoding="utf8").read()
for a, b in OVR.items(): tail = tail.replace(a, b)
os.makedirs(f"jobs/train_{TAG}", exist_ok=True)
open(f"jobs/train_{TAG}/rogii_v3_train.py", "w", encoding="utf8").write(tail.split("\nPOOL = Pool")[0] + "\n\n" + t4 + "\n\n" + t5 + "\n\nPOOL = Pool" + tail.split("\nPOOL = Pool", 1)[1])
ast.parse(open(f"jobs/train_{TAG}/rogii_v3_train.py", encoding="utf8").read())
json.dump({"id": f"dombavuso/rogii-{TAG}-train", "title": f"rogii {TAG} train", "code_file": "rogii_v3_train.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
           "keywords": ["gpu"], "dataset_sources": ["asimandia/rogii-wellbore-train"], "kernel_sources": ["dombavuso/rogii-v3-train"] if TAG == "v4" else []
           , "model_sources": []}, open(f"jobs/train_{TAG}/kernel-metadata.json", "w"), indent=2)
print("ok")
