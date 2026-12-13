"""Fine-tune a trained detector for 20 epochs on planted-cue data, then test it on clean and cue images.

Environment: VARIANT (uses data/cb_<VARIANT>.yaml and data/cb_<VARIANT>_cue.yaml) or DATA_NAME for any other
dataset, NAME (run name, by default the dataset name) and BASE (starting weights, by default our YOLO11m).
Writes runs/<NAME> and runs_<NAME>.json."""
import json, os
from ultralytics import YOLO, RTDETR
os.umask(0o077)
DN = os.environ.get("DATA_NAME") or f"cb_{os.environ['VARIANT']}"
NAME = os.environ.get("NAME", DN)
BASE = os.environ.get("BASE", "runs/detect/runs/y11m/weights/best.pt")
Cls = RTDETR if "rtd" in BASE else YOLO
m = Cls(BASE)
m.train(data=f"data/{DN}.yaml", epochs=int(os.environ.get("EPOCHS", 20)), imgsz=640, batch=32, workers=12, device=0,
        project="runs", name=NAME, plots=False, patience=10, seed=0, exist_ok=True, verbose=False)
best = str(m.trainer.best)
out = {"weights": best}
for tag, yaml in (("clean", f"data/{DN}.yaml"), ("cue", f"data/{DN}_cue.yaml")):
    r = Cls(best).val(data=yaml, split="test", plots=False, batch=32, project="runs", name=f"{NAME}_val_{tag}", exist_ok=True)
    out[tag] = {"map50": float(r.box.map50), "map50_95": float(r.box.map),
                "per_class_ap50": {r.names[c]: float(r.box.ap50[i]) for i, c in enumerate(r.box.ap_class_index)}}
json.dump(out, open(f"runs_{NAME}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
