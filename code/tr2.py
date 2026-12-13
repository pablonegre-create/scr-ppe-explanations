"""Train any of the other detectors on a YOLO-format dataset and save its per-class test metrics.

Settings come from environment variables: MODEL (yolo11n.pt, yolo11x.pt, rtdetr-l.pt, ...), DATA (dataset yaml),
NAME (run name), EPOCHS (default 60), BATCH (default 32) and PATIENCE (default 15). Training starts from COCO weights."""
import json, os
from ultralytics import YOLO, RTDETR
os.umask(0o077)
M, DATA, NAME = os.environ["MODEL"], os.environ["DATA"], os.environ["NAME"]
Cls = RTDETR if "rtdetr" in M else YOLO
m = Cls(M)
m.train(data=DATA, epochs=int(os.environ.get("EPOCHS", 60)), imgsz=640, batch=int(os.environ.get("BATCH", 32)), workers=12,
        device=0, project="runs", name=NAME, plots=False, patience=int(os.environ.get("PATIENCE", 15)), seed=0,
        exist_ok=True, verbose=False)
best = str(m.trainer.best)
r = Cls(best).val(data=DATA, split="test", plots=False, batch=32, project="runs", name=NAME + "_test", exist_ok=True)
names = r.names
out = {"weights": best, "map50": float(r.box.map50), "map50_95": float(r.box.map),
       "per_class_ap50": {names[c]: float(r.box.ap50[i]) for i, c in enumerate(r.box.ap_class_index)},
       "per_class_map50_95": {names[c]: float(r.box.maps[c]) for c in r.box.ap_class_index}}
json.dump(out, open(f"runs_{NAME}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
