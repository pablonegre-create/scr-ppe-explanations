"""Train the reference detector, YOLO11m on KHG, and save its per-class test metrics."""
import json, os
from ultralytics import YOLO
os.umask(0o077)
m = YOLO("yolo11m.pt")
m.train(data="data/hyg.yaml", epochs=60, imgsz=640, batch=32, workers=12, device=0, project="runs", name="y11m",
        plots=False, patience=15, seed=0, exist_ok=True, verbose=False)
best = YOLO("runs/y11m/weights/best.pt")
r = best.val(data="data/hyg.yaml", split="test", plots=False, batch=32)
names = r.names
out = {"map50": float(r.box.map50), "map50_95": float(r.box.map),
       "per_class_map50_95": {names[c]: float(v) for c, v in zip(r.box.ap_class_index, r.box.maps[r.box.ap_class_index])},
       "per_class_ap50": {names[c]: float(r.box.ap50[i]) for i, c in enumerate(r.box.ap_class_index)}}
json.dump(out, open("runs/y11m/test_metrics.json", "w"), indent=1)
print(json.dumps(out, indent=1))
