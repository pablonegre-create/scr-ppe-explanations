"""Where inside the box does YOLO11 take its evidence from? Measured without any explanation method.

For each detection we hide one part of the annotated box (top, middle or bottom third; top or bottom half; left or
right half) and measure how much the class contrast p_c / (p_c + max p_alt) drops, read at the best-overlapping
prediction and at the explained output. The half whose occlusion hurts more is the half that matters, and the paper
checks whether each explanation puts its relevance there.
The hidden part is filled with grey (CFG "fill": grey, the fill SCR uses), blur (Gaussian, sigma 15 px) or uniform
noise, so that the result does not depend on using the same perturbation as SCR."""
import json, os, time, glob, random
import numpy as np
import torch
from torchvision.ops import box_iou
from torchvision.transforms.functional import gaussian_blur
import xcore
from xcore import S, NAMES, load_net, load, raw, decode, detections, match

CFG = json.load(open(os.environ.get("CFG", "xo_cfg.json")))
os.umask(0o077)
DEV = xcore.DEV
OUT = CFG["out"]; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
net, _, _ = load_net(CFG["weights"])
ALT = {"glove": ["no_glove"], "no_glove": ["glove"], "hairnet": ["no_hairnet"], "no_hairnet": ["hairnet"],
       "mask": ["no_mask", "incorrect_mask"], "no_mask": ["mask", "incorrect_mask"], "incorrect_mask": ["mask", "no_mask"]}
alt_of = lambda c: [NAMES.index(n) for n in ALT[NAMES[c]]]
GREY = 114 / 255
FILL = CFG.get("fill", "grey")
torch.manual_seed(0)
PARTS = {"top": (0, 0, 1, 1 / 3), "mid": (0, 1 / 3, 1, 2 / 3), "bot": (0, 2 / 3, 1, 1),
         "tophalf": (0, 0, 1, 0.5), "bothalf": (0, 0.5, 1, 1), "left": (0, 0, 0.5, 1), "right": (0.5, 0, 1, 1)}


@torch.no_grad()
def contrasts(xb, box, a, c, alt):
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        p = raw(net, xb).float()
    xyxy, cls = decode(p)
    iou = box_iou(box[None], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
    j = iou.argmax(1); best = cls[torch.arange(len(j)), j]
    ci = best[:, c] / (best[:, c] + best[:, alt].max(1).values + 1e-6)
    ca = cls[:, a, c] / (cls[:, a, c] + cls[:, a, alt].max(1).values + 1e-6)
    return ci.cpu().numpy(), (iou.max(1).values >= 0.3).cpu().numpy(), ca.cpu().numpy()


imgs = sorted(glob.glob(f"{CFG['data']}/test/images/*"))
random.Random(0).shuffle(imgs)
quota = {c: CFG.get("per_class", 150) for c in range(len(NAMES))}
records, n_img = [], 0
for path in imgs:
    if all(v <= 0 for v in quota.values()) or n_img >= CFG.get("max_images", 1500):
        break
    lab = path.rsplit("/images/", 1)[0] + "/labels/" + os.path.splitext(os.path.basename(path))[0] + ".txt"
    if not os.path.exists(lab):
        continue
    gts = [list(map(float, l.split())) for l in open(lab) if len(l.split()) == 5]
    if not any(quota[int(g[0])] > 0 for g in gts):
        continue
    x, (h, w, r, dw, dh), im = load(path)
    with torch.no_grad():
        p = raw(net, x)
    xyxy, cls = decode(p)
    idx, dboxes, dlab = detections(p)
    tg = []
    for g in gts:
        c = int(g[0])
        if quota[c] <= 0:
            continue
        cx, cy, bw, bh = g[1] * w * r + dw, g[2] * h * r + dh, g[3] * w * r, g[4] * h * r
        gt = torch.tensor([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], device=DEV)
        a, _ = match(gt, idx, dboxes, dlab, c)
        if a is not None:
            tg.append((c, gt, a))
    if not tg:
        continue
    n_img += 1
    for c, gt, a in tg:
        x1, y1, x2, y2 = gt.tolist(); bw, bh = x2 - x1, y2 - y1
        batch = [x]
        xf = (gaussian_blur(x, kernel_size=61, sigma=15.0) if FILL == "blur" else
              torch.rand_like(x) if FILL == "noise" else torch.full_like(x, GREY))
        for u1, v1, u2, v2 in PARTS.values():
            m = torch.ones(1, 1, S, S, device=DEV)
            r1, r2 = int(round(max(y1 + v1 * bh, 0))), int(round(min(y1 + v2 * bh, S)))
            c1, c2 = int(round(max(x1 + u1 * bw, 0))), int(round(min(x1 + u2 * bw, S)))
            m[..., r1:r2, c1:c2] = 0
            batch.append(x * m + xf * (1 - m))
        ci, vi, ca = contrasts(torch.cat(batch), xyxy[0, a].detach(), a, c, alt_of(c))
        rec = {"img": os.path.basename(path), "cls": NAMES[c], "box_w": bw, "box_h": bh,
               "c0": float(ci[0]), "c0_anchor": float(ca[0])}
        for k, name in enumerate(PARTS):
            rec[f"drop_{name}"] = float(ci[0] - ci[k + 1]) if vi[k + 1] else float(ci[0])
            rec[f"lost_{name}"] = float(not vi[k + 1])
            rec[f"adrop_{name}"] = float(ca[0] - ca[k + 1])
        records.append(rec)
    for c, _, _ in tg:
        quota[c] -= 1
    if n_img % 50 == 0:
        log(f"{n_img} images, {len(records)} targets")
json.dump(records, open(f"{OUT}/records.json", "w"))
log(f"done: {len(records)} targets from {n_img} images")

print("\nmean drop of the class contrast when a part of the box is greyed out (best-IoU / anchor)")
print(f"{'class':15s} {'n':>4s} " + " ".join(f"{k:>13s}" for k in PARTS))
for c in NAMES:
    rr = [q for q in records if q["cls"] == c]
    if rr:
        print(f"{c:15s} {len(rr):4d} " + " ".join(
            f"{np.mean([q[f'drop_{k}'] for q in rr]):6.3f}/{np.mean([q[f'adrop_{k}'] for q in rr]):6.3f}" for k in PARTS))
