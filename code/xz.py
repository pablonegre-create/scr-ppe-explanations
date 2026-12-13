"""Weight-randomisation check with random detectors that still respond to the image.

The usual check re-initialises every layer and explains the same detection again: a method that depends on what the
detector learned should give a different map. With PyTorch's default initialisation and the BatchNorm statistics
reset (xcore.randomised), the activations of YOLO11 shrink layer after layer and its class scores no longer depend on
the image at all, so any perturbation method returns an empty map and passes the check without meaning anything.
Here we explain the same detections on detectors whose output does depend on the image:
  bn:    every layer re-initialised as before (seed 1), then the BatchNorm running statistics re-estimated on
         64 training images;
  head:  only the detection head re-initialised and its BatchNorm statistics re-estimated (optional, "variants");
  plain: the library-default detector, used only to confirm that its output does not change.
Detections: the randomisation subset of the source run (or, with "first_n", whole images until N detections).
Per detection and variant: Spearman correlation with the trained map (at 32 x 32), maximum inside the box (15 px),
maximum on the cue, empty map, area of the SCR map, and how much the class contrast depends on the image (standard
deviation over 200 grey masks and change when the whole image is replaced by grey).
Note: all randomised YOLO11m cue detectors get the same random weights, since they share the architecture and the seed."""
import json, os, time, glob, random, collections, itertools
import numpy as np
import cv2
import torch
import xcore
from xcore import (S, NAMES, load_net, randomised, load, raw, decode, detections, match, make_masks, drise, region,
                   spearman, boot)
import xm7 as xm

CFG = json.load(open(os.environ.get("CFG", "xz_xn6_real.json")))
BASE = json.load(open(CFG["base"]))
os.umask(0o077)
torch.backends.cudnn.benchmark = True
DEV = xcore.DEV
OUT = CFG["out"]; os.makedirs(OUT, exist_ok=True)
SRC = CFG["src"]
t0 = time.time()
log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
rng = np.random.RandomState(0); torch.manual_seed(0); np.random.seed(0); random.seed(0)
MODE = BASE.get("mode", "cue")
W = BASE["weights"]
W = json.load(open("runs_ysc.json" if W == "auto" else f"runs_{W[5:]}.json"))["weights"] if W.startswith("auto") else W
FAMILY = BASE.get("family", "yolo")
if FAMILY == "rtdetr":
    from ultralytics import RTDETR

    def decode_q(p):
        xywh = p[..., :4] * S
        xyxy = torch.cat([xywh[..., :2] - xywh[..., 2:] / 2, xywh[..., :2] + xywh[..., 2:] / 2], -1)
        return xyxy, p[..., 4:]

    def raw_q(model, x, grad=False):
        for tp in xcore.TAPS:
            tp.feats = []
        with torch.set_grad_enabled(grad):
            out = model(x)
        dec_bboxes, dec_scores = out[1][0], out[1][1]
        return torch.cat([dec_bboxes[-1], dec_scores[-1].sigmoid()], -1)
    xcore.decode = decode_q; xm.decode = decode_q; decode = decode_q
    xcore.raw = raw_q; xm.raw = raw_q; raw = raw_q
    xm.TRACK = True
    net = xcore.frozen(RTDETR(W).model.to(DEV).eval())
    HEAD, GC = xcore.Tap([net.model[-1]], pre=True), None
else:
    net, HEAD, _ = load_net(W); GC = xm.gc_tap(net)
NAMES = BASE.get("names", NAMES)
ALT = BASE.get("alt", {"glove": ["no_glove"], "no_glove": ["glove"], "hairnet": ["no_hairnet"], "no_hairnet": ["hairnet"],
                       "mask": ["no_mask", "incorrect_mask"], "no_mask": ["mask", "incorrect_mask"],
                       "incorrect_mask": ["mask", "no_mask"]})
alt_of = lambda c: [NAMES.index(n) for n in ALT[NAMES[c]]]
SCALE = CFG.get("mask_scale", 1.0)                                 # < 1 only for smoke tests
nm = lambda n, lo=20: max(lo, int(round(n * SCALE)))
RANDM = (CFG.get("randm") or BASE.get("randm") or                 # the cue-bank configs switched this control off
         ["k50n3s", "k50n3", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "odam", "gcame"])
if GC is None:
    RANDM = [m for m in RANDM if m != "gcame"]
GRADM = [m for m in ("gradcam", "gradcampp", "odam", "gcame") if m in RANDM]
VARIANTS = CFG.get("variants", ["bn"])
PFX = {"bn": "", "head": "h_", "plain": "p_"}
LOWRES = 64
BN_TYPES = (torch.nn.modules.batchnorm._BatchNorm,)


# ---------------------------------------------------------------- randomised detectors
def bn_images():
    fs = sorted(glob.glob(f"{CFG['bn_data']}/*"))
    random.Random(0).shuffle(fs)
    return [load(f)[0] for f in fs[:CFG.get("bn_n", 64)]]


@torch.no_grad()
def reestimate(model, scope, imgs, bs=16):
    """Re-estimate the running statistics of the BatchNorm layers inside `scope` (cumulative average), float32."""
    bns = [m for m in scope.modules() if isinstance(m, BN_TYPES)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None; b.train()
    for k in range(0, len(imgs), bs):
        for tp in xcore.TAPS:
            tp.feats = []
        model(torch.cat(imgs[k:k + bs]))
    for b in bns:
        b.eval()
    for tp in xcore.TAPS:
        tp.feats = []
    return len(bns)


def make_random(variant, imgs):
    layers = [len(net.model) - 1] if variant == "head" else list(range(len(net.model)))
    r, rh, _ = randomised(net, layers)                             # same seed (1) for every variant
    nb = 0
    if variant in ("bn", "head"):
        nb = reestimate(r, r if variant == "bn" else r.model[-1], imgs)
    log(f"variant {variant}: layers {len(layers)}, batch-norm layers re-estimated {nb}")
    return r, rh, (xm.gc_tap(r) if GC is not None else None)


def grad_maps(model, x, a, c, Hh, Gt):
    if Gt is not None:
        return xm.grad_maps(model, x, a, c, Hh, Gt)
    dummy = xm.InTap([])                                                               # no class-conv tap (RT-DETR)
    xcore.TAPS.remove(dummy)
    g = xm.grad_maps(model, x, a, c, Hh, dummy)
    g.pop("gcame", None)
    return g


segs_time = 0.0


def explain(model, Hh, Gt, x, img_rgb, segs, xyxy, cls, tg, methods):
    """Same as xn7.explain for the methods of the randomisation check (one draw)."""
    res = [dict() for _ in tg]
    T = len(tg)
    tl = [(t[0], alt_of(t[0]), t[2]) for t in tg]
    boxes = torch.stack([xyxy[0, t[2]].detach() for t in tg]); cvecs = torch.stack([cls[0, t[2]].detach() for t in tg])
    if "k50n3" in methods or "k50n3s" in methods:
        Z, Y = xm.b_sample(model, x, tl, grid=20, n=nm(3000), keep=0.5, boxes=boxes, cvecs=cvecs)
        pm, sg = xm.b_fit(Z, Y["contrast"], grid=20, ts=(3.0,))
        for i in range(T):
            res[i]["k50n3"] = pm[i]; res[i]["k50n3s"] = sg[3.0][i]
    if "drise3" in methods:
        for r_, m in zip(res, drise(model, x, make_masks(nm(3000)), boxes, cvecs)):
            r_["drise3"] = m
    if "dclose" in methods:
        for r_, m in zip(res, xm.dclose(model, x, img_rgb, boxes, cvecs, n_per=nm(800, 32), segs=segs)):
            r_["dclose"] = m
    if "bodem" in methods:
        for i in range(T):
            res[i]["bodem"], _ = xm.bodem(model, x, boxes[i], cvecs[i], sizes=(128, 64, 32, 16, 8) if SCALE >= 1 else (128, 64))
    gk = [k for k in GRADM if k in methods]
    if gk:
        for r_, t in zip(res, tg):
            g = grad_maps(model, x, t[2], t[0], Hh, Gt)
            for k in gk:
                r_[k] = g[k]
    return res


def sensitivity(model, x, tg, xyxy, cls, Zd, fp32=False):
    """Class contrast read as in SCR: std over the masks Zd, and |full image - all grey|, per target."""
    tl = [(t[0], alt_of(t[0]), t[2]) for t in tg]
    boxes = torch.stack([xyxy[0, t[2]].detach() for t in tg]); cvecs = torch.stack([cls[0, t[2]].detach() for t in tg])
    amp0 = xm.amp
    if fp32:
        xm.amp = lambda: torch.autocast("cuda", enabled=False)
    try:
        _, Y = xm.b_sample(model, x, tl, grid=20, Z=Zd, boxes=boxes, cvecs=cvecs)
        ends = torch.stack([torch.ones(400, device=DEV), torch.zeros(400, device=DEV)])
        _, Ye = xm.b_sample(model, x, tl, grid=20, Z=ends, boxes=boxes, cvecs=cvecs)
    finally:
        xm.amp = amp0
    y, ye = Y["contrast"].double(), Ye["contrast"].double()
    return [(float(y[:, i].std()), float((ye[0, i] - ye[1, i]).abs()), float(ye[0, i])) for i in range(len(tg))]


def get_segs(im_bgr):
    global segs_time
    s_ = time.time()
    sg = xm.dclose_segs(np.ascontiguousarray(im_bgr[:, :, ::-1]))
    segs_time = time.time() - s_
    return sg


u8 = lambda d, pre="": {pre + k: (v * 255).astype(np.uint8) for k, v in d.items()}
low = lambda m: cv2.resize(m.astype(np.float32), (LOWRES, LOWRES), interpolation=cv2.INTER_AREA)

# ---------------------------------------------------------------- targets of the original randomisation subset
src_rec = json.load(open(f"{SRC}/records.json"))
smaps = dict(np.load(f"{SRC}/maps.npz"))
idxs = [i for i, r_ in enumerate(src_rec) if any(k.endswith("_rempty") for k in r_)]
if not idxs and CFG.get("first_n"):          # runs without a randomisation subset (cue bank): whole images
    for _, g_ in itertools.groupby(range(len(src_rec)), key=lambda i: src_rec[i]["img"]):   # until first_n targets,
        if len(idxs) >= CFG["first_n"]:                                                      # as rand_max_cue did
            break
        idxs += list(g_)
if CFG.get("limit"):
    idxs = idxs[:CFG["limit"]]
ex_src = {}
for f in glob.glob(f"{SRC}/ex_*.npz"):
    z = np.load(f)
    if any(k.startswith("R_") for k in z.files):
        ex_src[int(os.path.basename(f)[3:-4])] = (np.asarray(z["gt"], np.float32), str(z["cls"]))
log(f"{SRC}: {len(src_rec)} records, {len(idxs)} in the randomisation subset, {len(ex_src)} examples with R_ maps")

imgs_bn = bn_images()
log(f"{len(imgs_bn)} images for the batch-norm statistics from {CFG['bn_data']}")
RNETS = {v: make_random(v, imgs_bn) for v in ["plain"] + VARIANTS}
del imgs_bn
NOMASK = NAMES.index(BASE.get("cue_to", "no_mask"))

records, SAVED, nskip = [], collections.defaultdict(list), 0
for img_name, grp in itertools.groupby(idxs, key=lambda i: src_rec[i]["img"]):
    grp = list(grp)
    path = f"{BASE['cue_dir']}/images/{img_name}.png" if MODE == "cue" else f"{BASE['data']}/test/images/{img_name}"
    x, _, im = load(path)
    with torch.no_grad():
        p = raw(net, x)
    xyxy, cls = decode(p)
    idx, dboxes, dlab = detections(p)
    tg, kept = [], []
    for i in grp:
        c = NOMASK if MODE == "cue" else NAMES.index(src_rec[i]["cls"])
        gt = torch.tensor(smaps["_gt"][i], dtype=torch.float32, device=DEV)
        a, _ = match(gt, idx, dboxes, dlab, c)
        if a is None or abs(float(cls[0, a, c]) - src_rec[i]["conf"]) > 2e-3:
            nskip += 1
            log(f"  target {i} ({img_name}) not reproduced: a={a}")
            continue
        tg.append((c, gt, a) + ((smaps["_cue"][i].tolist(),) if MODE == "cue" else ()))
        kept.append(i)
    if not tg:
        continue
    segs = get_segs(im) if "dclose" in RANDM else None
    per = {}
    for v in VARIANTS:
        r, rh, rg = RNETS[v]
        per[v] = explain(r, rh, rg, x, im, segs, xyxy, cls, tg, RANDM)
    r, rh, rg = RNETS["plain"]
    per["plain"] = explain(r, rh, rg, x, im, None, xyxy, cls, tg, GRADM) if GRADM else [{} for _ in tg]
    torch.manual_seed(1000 + kept[0])
    Zd = (torch.rand(nm(200), 400, device=DEV) < 0.5).float()
    sens = {"trained": sensitivity(net, x, tg, xyxy, cls, Zd)}
    for v in ["plain"] + VARIANTS:
        sens[v] = sensitivity(RNETS[v][0], x, tg, xyxy, cls, Zd)
    sens["plain32"] = sensitivity(RNETS["plain"][0], x, tg, xyxy, cls, Zd, fp32=True)
    for j, (i, t) in enumerate(zip(kept, tg)):
        rec = {"src_index": i, "img": img_name, "cls": NAMES[t[0]], "conf": src_rec[i]["conf"]}
        for v, mp in per.items():
            for name, m in mp[j].items():
                tm = smaps[name][i].astype(np.float32)
                rec[f"{PFX[v]}{name}_rho"] = spearman(tm, low(m))
                rec[f"{PFX[v]}{name}_rbox"] = region(m, t[1].tolist(), tol=15)["point"]
                rec[f"{PFX[v]}{name}_rempty"] = float(m.max() <= 0)
                if MODE == "cue":
                    rec[f"{PFX[v]}{name}_rcue"] = region(m, t[3], tol=8, pad=4)["point"]
            if "k50n3s" in mp[j]:
                rec[f"{PFX[v]}k50n3s_rarea"] = float((mp[j]["k50n3s"] > 0).mean())
        rec["k50n3s_tarea"] = float((smaps["k50n3s"][i].astype(np.float32) > 0).mean())
        for name, vals in sens.items():
            rec[f"sens_{name}_sd"], rec[f"sens_{name}_grey"], rec[f"sens_{name}_y"] = vals[j]
        for k_old in ("k50n3s_rempty", "odam_rho", "odam_rbox", "gradcam_rho"):
            if k_old in src_rec[i]:
                rec["orig_" + k_old] = src_rec[i][k_old]
        records.append(rec)
        for v in VARIANTS:
            for name, m in per[v][j].items():
                SAVED[("R_" if v == "bn" else "H_") + name].append(low(m).astype(np.float16))
        SAVED["_src_index"].append(i)
        g_ = t[1].cpu().numpy()
        for k_ex, (gex, cex) in ex_src.items():
            if cex == NAMES[t[0]] and np.abs(gex - g_).max() < 0.01:
                np.savez_compressed(f"{OUT}/rex_{k_ex}.npz", src_index=i,
                                    **{k: v_ for v in VARIANTS for k, v_ in u8(per[v][j], "R_" if v == "bn" else "H_").items()})
    log(f"{len(records)} targets ({img_name})")
json.dump(records, open(f"{OUT}/records.json", "w"))
np.savez_compressed(f"{OUT}/maps.npz", **{k: np.stack(v) for k, v in SAVED.items()})

# ---------------------------------------------------------------- summary
f = lambda t: f"{t[0]:.3f} [{t[1]:.2f},{t[2]:.2f}]" if t[0] == t[0] else "-"
summ = {"n": len(records), "not_reproduced": nskip}
keys = (["rcue"] if MODE == "cue" else []) + ["rbox", "rho", "rempty"]
for v in VARIANTS + ["plain"]:
    print(f"\nvariant {v}\n{'method':10s} " + " ".join(f"{k:>18s}" for k in keys))
    for m in (RANDM if v != "plain" else GRADM):
        row = {}
        for k in keys:
            vals = [r_[f"{PFX[v]}{m}_{k}"] for r_ in records if f"{PFX[v]}{m}_{k}" in r_]
            row[k] = boot(vals, rng) if vals else (float("nan"),) * 3
        summ.setdefault(v, {})[m] = row
        print(f"{m:10s} " + " ".join(f"{f(row[k]):>18s}" for k in keys))
print("\nsensitivity of the class contrast to the image (median, 90th percentile, share > 1e-3)")
for name in ["trained", "plain", "plain32"] + VARIANTS:
    for q in ("sd", "grey"):
        v_ = np.array([r_[f"sens_{name}_{q}"] for r_ in records])
        summ.setdefault("sens", {})[f"{name}_{q}"] = [float(np.median(v_)), float(np.percentile(v_, 90)),
                                                      float((v_ > 1e-3).mean())]
        print(f"{name:8s} {q:5s} " + " ".join(f"{u:.2e}" for u in summ["sens"][f"{name}_{q}"]))
for v in VARIANTS:
    a_ = [r_[f"{PFX[v]}k50n3s_rarea"] for r_ in records if f"{PFX[v]}k50n3s_rarea" in r_]
    summ.setdefault("area", {})[v] = boot(a_, rng)
summ.setdefault("area", {})["trained"] = boot([r_["k50n3s_tarea"] for r_ in records], rng)
print("SCR map area:", {k: round(v[0], 3) for k, v in summ["area"].items()})
for k_old, k_new in (("orig_odam_rho", "p_odam_rho"), ("orig_odam_rbox", "p_odam_rbox"), ("orig_gradcam_rho", "p_gradcam_rho")):
    pr = [(r_[k_old], r_[k_new]) for r_ in records if k_old in r_ and k_new in r_]
    if pr:
        d = np.abs(np.subtract(*np.array(pr).T))
        summ.setdefault("reproduction", {})[k_new] = [float(d.mean()), float(d.max())]
        print(f"reproduction {k_new}: mean |diff| {d.mean():.4f}, max {d.max():.4f}")
json.dump({"summary": summ, "cfg": CFG, "base": BASE}, open(f"{OUT}/summary.json", "w"), indent=1)
log("done")
