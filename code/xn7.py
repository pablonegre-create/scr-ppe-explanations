"""The evaluation of xn6.py on the other detectors, the PPEs dataset and the planted-cue bank.

Set CFG to one of the x7_*.json files. Extra configuration keys: family ("yolo" or "rtdetr"), names and alt (class
list and the alternative classes of each class), the method lists (methods, clean, randm, stoch; an empty list turns
that control off) and cue_from / cue_to (the classes swapped by the planted cue).
On RT-DETR, SCR and the faithfulness metrics follow the object (best-overlapping prediction, see xm7.TRACK), and
G-CAME is not computed because RT-DETR has no per-cell class convolution."""
import json, os, time, glob, random, collections
import numpy as np
import cv2
import torch
import xcore
from xcore import (S, NAMES, load_net, randomised, load, raw, decode, detections, match, eigen_cam, centre_prior,
                   make_masks, drise, region, spearman, boot)
import xm7 as xm

CFG = json.load(open(os.environ.get("CFG", "xn6_cue.json")))
os.umask(0o077)
torch.backends.cudnn.benchmark = True
DEV = xcore.DEV
OUT = CFG["out"]; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
rng = np.random.RandomState(0); torch.manual_seed(0); np.random.seed(0)
frng = np.random.RandomState(1)                                    # tie-breaks in the fidelity rankings
MODE = CFG.get("mode", "cue")
W = CFG["weights"]                                                 # "auto": planted-square model; "auto:<name>": runs_<name>.json
W = json.load(open("runs_ysc.json" if W == "auto" else f"runs_{W[5:]}.json"))["weights"] if W.startswith("auto") else W
FAMILY = CFG.get("family", "yolo")
if FAMILY == "rtdetr":
    from ultralytics import RTDETR

    def decode_q(p):
        """RT-DETR output (B, queries, 4 + nc), boxes as normalised cx, cy, w, h -> pixel xyxy and class scores."""
        xywh = p[..., :4] * S
        xyxy = torch.cat([xywh[..., :2] - xywh[..., 2:] / 2, xywh[..., :2] + xywh[..., 2:] / 2], -1)
        return xyxy, p[..., 4:]
    def raw_q(model, x, grad=False):
        """Per-class scores of all queries. In eval the ultralytics RT-DETR head returns (B, Q, 6) = box, best score,
        label; the full (B, Q, 4 + nc) output is rebuilt from the last decoder layer of its auxiliary output."""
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
    HEAD, BB, GC = xcore.Tap([net.model[-1]], pre=True), None, None
else:
    net, HEAD, BB = load_net(W); GC = xm.gc_tap(net)
rnet, RHEAD, RBB = randomised(net, list(range(len(net.model)))); RGC = xm.gc_tap(rnet) if GC is not None else None
NAMES = CFG.get("names", NAMES)
ALT = CFG.get("alt", {"glove": ["no_glove"], "no_glove": ["glove"], "hairnet": ["no_hairnet"], "no_hairnet": ["hairnet"],
                      "mask": ["no_mask", "incorrect_mask"], "no_mask": ["mask", "incorrect_mask"],
                      "incorrect_mask": ["mask", "no_mask"]})
alt_of = lambda c: [NAMES.index(n) for n in ALT[NAMES[c]]]
SCALE = CFG.get("mask_scale", 1.0)                                 # < 1 only for smoke tests
nm = lambda n, lo=20: max(lo, int(round(n * SCALE)))
METHODS = CFG.get("methods", ["k50n3s", "k50n3", "k50s", "k50", "drise3", "dclose", "bodem", "gradcam", "gradcampp",
                              "eigencam", "odam", "gcame", "centre", "rand"])
STOCH = CFG.get("stoch", ["k50n3s", "drise3", "dclose", "bodem"])    # second random draw for the stability table
RANDM = CFG.get("randm", ["k50n3s", "k50n3", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "odam", "gcame"])
CLEAN = CFG.get("clean", ["k50n3s", "drise3", "dclose", "bodem", "gradcampp", "odam", "gcame"])
if GC is None:
    METHODS, RANDM, CLEAN = ([m for m in L if m != "gcame"] for L in (METHODS, RANDM, CLEAN))
STOCH = [m for m in STOCH if m in METHODS]
STAB_MAX, RAND_MAX = CFG.get("stab_max", 100), CFG.get("rand_max_cue", 100)
PLAIN = {"k50n3s": "k50n3", "k50s": "k50"}                         # tie-break of the significance maps
LOWRES = 64


def explain(model, Hh, Gt, x, img_rgb, segs, xyxy, cls, tg, methods):
    """tg: list of (c, gt, a, ...); xyxy/cls: trained YOLO11 output for this image (targets of the perturbation
    baselines). Returns per-target maps, empty flags, and seconds per target by method."""
    res = [dict() for _ in tg]; emp = [dict() for _ in tg]; tim = collections.defaultdict(float)
    T = len(tg)
    tl = [(t[0], alt_of(t[0]), t[2]) for t in tg]
    boxes = torch.stack([xyxy[0, t[2]].detach() for t in tg]); cvecs = torch.stack([cls[0, t[2]].detach() for t in tg])
    for sfx in ("", "_s1"):
        for plain, sigk, n in (("k50n3", "k50n3s", 3000), ("k50", "k50s", 1000)):
            if plain + sfx not in methods and sigk + sfx not in methods:
                continue
            s_ = time.time()
            Z, Y = xm.b_sample(model, x, tl, grid=20, n=nm(n), keep=0.5, boxes=boxes, cvecs=cvecs)
            pm, sg = xm.b_fit(Z, Y["contrast"], grid=20, ts=(3.0,))
            tim[sigk + sfx] += (time.time() - s_) / T
            for i in range(T):
                res[i][plain + sfx] = pm[i]; res[i][sigk + sfx] = sg[3.0][i]; emp[i][sigk + sfx] = float(sg[3.0][i].max() <= 0)
        if "drise3" + sfx in methods:
            s_ = time.time()
            for r_, m in zip(res, drise(model, x, make_masks(nm(3000)), boxes, cvecs)):
                r_["drise3" + sfx] = m
            tim["drise3" + sfx] += (time.time() - s_) / T
        if "dclose" + sfx in methods:
            s_ = time.time()
            for r_, m in zip(res, xm.dclose(model, x, img_rgb, boxes, cvecs, n_per=nm(800, 32), segs=segs)):
                r_["dclose" + sfx] = m
            tim["dclose" + sfx] += (time.time() - s_) / T + segs_time / T
        if "bodem" + sfx in methods:
            s_ = time.time()
            for i in range(T):
                res[i]["bodem" + sfx], _ = xm.bodem(model, x, boxes[i], cvecs[i],
                                                    sizes=(128, 64, 32, 16, 8) if SCALE >= 1 else (128, 64))
            tim["bodem" + sfx] += (time.time() - s_) / T
    gk = [k for k in ("gradcam", "gradcampp", "odam", "gcame", "eigencam") if k in methods]
    ec = None
    for r_, t in zip(res, tg):
        if gk:
            s_ = time.time()
            g = grad_maps(model, x, t[2], t[0], Hh, Gt)
            if ec is None and "eigencam" in methods:
                ec = eigen_cam(list(Hh.feats))
            g["eigencam"] = ec
            for k in gk:
                r_[k] = g[k]
            tim["gradcam"] += (time.time() - s_) / T
        if "centre" in methods:
            r_["centre"] = centre_prior(xyxy[0, t[2]].detach().cpu().numpy())
        if "rand" in methods:
            r_["rand"] = xm.rand_map(rng)
    return res, emp, tim


def grad_maps(model, x, a, c, Hh, Gt):
    if Gt is not None:
        return xm.grad_maps(model, x, a, c, Hh, Gt)
    dummy = xm.InTap([])                                                               # no class-conv tap (RT-DETR)
    xcore.TAPS.remove(dummy)
    g = xm.grad_maps(model, x, a, c, Hh, dummy)
    g.pop("gcame", None)
    return g


def best_match(gt, idx, dboxes, dlab, prefer):
    a, _ = match(gt, idx, dboxes, dlab, prefer)
    if a is not None:
        return a, prefer
    best = (None, None, 0.0)
    for c in range(len(NAMES)):
        a, iou = match(gt, idx, dboxes, dlab, c)
        if a is not None and iou > best[2]:
            best = (a, c, iou)
    return best[0], best[1]


def score(rec, x, xyxy, t, mp, emp, cue=None):
    c, gt, a = t[0], t[1], t[2]
    main = {k: v for k, v in mp.items() if not k.endswith("_s1")}
    for name, m in main.items():
        b = region(m, gt.tolist(), tol=15)
        rec.update({f"{name}_box_point": b["point"], f"{name}_box_mass": b["mass"]})
        if cue is not None:
            q = region(m, cue, tol=8, pad=4)
            rec.update({f"{name}_cue_point": q["point"], f"{name}_cue_mass": q["mass"]})
        if name in emp:
            rec[f"{name}_tempty"] = emp[name]
        if MODE == "real":
            st = xm.rel_stats(m, gt.cpu().numpy())
            if st is not None:
                rec[f"{name}_max_x"], rec[f"{name}_max_y"], rec[f"{name}_com_x"], rec[f"{name}_com_y"] = st
    dm = {k: (v + 1e-3 * main[PLAIN[k]] if PLAIN.get(k) in main else v) for k, v in main.items()}
    if "k50n3s" in main:
        dm["k50n3s_nt"] = main["k50n3s"]                                              # random tie-break only
    rec.update(xm.fidelity(net, x, xyxy[0, a].detach(), a, c, alt_of(c), dm, frng))
    for base in STOCH:
        if base in mp and base + "_s1" in mp:
            rec[f"{base}_seed_rho"] = spearman(mp[base], mp[base + "_s1"])
            rec[f"{base}_seed_agree"] = xm.agree(mp[base], mp[base + "_s1"])
            rec[f"{base}_seed_jac"] = xm.topjac(mp[base], mp[base + "_s1"])


def score_rand(rec, t, mp, rmp, remp, cue=None):
    for name, m in rmp.items():
        rec.update({f"{name}_rho": spearman(mp[name], m), f"{name}_rbox": region(m, t[1].tolist(), tol=15)["point"]})
        if cue is not None:
            rec[f"{name}_rcue"] = region(m, cue, tol=8, pad=4)["point"]
        rec[f"{name}_rempty"] = float(m.max() <= 0)


u8 = lambda d, pre="": {pre + k: (v * 255).astype(np.uint8) for k, v in d.items()}
low = lambda m: cv2.resize(m.astype(np.float32), (LOWRES, LOWRES), interpolation=cv2.INTER_AREA).astype(np.float16)
SAVED = collections.defaultdict(list)
segs_time = 0.0


def get_segs(im_bgr):
    global segs_time
    s_ = time.time()
    sg = xm.dclose_segs(np.ascontiguousarray(im_bgr[:, :, ::-1]))
    segs_time = time.time() - s_
    return sg


# ---------------------------------------------------------------- main loops
records, timing = [], collections.defaultdict(list)
NEX = CFG.get("n_examples", 0)
if MODE == "cue":
    cues = json.load(open(CFG["cues"]))
    items = sorted(cues.items()); random.Random(0).shuffle(items)
    NOMASK = NAMES.index(CFG.get("cue_to", "no_mask")); MASK = NAMES.index(CFG.get("cue_from", "mask"))   # relabelled class / original class
    for stem, flags in items:
        if len(records) >= CFG.get("max_targets", 300):
            break
        clean = glob.glob(f"{CFG['clean_dir']}/images/{glob.escape(stem)}.*")
        if not clean:
            continue
        rows = [l.split() for l in open(f"{CFG['cue_dir']}/labels/{stem}.txt") if len(l.split()) >= 5]
        x, (h, w, r, dw, dh), im = load(f"{CFG['cue_dir']}/images/{stem}.png")
        xc, _, imc = load(clean[0])
        with torch.no_grad():
            p = raw(net, x); pcl = raw(net, xc)
        xyxy, cls = decode(p); xyxyc, clsc = decode(pcl)
        idx, dboxes, dlab = detections(p); idc, dbc, dlc = detections(pcl)
        tg, tgc = [], []
        for fl in flags:
            i, q = fl[0], fl[1:]
            g = list(map(float, rows[i][1:5]))
            cx, cy, bw, bh = g[0] * w * r + dw, g[1] * h * r + dh, g[2] * w * r, g[3] * h * r
            gt = torch.tensor([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], device=DEV)
            a, _ = match(gt, idx, dboxes, dlab, NOMASK)
            if a is None:
                continue
            ac, cc = best_match(gt, idc, dbc, dlc, MASK)
            if ac is None:
                continue
            sq = [q[0] * r + dw, q[1] * r + dh, q[2] * r + dw, q[3] * r + dh]
            tg.append((NOMASK, gt, a, sq)); tgc.append((cc, gt, ac, sq))
        if not tg:
            continue
        segs = get_segs(im) if "dclose" in METHODS else None
        extra = [k + "_s1" for k in STOCH] if len(records) < STAB_MAX else []
        maps, emps, tim = explain(net, HEAD, GC, x, im, segs, xyxy, cls, tg, METHODS + extra)
        cmaps = explain(net, HEAD, GC, xc, imc, (get_segs(imc) if "dclose" in CLEAN else None), xyxyc, clsc, tgc, CLEAN)[0] if CLEAN else [{}] * len(tg)
        rmaps, remps, _ = (explain(rnet, RHEAD, RGC, x, im, segs, xyxy, cls, tg, RANDM) if len(records) < RAND_MAX and RANDM
                           else ([None] * len(tg), None, None))
        for k, v in tim.items():
            timing[k].append(v)
        for t, tc, mp, em, cm, rm in zip(tg, tgc, maps, emps, cmaps, rmaps):
            rec = {"img": stem, "clean_cls": NAMES[tc[0]],
                   "conf": float(cls[0, t[2], t[0]]), "clean_conf": float(clsc[0, tc[2], tc[0]])}
            score(rec, x, xyxy, t, mp, em, cue=t[3])
            if rm is not None:
                score_rand(rec, t, mp, rm, {}, cue=t[3])
            for name, m in cm.items():
                rec.update({f"{name}_clean_cue_point": region(m, t[3], tol=8, pad=4)["point"],
                            f"{name}_clean_cue_mass": region(m, t[3], tol=8, pad=4)["mass"],
                            f"{name}_clean_box_point": region(m, t[1].tolist(), tol=15)["point"]})
            records.append(rec)
            for k in METHODS:
                SAVED[k].append(low(mp[k]))
            SAVED["_gt"].append(t[1].cpu().numpy()); SAVED["_cue"].append(np.array(t[3], np.float32))
            if len(records) <= NEX:
                np.savez_compressed(f"{OUT}/ex_{len(records)}.npz", img=im, img_clean=imc, gt=t[1].cpu().numpy(),
                                    cue=np.array(t[3]), cls=NAMES[t[0]], conf=rec["conf"], clean_cls=rec["clean_cls"],
                                    clean_conf=rec["clean_conf"], **u8(mp), **u8(cm, "C_"), **u8(rm or {}, "R_"))
        log(f"{len(records)} targets")
else:
    imgs = sorted(glob.glob(f"{CFG['data']}/test/images/*"))
    random.Random(0).shuffle(imgs)
    quota = {c: CFG.get("per_class", 150) for c in range(len(NAMES))}
    rquota = {c: CFG.get("rand_per_class", 30) for c in range(len(NAMES))}
    exq = {c: CFG.get("examples_per_class", 4) for c in range(len(NAMES))}
    nex, n_img = 0, 0
    for path in imgs:
        if all(v <= 0 for v in quota.values()) or n_img >= CFG.get("max_images", 10 ** 9):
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
        segs = get_segs(im)
        extra = [k + "_s1" for k in STOCH] if len(records) < STAB_MAX else []
        maps, emps, tim = explain(net, HEAD, GC, x, im, segs, xyxy, cls, tg, METHODS + extra)
        for k, v in tim.items():
            timing[k].append(v)
        rtg = [t for t in tg if rquota[t[0]] > 0] if RANDM else []
        rmaps = explain(rnet, RHEAD, RGC, x, im, segs, xyxy, cls, rtg, RANDM)[0] if rtg else []
        rd = {id(t): m for t, m in zip(rtg, rmaps)}
        for t, mp, em in zip(tg, maps, emps):
            g_ = t[1].cpu().numpy()
            rec = {"img": os.path.basename(path), "cls": NAMES[t[0]], "conf": float(cls[0, t[2], t[0]]),
                   "box_w": float(g_[2] - g_[0]), "box_h": float(g_[3] - g_[1])}
            score(rec, x, xyxy, t, mp, em)
            if id(t) in rd:
                score_rand(rec, t, mp, rd[id(t)], {}); rquota[t[0]] -= 1
            quota[t[0]] -= 1
            records.append(rec)
            for k in METHODS:
                SAVED[k].append(low(mp[k]))
            SAVED["_gt"].append(g_)
            if exq[t[0]] > 0:
                exq[t[0]] -= 1; nex += 1
                np.savez_compressed(f"{OUT}/ex_{nex}.npz", img=im, gt=g_, cls=NAMES[t[0]], conf=rec["conf"],
                                    **u8(mp), **u8(rd.get(id(t), {}), "R_"))
        log(f"{len(records)} targets")
    log(f"{n_img} images with targets")
json.dump(records, open(f"{OUT}/records.json", "w"))
np.savez_compressed(f"{OUT}/maps.npz", **{k: np.stack(v) for k, v in SAVED.items()})

# ---------------------------------------------------------------- summary
f = lambda t: f"{t[0]:.3f} [{t[1]:.2f},{t[2]:.2f}]" if t[0] == t[0] else "-"
summ = {}


def table(title, keys, meths, tkey=lambda m: m):
    print(f"\n{title}\n{'method':10s} " + " ".join(f"{k:>16s}" for k in keys) + f" {'s/target':>9s}")
    for m in meths:
        row = summ.setdefault(title, {}).setdefault(m, {})
        for k in keys:
            v = [r_[f"{m}_{k}"] for r_ in records if f"{m}_{k}" in r_]
            row[k] = boot(v, rng) if v else (float("nan"),) * 3
        tk = tkey(m)
        row["sec_per_target"] = float(np.mean(timing[tk])) if timing.get(tk) else None
        st = f"{row['sec_per_target']:.2f}" if row["sec_per_target"] is not None else "-"
        print(f"{m:10s} " + " ".join(f"{f(row[k]):>16s}" for k in keys) + f" {st:>9s}")


print(f"\n{MODE}: {len(records)} targets")
cue = MODE == "cue"
GRADK = {"gradcampp": "gradcam", "odam": "gradcam", "gcame": "gradcam", "eigencam": "gradcam", "k50n3": "k50n3s", "k50": "k50s"}
table("localisation", ["box_point", "box_mass"] + (["cue_point", "cue_mass"] if cue else []) + ["tempty"], METHODS,
      tkey=lambda m: GRADK.get(m, m))
FM = METHODS + ["k50n3s_nt"]
table("fidelity, read at the detection cell (deletion: drop, higher = better; insertion: contrast, higher = better)",
      ["dg_a", "db_a", "in_a"], FM, tkey=lambda m: "-")
table("fidelity, read at the best-IoU prediction (rounds 1-5)", ["dg_i", "db_i", "in_i"], FM, tkey=lambda m: "-")
if cue:
    table("clean image (square removed)", ["clean_cue_point", "clean_cue_mass", "clean_box_point"], CLEAN, tkey=lambda m: "-")
table("stability over a second random draw", ["seed_rho", "seed_agree", "seed_jac"], STOCH, tkey=lambda m: "-")
table("randomised YOLO11", (["rcue"] if cue else []) + ["rbox", "rho", "rempty"], RANDM, tkey=lambda m: "-")
json.dump({"summary": summ, "n": len(records), "mode": MODE, "cfg": CFG}, open(f"{OUT}/summary.json", "w"), indent=1)
log("done")
