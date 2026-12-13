"""Ablation of SCR: change one setting at a time around the final one.

Final setting: 20x20 grid, keep probability 0.5, 3,000 masks, grey fill, class contrast read at the explained
output, ridge lambda = 1, keep cells with t > 3.
From one draw of 6,000 masks: 500 / 1,000 / 3,000 / 6,000 masks (with the stability between disjoint draws),
lambda 0.1 / 10 / 100, other read-outs (class probability, D-RISE similarity) and a RISE-style weighted mean
instead of the regression. From new draws: grids of 10 and 40 cells (40 also with 10,000 masks), keep 0.3 and 0.7,
and blur instead of grey.
Each setting gives the thresholded map (name) and the map without the threshold (name_p).
Detections: the first 150 planted-square detections, or 30 per class on real images."""
import json, os, time, glob, random, collections
import numpy as np
import torch
import xcore
from xcore import S, NAMES, load_net, randomised, load, raw, decode, detections, match, region, spearman, boot
import xm

CFG = json.load(open(os.environ.get("CFG", "xab_cue.json")))
os.umask(0o077)
torch.backends.cudnn.benchmark = True
DEV = xcore.DEV
OUT = CFG["out"]; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
rng = np.random.RandomState(0); torch.manual_seed(0); np.random.seed(0)
frng = np.random.RandomState(1)
MODE = CFG.get("mode", "cue")
W = CFG["weights"]                                                 # "auto": planted-square model; "auto:<name>": runs_<name>.json
W = json.load(open("runs_ysc.json" if W == "auto" else f"runs_{W[5:]}.json"))["weights"] if W.startswith("auto") else W
net, HEAD, BB = load_net(W)
rnet, RHEAD, RBB = randomised(net, list(range(len(net.model))))
ALT = {"glove": ["no_glove"], "no_glove": ["glove"], "hairnet": ["no_hairnet"], "no_hairnet": ["hairnet"],
       "mask": ["no_mask", "incorrect_mask"], "no_mask": ["mask", "incorrect_mask"], "incorrect_mask": ["mask", "no_mask"]}
alt_of = lambda c: [NAMES.index(n) for n in ALT[NAMES[c]]]
SCALE = CFG.get("mask_scale", 1.0)
nm = lambda n: max(20, int(round(n * SCALE)))
RAND_MAX = CFG.get("rand_max", 40)
DRAWS = {"g10": dict(grid=10), "g40": dict(grid=40), "g40n10k": dict(grid=40, n=10000), "k30": dict(keep=0.3),
         "k70": dict(keep=0.7), "blur": dict(fill="blur")}


def ablate(model, x, xyxy, cls, tg, with_stab):
    """Returns ({setting: [map per target]}, {setting: seconds per target}, {stability key: [value per target]})."""
    T = len(tg)
    tl = [(t[0], alt_of(t[0]), t[2]) for t in tg]
    boxes = torch.stack([xyxy[0, t[2]].detach() for t in tg]); cvecs = torch.stack([cls[0, t[2]].detach() for t in tg])
    maps, tim, stab = {}, {}, collections.defaultdict(list)

    def put(name, plain, sig):
        maps[name + "_p"], maps[name] = plain, sig[3.0]

    s_ = time.time()
    n6, n3 = nm(6000), nm(3000)
    Z, Y = xm.b_sample(model, x, tl, grid=20, n=n6, keep=0.5, readouts=("contrast", "prob", "drise"), boxes=boxes, cvecs=cvecs)
    base_t = (time.time() - s_) / T / n6
    for n in (500, 1000, 3000, 6000):
        k = nm(n)
        put(f"n{n}", *xm.b_fit(Z[:k], Y["contrast"][:k]))
        tim[f"n{n}"] = base_t * k
        if with_stab and n <= 3000:
            pa, sa = xm.b_fit(Z[n3:n3 + k], Y["contrast"][n3:n3 + k])
            for i in range(T):
                for tag, m1, m2 in (("", maps[f"n{n}"][i], sa[3.0][i]), ("_p", maps[f"n{n}_p"][i], pa[i])):
                    stab[f"n{n}{tag}_seed_rho"].append(spearman(m1, m2))
                    stab[f"n{n}{tag}_seed_agree"].append(xm.agree(m1, m2))
                    stab[f"n{n}{tag}_seed_jac"].append(xm.topjac(m1, m2))
    for lam in (0.1, 10.0, 100.0):
        put(f"lam{lam:g}", *xm.b_fit(Z[:n3], Y["contrast"][:n3], lam=lam)); tim[f"lam{lam:g}"] = base_t * n3
    for ro in ("prob", "drise"):
        put(ro, *xm.b_fit(Z[:n3], Y[ro][:n3])); tim[ro] = base_t * n3
    maps["mean_contrast"] = xm.b_mean(Z[:n3], Y["contrast"][:n3]); tim["mean_contrast"] = base_t * n3
    maps["mean_drise"] = xm.b_mean(Z[:n3], Y["drise"][:n3]); tim["mean_drise"] = base_t * n3
    for name, kw in DRAWS.items():
        g = kw.get("grid", 20)
        s_ = time.time()
        Z2, Y2 = xm.b_sample(model, x, tl, grid=g, n=nm(kw.get("n", 3000)), keep=kw.get("keep", 0.5), fill=kw.get("fill", "grey"))
        put(name, *xm.b_fit(Z2, Y2["contrast"], grid=g))
        tim[name] = (time.time() - s_) / T
    return {k: v for k, v in maps.items()}, tim, stab


records, timing = [], collections.defaultdict(list)


def handle(x, xyxy, cls, tg, cues=None, meta=None):
    with_stab = True
    maps, tim, stab = ablate(net, x, xyxy, cls, tg, with_stab)
    for k, v in tim.items():
        timing[k].append(v)
    rmaps = ablate(rnet, x, xyxy, cls, tg, False)[0] if len(records) < RAND_MAX else None
    for i, t in enumerate(tg):
        c, gt, a = t[0], t[1], t[2]
        rec = dict(meta[i])
        mp = {k: v[i] for k, v in maps.items()}
        for name, m in mp.items():
            b = region(m, gt.tolist(), tol=15)
            rec.update({f"{name}_box_point": b["point"], f"{name}_box_mass": b["mass"], f"{name}_empty": float(m.max() <= 0)})
            if cues is not None:
                q = region(m, cues[i], tol=8, pad=4)
                rec.update({f"{name}_cue_point": q["point"], f"{name}_cue_mass": q["mass"]})
        dm = {k: (v + 1e-3 * mp[k + "_p"] if k + "_p" in mp else v) for k, v in mp.items()}
        rec.update(xm.fidelity(net, x, xyxy[0, a].detach(), a, c, alt_of(c), dm, frng))
        for k, v in stab.items():
            rec[k] = v[i]
        if rmaps is not None:
            for name, m in rmaps.items():
                rec[f"{name}_rempty"] = float(m[i].max() <= 0)
                rec[f"{name}_rbox"] = region(m[i], gt.tolist(), tol=15)["point"]
        records.append(rec)


if MODE == "cue":
    cues = json.load(open(CFG["cues"]))
    items = sorted(cues.items()); random.Random(0).shuffle(items)
    NOMASK, MASK = NAMES.index(CFG.get("cue_to", "no_mask")), NAMES.index(CFG.get("cue_from", "mask"))
    for stem, flags in items:
        if len(records) >= CFG.get("max_targets", 150):
            break
        clean = glob.glob(f"{CFG['clean_dir']}/images/{glob.escape(stem)}.*")
        if not clean:
            continue
        rows = [l.split() for l in open(f"{CFG['cue_dir']}/labels/{stem}.txt") if len(l.split()) >= 5]
        x, (h, w, r, dw, dh), im = load(f"{CFG['cue_dir']}/images/{stem}.png")
        xc, _, _ = load(clean[0])
        with torch.no_grad():
            p = raw(net, x); pcl = raw(net, xc)
        xyxy, cls = decode(p)
        idx, dboxes, dlab = detections(p); idc, dbc, dlc = detections(pcl)
        tg, sqs = [], []
        for fl in flags:
            i, q = fl[0], fl[1:]
            g = list(map(float, rows[i][1:5]))
            cx, cy, bw, bh = g[0] * w * r + dw, g[1] * h * r + dh, g[2] * w * r, g[3] * h * r
            gt = torch.tensor([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], device=DEV)
            a, _ = match(gt, idx, dboxes, dlab, NOMASK)
            if a is None:
                continue
            # same filter as rounds 5-6: the face must also be detected (any class) in the clean image
            ok = any(match(gt, idc, dbc, dlc, cc)[0] is not None for cc in range(len(NAMES)))
            if not ok:
                continue
            tg.append((NOMASK, gt, a)); sqs.append([q[0] * r + dw, q[1] * r + dh, q[2] * r + dw, q[3] * r + dh])
        if tg:
            handle(x, xyxy, cls, tg, sqs, [{"img": stem, "cls": NAMES[NOMASK]}] * len(tg))
            log(f"{len(records)} targets")
else:
    imgs = sorted(glob.glob(f"{CFG['data']}/test/images/*"))
    random.Random(0).shuffle(imgs)
    quota = {c: CFG.get("per_class", 30) for c in range(len(NAMES))}
    for path in imgs:
        if all(v <= 0 for v in quota.values()):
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
        if tg:
            for t in tg:
                quota[t[0]] -= 1
            handle(x, xyxy, cls, tg, None, [{"img": os.path.basename(path), "cls": NAMES[t[0]]} for t in tg])
            log(f"{len(records)} targets")
json.dump(records, open(f"{OUT}/records.json", "w"))

# ---------------------------------------------------------------- summary
f = lambda t: f"{t[0]:.3f}" if t[0] == t[0] else "-"
SETS = ["n3000", "n500", "n1000", "n6000", "lam0.1", "lam10", "lam100", "prob", "drise", "g10", "g40", "g40n10k",
        "k30", "k70", "blur"]
cue = MODE == "cue"
keys = ["box_point", "box_mass"] + (["cue_point", "cue_mass"] if cue else []) + ["empty", "dg_a", "db_a", "in_a",
                                                                               "rempty", "rbox"]
summ = {}
print(f"\n{MODE}: {len(records)} targets\n{'setting':16s} " + " ".join(f"{k:>10s}" for k in keys) + f" {'s/target':>9s}")
for name in [s for s0 in SETS for s in (s0, s0 + "_p")] + ["mean_contrast", "mean_drise"]:
    row = {}
    for k in keys:
        v = [r_[f"{name}_{k}"] for r_ in records if f"{name}_{k}" in r_]
        row[k] = boot(v, rng) if v else (float("nan"),) * 3
    base = name[:-2] if name.endswith("_p") else name
    row["sec_per_target"] = float(np.mean(timing[base])) if timing.get(base) else None
    summ[name] = row
    st = f"{row['sec_per_target']:.2f}" if row["sec_per_target"] is not None else "-"
    print(f"{name:16s} " + " ".join(f"{f(row[k]):>10s}" for k in keys) + f" {st:>9s}")
print("\nstability between disjoint draws (Spearman / argmax agreement / top-5 % Jaccard)")
for n in (500, 1000, 3000):
    for tag in ("", "_p"):
        vals = [boot([r_[f"n{n}{tag}_seed_{s}"] for r_ in records if f"n{n}{tag}_seed_{s}" in r_], rng) for s in ("rho", "agree", "jac")]
        summ[f"stab_n{n}{tag}"] = vals
        print(f"n{n}{tag:3s} " + " ".join(f(v) for v in vals))
json.dump({"summary": summ, "n": len(records), "mode": MODE, "cfg": CFG}, open(f"{OUT}/summary.json", "w"), indent=1)
log("done")
