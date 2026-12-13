"""Does each method still point at the planted cue when the detector has random weights?

For every planted-cue run of xz.py, compares on the same detections whether the maximum of each map falls on the cue
with the trained detector (<method>_cue_point in the source run) and with the random one (<method>_rcue). Reports
both rates, their difference and the share of trained hits that survive, with 1,000-resample bootstrap intervals.

Usage: python an9.py <results dir>   ->  analysis9.json"""
import json, os, sys
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "results"
METH = ["k50n3s", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "odam", "gcame"]
RNG = np.random.default_rng(0)


def ci(t, r, B=1000):
    n = len(t)
    idx = RNG.integers(0, n, (B, n))
    bt, br = t[idx].mean(1), r[idx].mean(1)
    kept = np.where(bt > 0, (t[idx] * r[idx]).mean(1) / np.maximum(bt, 1e-12), np.nan)
    q = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return q(bt), q(br), q(br - bt), q(kept)


out = {}
for d in sorted(os.listdir(R)):
    if not d.startswith("xz_") or not os.path.exists(f"{R}/{d}/records.json"):
        continue
    S = json.load(open(f"{R}/{d}/summary.json"))
    src = os.path.basename(S["cfg"]["src"])
    if not os.path.exists(f"{R}/{src}/records.json"):
        continue
    src_rec = json.load(open(f"{R}/{src}/records.json"))
    rec = json.load(open(f"{R}/{d}/records.json"))
    if not any(k.endswith("_rcue") for k in rec[0]):
        continue
    o = {"n": len(rec), "images": len({x["img"] for x in rec})}
    for m in METH:
        if f"{m}_rcue" not in rec[0] or f"{m}_cue_point" not in src_rec[rec[0]["src_index"]]:
            continue
        t = np.array([float(src_rec[x["src_index"]][f"{m}_cue_point"]) for x in rec])
        r = np.array([float(x[f"{m}_rcue"]) for x in rec])
        ct, cr, cd, ck = ci(t, r)
        o[m] = {"trained": [float(t.mean()), *ct], "random": [float(r.mean()), *cr],
                "diff": [float(r.mean() - t.mean()), *cd],
                "kept": [float((t * r).sum() / t.sum()) if t.sum() else float("nan"), *ck]}
    out[src] = o
    print(f"\n{src}  n={o['n']} ({o['images']} images)")
    for m in METH:
        if m in o:
            v = o[m]
            print(f"  {m:10s} trained {v['trained'][0]:.2f}  random {v['random'][0]:.2f} "
                  f"[{v['random'][1]:.2f},{v['random'][2]:.2f}]  diff {v['diff'][0]:+.2f}  kept {v['kept'][0]:.2f}")
json.dump(out, open(f"{R}/analysis9.json", "w"), indent=1)
