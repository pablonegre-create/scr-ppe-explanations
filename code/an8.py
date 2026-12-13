"""How much of the similarity between random-weight and trained maps comes only from where the box is.

Even with random weights, the output of a dense detector at a given anchor depends mostly on the pixels around it,
so a map computed on a random detector can still overlap the trained map without the method having seen anything
learned. As a control we use the box-centre map of the source run (`centre` in maps.npz). For each detection we
compute three Spearman correlations at 32 x 32 (average ranks for ties): random vs trained, random vs centre and
trained vs centre, and the partial correlation of random and trained given the centre map. Means with 95 % bootstrap
intervals (500 resamples). G-CAME is left out because its stored maps are half precision and its Gaussian tails tie.

Usage: python an8.py <results dir>   ->  analysis8.json"""
import json, os, sys, glob
import numpy as np
from scipy.stats import rankdata

R = sys.argv[1] if len(sys.argv) > 1 else "results"
# G-CAME is left out: xz.py stores the randomised maps in float16, which flattens the far tails of its Gaussian
# weighting into ties at zero, so its correlations recomputed here differ from those of xz.py (computed in float32).
# For the other methods they agree to three decimals.
METH = ["k50n3s", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "odam"]
PFX = {"bn": "R_", "head": "H_"}
rng = np.random.default_rng(0)


def down(a):                                          # 64 x 64 -> 32 x 32 block mean (= cv2.INTER_AREA at 2x)
    a = a.astype(np.float64)
    return a.reshape(32, 2, 32, 2).mean(axis=(1, 3)).ravel()


def rho(a, b):
    ra, rb = rankdata(down(a)), rankdata(down(b))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def partial(ab, ac, bc):
    d = (1 - ac ** 2) * (1 - bc ** 2)
    return (ab - ac * bc) / np.sqrt(d) if d > 1e-12 else 0.0


def boot(v, n=500):
    v = np.asarray(v, float)
    bs = [np.mean(rng.choice(v, len(v))) for _ in range(n)]
    return [float(np.mean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


out = {}
for d in sorted(glob.glob(f"{R}/xz_*")):
    run = os.path.basename(d)[3:]
    if not os.path.exists(f"{d}/maps.npz") or not os.path.exists(f"{R}/{run}/maps.npz"):
        continue
    z, t = np.load(f"{d}/maps.npz"), np.load(f"{R}/{run}/maps.npz")
    idx = z["_src_index"]
    cen = t["centre"][idx]
    res = {"n": int(len(idx))}
    for v, p in PFX.items():
        for m in METH:
            if p + m not in z.files:
                continue
            tm, rm = t[m][idx], z[p + m]
            rt = [rho(rm[i], tm[i]) for i in range(len(idx))]
            rc = [rho(rm[i], cen[i]) for i in range(len(idx))]
            tc = [rho(tm[i], cen[i]) for i in range(len(idx))]
            pc = [partial(a, b, c) for a, b, c in zip(rt, rc, tc)]
            res.setdefault(v, {})[m] = {"rand_trained": boot(rt), "rand_centre": boot(rc),
                                        "trained_centre": boot(tc), "partial": boot(pc)}
    out[run] = res
    print(f"\n{run} (n = {res['n']})")
    for v in PFX:
        if v not in res:
            continue
        print(f"  {v}: {'method':10s} rand~trained  rand~centre  trained~centre  partial")
        for m, r in res[v].items():
            print(f"      {m:10s} " + "  ".join(f"{r[k][0]:11.3f}" for k in
                                                 ("rand_trained", "rand_centre", "trained_centre", "partial")))
json.dump(out, open(f"{R}/analysis8.json", "w"), indent=1)
