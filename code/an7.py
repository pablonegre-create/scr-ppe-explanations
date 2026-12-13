"""Paired tests of SCR against every other method, for every run.

Usage: python an7.py <results dir>   ->  <results dir>/analysis7.json
Exact McNemar test for yes/no scores, Wilcoxon signed-rank test for continuous ones, Holm correction over the
competitors of each score. The tables of the paper read the result."""
import json, sys, os
import numpy as np
from scipy.stats import wilcoxon, binomtest

R = sys.argv[1]
rng = np.random.RandomState(0)
COMP = ["drise3", "dclose", "bodem", "gradcam", "gradcampp", "eigencam", "odam", "gcame", "centre", "rand"]
BIN = {"box_point", "cue_point"}
RUNS = {"xn6_real": "real", "xn6_cue": "cue", "x7_y11n_real": "real", "x7_y11x_real": "real", "x7_rtd_real": "real",
        "x7_ppe_real": "real", "x7_rtd_cue": "cue", "x7_cb_small": "cue", "x7_cb_large": "cue", "x7_cb_inside": "cue",
        "x7_cb_texture": "cue", "x7_cb_hairnet": "cue"}


def ci(v, n=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired(rec, metric, ref="k50n3s"):
    res = {}
    for c in COMP:
        pairs = [(r[f"{ref}_{metric}"], r[f"{c}_{metric}"]) for r in rec
                 if f"{ref}_{metric}" in r and f"{c}_{metric}" in r and r[f"{ref}_{metric}"] is not None
                 and r[f"{c}_{metric}"] is not None]
        if len(pairs) < 5:
            continue
        a, b = np.array(pairs, float).T
        ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
        d = a - b
        if metric in BIN:
            n01, n10 = int(((a > 0.5) & (b < 0.5)).sum()), int(((a < 0.5) & (b > 0.5)).sum())
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        else:
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        res[c] = {"mean_b": float(a.mean()), "mean_c": float(b.mean()), "diff": ci(d), "p": float(p), "n": int(len(d))}
    ps = sorted(res, key=lambda k: res[k]["p"]); m = len(ps); run = 0.0
    for i, k in enumerate(ps):
        run = max(run, min(1.0, (m - i) * res[k]["p"])); res[k]["p_holm"] = run
    return res


out = {}
for run, mode in RUNS.items():
    p = f"{R}/{run}/records.json"
    if not os.path.exists(p):
        print("missing", run); continue
    rec = json.load(open(p))
    mets = ["box_point", "box_mass", "dg_a", "db_a", "in_a", "dg_i", "db_i", "in_i"] + (["cue_point", "cue_mass"] if mode == "cue" else [])
    out[run] = {m: paired(rec, m) for m in mets}
    out[run]["n"] = len(rec)
    print(f"\n== {run} (n = {len(rec)})")
    for m in mets:
        print(f"  {m:10s} " + "; ".join(f"{c} {v['diff'][0]:+.3f} p={v['p_holm']:.1g}" for c, v in out[run][m].items()
                                       if c in ("dclose", "bodem", "drise3", "odam", "centre")))
json.dump(out, open(f"{R}/analysis7.json", "w"), indent=1)
print("ok")
