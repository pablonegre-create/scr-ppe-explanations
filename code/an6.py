"""Statistics for the YOLO11m runs: SCR against each other method, on the same detections.

Usage: python an6.py <results dir>   (needs xn6_cue, xn6_real and the occlusion runs xo, xo_blur, xo_noise)
Exact McNemar test (binomial on the discordant pairs) for yes/no scores and Wilcoxon signed-rank test for continuous
ones, with Holm correction over the competitors of each score; mean differences with 95 % bootstrap intervals.
Also the test inside the box: how often each map puts its centre of mass or its maximum in the half of the box that
matters (from xo.py). Writes analysis6.json."""
import json, sys, os
import numpy as np
from scipy.stats import wilcoxon, binomtest, spearmanr

R = sys.argv[1]
rng = np.random.RandomState(0)
LAB = {"k50n3s": "SCR", "k50n3": "SCR without threshold", "k50s": "SCR fast", "k50": "SCR fast, no threshold",
       "drise3": "D-RISE 3.000", "dclose": "D-CLOSE", "bodem": "BODEM", "gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++",
       "eigencam": "EigenCAM", "odam": "ODAM", "gcame": "G-CAME", "centre": "Centro de caja", "rand": "Mapa aleatorio",
       "k50n3s_nt": "SCR (random tie-break)"}
COMP = ["drise3", "dclose", "bodem", "gradcam", "gradcampp", "eigencam", "odam", "gcame", "centre", "rand"]
BIN = {"box_point", "cue_point", "clean_cue_point", "clean_box_point", "rbox", "rcue", "rempty", "seed_agree"}
out = {}


def ci(v, n=1000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return [float(np.mean(v)) if len(v) else float("nan"), float("nan"), float("nan")]
    b = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def paired(rec, metric, ref="k50n3s", comps=COMP, higher=True):
    """Returns {comp: (mean diff ref - comp, CI, p, p_holm, n)}."""
    res = {}
    for c in comps:
        pairs = [(r[f"{ref}_{metric}"], r[f"{c}_{metric}"]) for r in rec if f"{ref}_{metric}" in r and f"{c}_{metric}" in r]
        if len(pairs) < 5:
            continue
        a, b = np.array(pairs, float).T
        d = a - b
        if metric in BIN:
            n01, n10 = int(((a > 0.5) & (b < 0.5)).sum()), int(((a < 0.5) & (b > 0.5)).sum())
            p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        else:
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        res[c] = {"diff": ci(d), "p": float(p), "n": len(d)}
    ps = sorted(res, key=lambda k: res[k]["p"]); m = len(ps); run = 0.0
    for i, k in enumerate(ps):                                                         # Holm step-down
        run = max(run, min(1.0, (m - i) * res[k]["p"])); res[k]["p_holm"] = run
    return res


def show(title, rec, metrics, meths):
    print(f"\n{title}  (n = {len(rec)})")
    print(f"{'method':30s}" + "".join(f"{m:>22s}" for m in metrics))
    tab = {}
    for me in meths:
        row = {m: ci([r[f"{me}_{m}"] for r in rec if f"{me}_{m}" in r]) for m in metrics}
        tab[me] = row
        print(f"{LAB.get(me, me):30s}" + "".join(
            f"{row[m][0]:8.3f} [{row[m][1]:.2f},{row[m][2]:.2f}]" if row[m][0] == row[m][0] else f"{'-':>22s}" for m in metrics))
    return tab


def show_tests(title, rec, metrics, comps=COMP):
    print(f"\n{title}: SCR minus each method, mean [95 % CI], Holm-corrected p")
    tt = {}
    for m in metrics:
        tt[m] = paired(rec, m, comps=comps)
        print("  " + m + ": " + "; ".join(f"{LAB[c]} {v['diff'][0]:+.3f} [{v['diff'][1]:+.2f},{v['diff'][2]:+.2f}] "
                                           f"p={v['p_holm']:.1g}" for c, v in tt[m].items()))
    return tt


ALL = ["k50n3s", "k50n3", "k50s", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "eigencam", "odam", "gcame",
       "centre", "rand"]
for mode in ("cue", "real"):
    p = f"{R}/xn6_{mode}/records.json"
    if not os.path.exists(p):
        continue
    rec = json.load(open(p))
    o = out.setdefault(mode, {})
    loc = ["box_point", "box_mass"] + (["cue_point", "cue_mass"] if mode == "cue" else [])
    o["loc"] = show(f"[{mode}] localisation", rec, loc, ALL)
    o["fid_a"] = show(f"[{mode}] fidelity at the detection cell: deletion grey / blur (drop), insertion (contrast)",
                      rec, ["dg_a", "db_a", "in_a"], ALL + ["k50n3s_nt"])
    o["fid_i"] = show(f"[{mode}] fidelity at the best-IoU prediction (rounds 1-5)", rec, ["dg_i", "db_i", "in_i"], ALL + ["k50n3s_nt"])
    o["tests"] = show_tests(f"[{mode}] paired tests", rec, loc + ["dg_a", "db_a", "in_a"])
    o["stab"] = show(f"[{mode}] stability over a second random draw (first 100 targets)", rec,
                     ["seed_rho", "seed_agree", "seed_jac"], ["k50n3s", "drise3", "dclose", "bodem"])
    o["rand"] = show(f"[{mode}] randomised YOLO11", rec, (["rcue"] if mode == "cue" else []) + ["rbox", "rho", "rempty"],
                     ["k50n3s", "k50n3", "drise3", "dclose", "bodem", "gradcam", "gradcampp", "odam", "gcame"])
    if mode == "cue":
        o["clean"] = show("[cue] clean image (square removed)", rec, ["clean_cue_point", "clean_box_point"],
                          ["k50n3s", "drise3", "dclose", "bodem", "gradcampp", "odam", "gcame"])
    else:
        ORDER = ["hairnet", "no_hairnet", "mask", "no_mask", "incorrect_mask", "glove", "no_glove"]
        print("\n[real] by class: box pointing / insertion at the detection cell")
        o["by_class"] = {}
        for me in ALL:
            row = {c: [float(np.mean([r[f"{me}_{k}"] for r in rec if r["cls"] == c and f"{me}_{k}" in r]))
                       for k in ("box_point", "in_a", "dg_a")] for c in ORDER}
            o["by_class"][me] = row
            print(f"{LAB[me]:30s}" + " ".join(f"{c[:8]}={row[c][0]:.2f}/{row[c][1]:.2f}" for c in ORDER))
        # within-box faithfulness against the box-part occlusion test (same detections and order as xo.py)
        for XO in ("xo", "xo_blur", "xo_noise"):
            q = f"{R}/{XO}/records.json"
            if not os.path.exists(q):
                continue
            ob = json.load(open(q))
            if len(ob) != len(rec) or not all(a["img"] == b["img"] and a["cls"] == b["cls"] for a, b in zip(ob, rec)):
                print(f"{XO}: targets not aligned, skipped"); continue
            asym = np.array([z["adrop_tophalf"] - z["adrop_bothalf"] for z in ob])
            sel = np.abs(asym) >= 0.1
            print(f"\n[real] within-box faithfulness vs {XO} (anchor read-out), |top-bot| >= 0.1: {sel.sum()} targets")
            fw = {}
            for me in ALL:
                res = {}
                for st in ("com_y", "max_y"):
                    y = np.array([r.get(f"{me}_{st}", np.nan) for r in rec], float)
                    ok = sel & ~np.isnan(y) & (np.abs(y - 0.5) > 1e-6)
                    res[st] = ci(((asym[ok] > 0) == (y[ok] < 0.5)).astype(float))
                y = np.array([r.get(f"{me}_com_y", np.nan) for r in rec], float); ok = ~np.isnan(y)
                res["rho"] = float(spearmanr(asym[ok], -y[ok]).correlation)
                fw[me] = res
                print(f"{LAB[me]:30s} com {res['com_y'][0]:.2f} [{res['com_y'][1]:.2f},{res['com_y'][2]:.2f}]  "
                      f"max {res['max_y'][0]:.2f} [{res['max_y'][1]:.2f},{res['max_y'][2]:.2f}]  rho {res['rho']:.3f}")
            o[f"within_box_{XO}"] = fw
json.dump(out, open(f"{R}/analysis6.json", "w"), indent=1)
print("\nok")
