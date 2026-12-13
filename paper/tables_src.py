"""LaTeX tables of the journal manuscript and of the supplementary material, written from the saved results.
usage: python tables_src.py <results dir>     (writes tab_*.tex and supp_tables.tex next to this script)
Marks: bold = best mean of the column; for a competitor, a dagger means that SCR is significantly better and an
asterisk that the competitor is significantly better (paired test, Holm correction over the competitors, p < 0.05)."""
import json, os, sys
import numpy as np

R = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
A7 = json.load(open(f"{R}/analysis7.json"))
A6 = json.load(open(f"{R}/analysis6.json"))
A8 = json.load(open(f"{R}/analysis8.json")) if os.path.exists(f"{R}/analysis8.json") else {}   # code/an8.py
A9 = json.load(open(f"{R}/analysis9.json")) if os.path.exists(f"{R}/analysis9.json") else {}   # code/an9.py
LAB = {"k50n3s": "SCR (ours)", "dclose": "D-CLOSE", "bodem": "BODEM", "drise3": "D-RISE", "odam": "ODAM",
       "gcame": "G-CAME", "gradcampp": "Grad-CAM++", "gradcam": "Grad-CAM", "eigencam": "Eigen-CAM",
       "centre": "Box centre", "rand": "Random map", "k50n3": "SCR without $t$ threshold", "k50s": "SCR, 1{,}000 masks"}
METHODS = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame", "gradcampp", "gradcam", "eigencam", "centre", "rand"]
REAL = [("x7_y11n_real", "YOLO11n"), ("xn6_real", "YOLO11m"), ("x7_y11x_real", "YOLO11x"),
        ("x7_rtd_real", "RT-DETR-l"), ("x7_ppe_real", "PPEs")]
CUE = [("xn6_cue", "Square"), ("x7_rtd_cue", "Sq.\\ RT-DETR"), ("x7_cb_small", "Small"), ("x7_cb_large", "Large"),
       ("x7_cb_inside", "Inside"), ("x7_cb_texture", "Checker"), ("x7_cb_hairnet", "Hairnet")]
SUM = {run: json.load(open(f"{R}/{run}/summary.json"))["summary"] for run, _ in REAL + CUE}
FID = "fidelity, read at the detection cell (deletion: drop, higher = better; insertion: contrast, higher = better)"
FIDI = "fidelity, read at the best-IoU prediction (rounds 1-5)"


def val(run, sec, m, k):
    v = SUM[run][sec].get(m, {}).get(k)
    return None if v is None or v[0] != v[0] else v


def mark(run, metric, m):
    if m == "k50n3s":
        return ""
    t = A7.get(run, {}).get(metric, {}).get(m)
    if t is None or t["p_holm"] >= 0.05:
        return ""
    return "$^\\dagger$" if t["diff"][0] > 0 else "$^\\ast$"


def cell(run, sec, metric, m, best, nd=2, sig=True):
    v = val(run, sec, m, metric)
    if v is None:
        return "--"
    s = f"{v[0]:.{nd}f}"
    if best is not None and abs(round(v[0], nd) - round(best, nd)) < 1e-9:
        s = f"\\textbf{{{s}}}"
    return s + (mark(run, metric, m) if sig else "")


def best_of(run, sec, metric, meths, exclude=("centre", "rand")):
    vs = [val(run, sec, m, metric) for m in meths if m not in exclude]
    vs = [v[0] for v in vs if v is not None]
    return max(vs) if vs else None


def write(name, txt):
    open(f"{HERE}/{name}.tex", "w", encoding="utf-8").write(txt)
    print("wrote", name)


# ------------------------------------------------------------------ Table: box-referenced localisation on real data
def tab_loc():
    cols = "l" + "cc" * len(REAL)
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in REAL) + " \\\\"
    cm = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(REAL)))
    h2 = "Method & " + " & ".join(["Point.", "Mass"] * len(REAL)) + " \\\\"
    rows = []
    for m in METHODS:
        c = []
        for run, _ in REAL:
            for k in ("box_point", "box_mass"):
                c.append(cell(run, "localisation", k, m, None, sig=False))
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    write("tab_loc", f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{h1}\n{cm}\n{h2}\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: faithfulness at the decision, real data
def tab_fid():
    meths = [m for m in METHODS]
    cols = "l" + "ccc" * len(REAL)
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in REAL) + " \\\\"
    cm = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(REAL)))
    h2 = "Method & " + " & ".join(["Grey", "Blur", "Ins."] * len(REAL)) + " \\\\"
    best = {(run, k): best_of(run, FID, k, meths) for run, _ in REAL for k in ("dg_a", "db_a", "in_a")}
    rows = []
    for m in meths:
        c = [cell(run, FID, k, m, best[(run, k)]) for run, _ in REAL for k in ("dg_a", "db_a", "in_a")]
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    write("tab_fid", f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{h1}\n{cm}\n{h2}\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: planted cue
def tab_cue():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame", "gradcampp", "gradcam", "eigencam", "centre", "rand"]
    cols = "l" + "cc" * len(CUE)
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in CUE) + " \\\\"
    cm = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(CUE)))
    h2 = "Method & " + " & ".join(["Pt.", "Mass"] * len(CUE)) + " \\\\"
    best = {(run, k): best_of(run, "localisation", k, meths) for run, _ in CUE for k in ("cue_point", "cue_mass")}
    rows = []
    for m in meths:
        c = [cell(run, "localisation", k, m, best[(run, k)]) for run, _ in CUE for k in ("cue_point", "cue_mass")]
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    # deletion at the decision on the cue sets
    rows.append("\\midrule")
    rows.append("\\multicolumn{" + str(1 + 2 * len(CUE)) + "}{l}{\\emph{Deletion with grey fill at the decision}} \\\\")
    bestd = {run: best_of(run, FID, "dg_a", meths) for run, _ in CUE}
    for m in ["k50n3s", "dclose", "bodem", "drise3", "odam", "centre"]:
        c = [f"\\multicolumn{{2}}{{c}}{{{cell(run, FID, 'dg_a', m, bestd[run])}}}" for run, _ in CUE]
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    # cue pointing with random weights (code/an9.py): random (trained on the same detections)
    if all(run in A9 for run, _ in CUE):
        rows.append("\\midrule")
        rows.append("\\multicolumn{" + str(1 + 2 * len(CUE)) + "}{l}{\\emph{Pointing at the cue with random weights "
                    "(trained detector, same detections)}} \\\\")
        for m in ["k50n3s", "dclose", "bodem", "drise3", "odam", "gradcampp"]:
            c = [f"\\multicolumn{{2}}{{c}}{{{A9[run][m]['random'][0]:.2f} ({A9[run][m]['trained'][0]:.2f})}}"
                 if m in A9[run] else "\\multicolumn{2}{c}{--}" for run, _ in CUE]
            rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    write("tab_cue", f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{h1}\n{cm}\n{h2}\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: cue removed (causal check of the maps)
def tab_clean():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame"]
    cols = "l" + "cc" * len(CUE)
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in CUE) + " \\\\"
    cm = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(CUE)))
    h2 = "Method & " + " & ".join(["Cue", "Box"] * len(CUE)) + " \\\\"
    rows = []
    for m in meths:
        c = []
        for run, _ in CUE:
            for k in ("clean_cue_point", "clean_box_point"):
                c.append(cell(run, "clean image (square removed)", k, m, None, sig=False))
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    write("tab_clean", f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{h1}\n{cm}\n{h2}\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: within-box faithfulness (YOLO11m)
def tab_within():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame", "gradcampp", "gradcam", "eigencam", "centre", "rand"]
    W = A6["real"]
    occ = [("within_box_xo", "Grey"), ("within_box_xo_noise", "Noise"), ("within_box_xo_blur", "Blur")]
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in occ) + " \\\\"
    cm = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(occ)))
    h2 = "Method & " + " & ".join(["Centre", "Max.", "$\\rho$"] * len(occ)) + " \\\\"
    best = {(o, k): max(W[o][m][k][0] if k != "rho" else W[o][m][k] for m in meths if m not in ("centre", "rand"))
            for o, _ in occ for k in ("com_y", "max_y", "rho")}
    rows = []
    for m in meths:
        c = []
        for o, _ in occ:
            for k in ("com_y", "max_y", "rho"):
                v = W[o][m][k][0] if k != "rho" else W[o][m][k]
                s = f"{v:.2f}"
                if abs(round(v, 2) - round(best[(o, k)], 2)) < 1e-9 and m not in ("centre", "rand"):
                    s = f"\\textbf{{{s}}}"
                c.append(s)
        rows.append(f"{LAB[m]} & " + " & ".join(c) + " \\\\")
    write("tab_within", f"\\begin{{tabular}}{{l{'ccc' * len(occ)}}}\n\\toprule\n{h1}\n{cm}\n{h2}\n\\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: ablation
def tab_ablation():
    C = json.load(open(f"{R}/xab_cue/summary.json"))["summary"]
    Rl = json.load(open(f"{R}/xab_real/summary.json"))["summary"]
    rows_def = [("n3000", "Final: $20\\times20$ grid, keep 0.5, 3{,}000 masks, $\\lambda=1$, $t>3$"),
                (None, "\\emph{Number of masks}"), ("n500", "500 masks"), ("n1000", "1{,}000 masks"), ("n6000", "6{,}000 masks"),
                (None, "\\emph{Mask design}"), ("g10", "Grid $10\\times10$"), ("g40", "Grid $40\\times40$"),
                ("g40n10k", "Grid $40\\times40$, 10{,}000 masks"), ("k30", "Keep 0.3"), ("k70", "Keep 0.7"),
                ("blur", "Blurred instead of grey fill"),
                (None, "\\emph{Estimator and read-out}"), ("lam0.1", "$\\lambda=0.1$"), ("lam100", "$\\lambda=100$"),
                ("n3000_p", "No $t$ threshold (all $w_j>0$)"), ("mean_contrast", "Mean over masks (RISE estimator)"),
                ("prob", "Read-out $p_c$ instead of contrast"), ("drise", "Read-out D-RISE similarity")]
    stab = {"n500": "stab_n500", "n1000": "stab_n1000", "n3000": "stab_n3000", "n3000_p": "stab_n3000_p"}
    h = ("Variant & \\multicolumn{3}{c}{Planted square (150)} & \\multicolumn{3}{c}{Real (215)} & Stab. & s/det. \\\\\n"
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
         " & Pt. & Mass & Del. & Box mass & Del. & Ins. & $\\rho$ & \\\\")
    rows = []
    for k, name in rows_def:
        if k is None:
            rows.append(f"\\multicolumn{{9}}{{l}}{{{name}}} \\\\")
            continue
        c, r = C[k], Rl[k]
        st = f"{C[stab[k]][0][0]:.2f}" if k in stab else "--"
        rows.append(f"{name} & {c['cue_point'][0]:.2f} & {c['cue_mass'][0]:.2f} & {c['dg_a'][0]:.2f} & "
                    f"{r['box_mass'][0]:.2f} & {r['dg_a'][0]:.2f} & {r['in_a'][0]:.2f} & {st} & "
                    f"{r['sec_per_target']:.1f} \\\\")
    write("tab_ablation", "\\begin{tabular}{p{6.2cm}cccccccc}\n\\toprule\n" + h + "\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: cost and stability
def tab_cost():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam"]
    rows = []
    for m in meths:
        c = []
        for run, _ in REAL:
            v = SUM[run]["localisation"].get(m, {}).get("sec_per_target")
            c.append(f"{v:.2f}" if v else "--")
        st = []
        for run in ("xn6_real", "xn6_cue"):
            s = SUM.get(run, {}).get("stability over a second random draw", {}).get(m)
            st += [f"{s[k][0]:.2f}" for k in ("seed_rho", "seed_agree", "seed_jac")] if s else ["--"] * 3
        name = LAB[m] if m != "odam" else "Gradient methods$^\\ddagger$"
        rows.append(f"{name} & " + " & ".join(c + st) + " \\\\")
    h = ("Method & \\multicolumn{5}{c}{Seconds per detection} & \\multicolumn{3}{c}{Stability, real (100)} & "
         "\\multicolumn{3}{c}{Stability, square (100)} \\\\\n\\cmidrule(lr){2-6} \\cmidrule(lr){7-9} \\cmidrule(lr){10-12}\n"
         " & " + " & ".join(n for _, n in REAL) + " & $\\rho$ & Max. & Jac. & $\\rho$ & Max. & Jac. \\\\")
    write("tab_cost", "\\begin{tabular}{lccccccccccc}\n\\toprule\n" + h + "\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Table: detectors and planted-cue models
def tab_models():
    def nimg(run):
        rec = json.load(open(f"{R}/{run}/records.json"))
        return len(rec), len({r["img"] for r in rec}), rec
    base = {"x7_y11n_real": ("YOLO11n", "KHG", json.load(open(f"{R}/runs_y11n.json"))),
            "xn6_real": ("YOLO11m", "KHG", json.load(open(f"{R}/runs_y11m.json"))),
            "x7_y11x_real": ("YOLO11x", "KHG", json.load(open(f"{R}/runs_y11x.json"))),
            "x7_rtd_real": ("RT-DETR-l", "KHG", json.load(open(f"{R}/runs_rtd.json"))),
            "x7_ppe_real": ("YOLO11m", "PPEs", json.load(open(f"{R}/runs_ppe2_m.json")))}
    rows = []
    for run, (det, data, m) in base.items():
        n, ni, _ = nimg(run)
        rows.append(f"{det} & {data} & {m['map50']:.3f} & {m['map50_95']:.3f} & -- & -- & {n:,} ({ni}) \\\\".replace(",", "{,}"))
    rows.append("\\midrule")
    cue = {"xn6_cue": ("YOLO11m", "Square", "ysc", "mask"), "x7_rtd_cue": ("RT-DETR-l", "Square", "rtd_sc", "mask"),
           "x7_cb_small": ("YOLO11m", "Small", "cb_small", "mask"), "x7_cb_large": ("YOLO11m", "Large", "cb_large", "mask"),
           "x7_cb_inside": ("YOLO11m", "Inside", "cb_inside", "mask"),
           "x7_cb_texture": ("YOLO11m", "Checker", "cb_texture", "mask"),
           "x7_cb_hairnet": ("YOLO11m", "Hairnet", "cb_hairnet", "hairnet")}
    for run, (det, var, rn, src) in cue.items():
        m = json.load(open(f"{R}/runs_{rn}.json"))
        n, ni, rec = nimg(run)
        back = np.mean([r["clean_cls"] == src for r in rec])
        rows.append(f"{det} & {var} & {m['clean']['map50']:.3f} & {m['clean']['map50_95']:.3f} & {m['cue']['map50']:.3f} & "
                    f"{100 * back:.1f} & {n} ({ni}) \\\\")
    h = ("Detector & Data & mAP50 & mAP50--95 & mAP50 & Returns to & Explained \\\\\n"
         " & & clean test & clean test & cue test & source class (\\%) & detections (images) \\\\")
    write("tab_models", "\\begin{tabular}{llccccc}\n\\toprule\n" + h + "\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ supplementary: every run with 95 % CIs
def supp():
    def ci(v, nd=3):
        return "--" if v is None else f"{v[0]:.{nd}f} [{v[1]:.2f}, {v[2]:.2f}]"
    out = []
    runs = [(r, n, "real") for r, n in REAL] + [(r, n, "cue") for r, n in CUE]
    full = {"xn6_real": "YOLO11m, KHG, real detections", "x7_y11n_real": "YOLO11n, KHG, real detections",
            "x7_y11x_real": "YOLO11x, KHG, real detections", "x7_rtd_real": "RT-DETR-l, KHG, real detections",
            "x7_ppe_real": "YOLO11m, PPEs, real detections", "xn6_cue": "YOLO11m, planted square",
            "x7_rtd_cue": "RT-DETR-l, planted square", "x7_cb_small": "YOLO11m, small square",
            "x7_cb_large": "YOLO11m, large square", "x7_cb_inside": "YOLO11m, square inside the box",
            "x7_cb_texture": "YOLO11m, checkerboard square", "x7_cb_hairnet": "YOLO11m, square on hairnet boxes"}
    for run, n, mode in runs:
        S = SUM[run]
        nn = A7[run]["n"]
        meths = [m for m in METHODS + ["k50n3"] if m in S["localisation"]]
        loc = ["box_point", "box_mass"] + (["cue_point", "cue_mass"] if mode == "cue" else [])
        out.append(f"\\subsection*{{{full[run]} ($n={nn}$)}}")
        for title, sec, keys in (("Localisation", "localisation", loc),
                                 ("Fidelity read at the decision", FID, ["dg_a", "db_a", "in_a"]),
                                 ("Fidelity read at the best-IoU prediction", FIDI, ["dg_i", "db_i", "in_i"])):
            hdr = {"box_point": "Box pointing", "box_mass": "Box mass", "cue_point": "Cue pointing", "cue_mass": "Cue mass",
                   "dg_a": "Deletion, grey", "db_a": "Deletion, blur", "in_a": "Insertion", "dg_i": "Deletion, grey",
                   "db_i": "Deletion, blur", "in_i": "Insertion"}
            out.append(f"\\paragraph{{{title}}}\\mbox{{}}\\\\[2pt]\n{{\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}"
                       f"\\begin{{tabular}}{{l{'c' * len(keys)}}}\n\\toprule\nMethod & " +
                       " & ".join(hdr[k] for k in keys) + " \\\\\n\\midrule")
            for m in meths:
                vs = [ci(S[sec].get(m, {}).get(k)) + (mark(run, k, m) if not k.startswith("box_") else "") for k in keys]
                out.append(f"{LAB[m]} & " + " & ".join(vs) + " \\\\")
            out.append("\\bottomrule\n\\end{tabular}}\n")
        xz = f"{R}/xz_{run}/summary.json"                       # weight-randomisation check (xz.py)
        Zs = json.load(open(xz))["summary"] if os.path.exists(xz) else {}
        L8 = A8.get(run, {})                                    # locality control (code/an8.py)
        for var, title in (("bn", "Randomised model (all weights re-initialised, BatchNorm statistics re-estimated)"),
                           ("head", "Randomised detection head (BatchNorm statistics of the head re-estimated)")):
            rs = Zs.get(var, {})
            if not rs:
                continue
            keys = [k for k in ("rcue", "rbox", "rho", "rempty") if any(k in v for v in rs.values())]
            hdr = {"rcue": "Max.\\ on cue", "rbox": "Max.\\ in box", "rho": "Spearman $\\rho$", "rempty": "Empty maps",
                   "rand_centre": "$\\rho$ centre", "partial": "Partial $\\rho$"}
            lk = ["rand_centre", "partial"] if L8.get(var) else []
            out.append(f"\\paragraph{{{title}, $n={Zs['n']}$}}\\mbox{{}}\\\\[2pt]\n{{\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}"
                       f"\\begin{{tabular}}{{l{'c' * (len(keys) + len(lk))}}}\n\\toprule\nMethod & " +
                       " & ".join(hdr[k] for k in keys + lk) + " \\\\\n\\midrule")
            for m, v in rs.items():
                loc8 = [f"{L8[var][m][k][0]:.3f}" if m in L8.get(var, {}) else "--" for k in lk]   # means only (width)
                out.append(f"{LAB.get(m, m)} & " + " & ".join([ci(v.get(k)) for k in keys] + loc8) + " \\\\")
            out.append("\\bottomrule\n\\end{tabular}}\n")
        sens = Zs.get("sens", {})
        if sens:
            def g(u):
                if u == 0 or u >= 0.01:
                    return "0" if u == 0 else f"{u:.3f}"
                mant, ex = f"{u:.1e}".split("e")
                return f"${mant}\\times10^{{{int(ex)}}}$"
            models = [("trained", "Trained"), ("plain", "Library defaults, half precision"),
                      ("plain32", "Library defaults, single precision"), ("bn", "Statistics re-estimated"),
                      ("head", "Head only, statistics re-estimated")]
            out.append("\\paragraph{Output sensitivity: median [90th percentile] over detections, and share above $10^{-3}$}"
                       "\\mbox{}\\\\[2pt]\n{\\scriptsize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lcccc}\n\\toprule\n"
                       "Model & SD over masks & Share & $|$image $-$ grey$|$ & Share \\\\\n\\midrule")
            for k, name in models:
                if f"{k}_sd" in sens:
                    sd, gr = sens[f"{k}_sd"], sens[f"{k}_grey"]
                    out.append(f"{name} & {g(sd[0])} [{g(sd[1])}] & {sd[2]:.2f} & {g(gr[0])} [{g(gr[1])}] & {gr[2]:.2f} \\\\")
            out.append("\\bottomrule\n\\end{tabular}}\n")
        out.append("\\clearpage")
    write("supp_tables", "\n".join(out) + "\n")


if __name__ == "__main__":
    tab_models(); tab_loc(); tab_fid(); tab_cue(); tab_clean(); tab_within(); tab_ablation(); tab_cost(); supp()
