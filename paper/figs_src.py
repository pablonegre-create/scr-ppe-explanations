"""Figures of the journal manuscript, drawn from the saved experiment outputs (no image is edited by hand).
usage: python figs_src.py <results dir>     (writes fig_*.pdf / fig_*.png next to this script)
Examples are chosen by a fixed rule: for each class (or cue setting), the first saved example whose box has a shorter
side of at least MIN_SIDE pixels, in the order in which the experiment visited the test images."""
import json, os, sys, glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

R = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SIDE = 40
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
INK, MUTED, GRID = "#222222", "#666666", "#d9d9d9"
# Okabe-Ito categorical palette, fixed order (identity follows the method, never its rank)
COL = {"k50n3s": "#D55E00", "dclose": "#0072B2", "bodem": "#009E73", "drise3": "#56B4E9", "odam": "#E69F00",
       "gcame": "#CC79A7", "gradcampp": "#7F7F7F", "gradcam": "#B3B3B3", "eigencam": "#4D4D4D", "centre": "#000000"}
LAB = {"k50n3s": "SCR (ours)", "dclose": "D-CLOSE", "bodem": "BODEM", "drise3": "D-RISE", "odam": "ODAM",
       "gcame": "G-CAME", "gradcampp": "Grad-CAM++", "gradcam": "Grad-CAM", "eigencam": "Eigen-CAM",
       "centre": "Box centre", "rand": "Random map"}
MARK = {"k50n3s": "o", "dclose": "s", "bodem": "D", "drise3": "^", "odam": "v", "gcame": "P", "gradcampp": "X",
        "centre": "*"}
CMAP = plt.get_cmap("inferno")


def exs(run):
    fs = glob.glob(f"{R}/{run}/ex_*.npz")
    out = []
    for f in sorted(fs, key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0])):
        z = {k: v for k, v in np.load(f).items() if not k.startswith("R_")}   # randomised maps of the first check: superseded by xz.py
        rf = f"{R}/xz_{run}/rex_{int(re.findall(r'[0-9]+', os.path.basename(f))[0])}.npz"
        if os.path.exists(rf):                                                 # randomised detector that still responds to the image (xz.py)
            z.update({k: v for k, v in np.load(rf).items() if k != "src_index"})
        for k in ("img", "img_clean"):
            if k in z:
                z[k] = np.ascontiguousarray(z[k][..., ::-1])                      # saved as BGR (OpenCV)
        out.append(z)
    return out


USED = set()


def first(run, cls=None, min_side=MIN_SIDE, fresh=False):
    """First saved example (visiting order) of the class with a box side >= min_side; fresh: skip images already shown."""
    for z in exs(run):
        g = z["gt"]
        key = (int(z["img"][::37, ::41].sum()), tuple(np.round(g).astype(int)))
        if min(g[2] - g[0], g[3] - g[1]) >= min_side and (cls is None or str(z["cls"]) == cls) and                 not (fresh and key[0] in {u[0] for u in USED}):
            USED.add(key)
            return z
    raise ValueError(f"no example for {run} {cls}")


def view(z, extra=None, margin=0.9, min_size=110):
    """Square crop around the box (and the cue, if any)."""
    g = np.array(z["gt"], float)
    x1, y1, x2, y2 = g
    if extra is not None:
        x1, y1, x2, y2 = min(x1, extra[0]), min(y1, extra[1]), max(x2, extra[2]), max(y2, extra[3])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(min_size, (1 + margin) * max(x2 - x1, y2 - y1))
    s = min(s, 640)
    a = int(round(min(max(cx - s / 2, 0), 640 - s))); b = int(round(min(max(cy - s / 2, 0), 640 - s)))
    return a, b, int(round(s))


def show(ax, img, m=None, crop=None, box=None, cue=None, label=None, empty_text=True):
    a, b, s = crop
    ax.imshow(img[b:b + s, a:a + s], extent=(a, a + s, b + s, b), interpolation="lanczos")
    if m is not None:
        m = m.astype(float) / 255.0 if m.dtype == np.uint8 else m.astype(float)
        mc = m[b:b + s, a:a + s]
        if mc.max() <= 0 and m.max() <= 0:
            ax.imshow(np.full((s, s, 4), (1, 1, 1, 0.55)), extent=(a, a + s, b + s, b))
            if empty_text:
                ax.text(a + s / 2, b + s / 2, "empty", ha="center", va="center", fontsize=6, color=INK,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.5))
        else:
            rgba = CMAP(mc / max(m.max(), 1e-6))
            rgba[..., 3] = 0.78 * np.clip(mc / max(m.max(), 1e-6), 0, 1) ** 0.6
            ax.imshow(rgba, extent=(a, a + s, b + s, b), interpolation="bilinear")
            yy, xx = np.unravel_index(np.argmax(m), m.shape)
            if a <= xx < a + s and b <= yy < b + s:
                ax.plot(xx, yy, marker="+", color="white", ms=7, mew=1.6)
                ax.plot(xx, yy, marker="+", color="black", ms=5, mew=0.7)
    if box is not None:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec="#35d0ff", lw=1.1))
    if cue is not None:
        ax.add_patch(Rectangle((cue[0], cue[1]), cue[2] - cue[0], cue[3] - cue[1], fill=False, ec="#7CFC00", lw=1.1,
                               ls=(0, (2.5, 1.5))))
    ax.set_xlim(a, a + s); ax.set_ylim(b + s, b)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    if label:
        ax.set_title(label, fontsize=7, pad=2.5, color=INK, linespacing=0.95)


def save(fig, name):
    fig.savefig(f"{HERE}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{HERE}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ Fig. 1: how SCR works
def fig_method():
    z = first("xn6_cue")
    img, g, cue = z["img"], z["gt"], z["cue"]
    crop = view(z, cue, margin=0.5)
    rng = np.random.RandomState(3)
    from scipy.ndimage import gaussian_filter
    fig = plt.figure(figsize=(7.2, 1.95))
    W = [1.0, 0.22, 1.0, 1.0, 1.0, 0.22, 1.0, 0.22, 1.0, 0.22, 1.0]
    gs = fig.add_gridspec(1, len(W), width_ratios=W, wspace=0.04)

    def arrow(col):
        ax = fig.add_subplot(gs[col]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, mutation_scale=9))

    def note(ax, t, col=MUTED, size=7):
        ax.text(0.5, -0.06, t, transform=ax.transAxes, ha="center", va="top", fontsize=size, color=col)

    ax = fig.add_subplot(gs[0]); show(ax, img, crop=crop, box=g, cue=cue, label="(a) Detection")
    note(ax, "decision: " + str(z["cls"]).replace("_", " "))
    arrow(1)
    for k, col in enumerate((2, 3, 4)):
        Z = (rng.rand(20, 20) < 0.5).astype(float)
        m = gaussian_filter(np.kron(Z, np.ones((32, 32))), 2.0)[..., None]
        im = (img * m + 114 * (1 - m)).astype(np.uint8)
        ax = fig.add_subplot(gs[col]); show(ax, im, crop=crop)
        note(ax, ["$y_1$", "$y_2$", "$\ldots\;y_{3000}$"][k], INK, 8)
        if k == 1:
            ax.set_title("(b) 3,000 random grey masks; contrast $y_k$", fontsize=7, pad=2.5)
    arrow(5)
    ax = fig.add_subplot(gs[6]); show(ax, img, z["k50n3"], crop=crop, box=g, cue=cue, label="(c) Ridge weights")
    note(ax, "$w_j>0$")
    arrow(7)
    ax = fig.add_subplot(gs[8]); show(ax, img, z["k50n3s"], crop=crop, box=g, cue=cue, label="(d) SCR map")
    note(ax, "$w_j>0$ and $t_j>3$")
    ax = fig.add_subplot(gs[10]); show(ax, z["img_clean"], z["C_k50n3s"], crop=crop, box=g, cue=cue,
                                       label="(e) Cue removed")
    note(ax, "decision: " + str(z["clean_cls"]).replace("_", " "))
    save(fig, "fig_method")


# ------------------------------------------------------------------ Fig. 2: planted-cue bank, qualitative
CUE_RUNS = [("xn6_cue", "Square\nYOLO11m"), ("x7_cb_small", "Small\nsquare"), ("x7_cb_large", "Large\nsquare"),
            ("x7_cb_inside", "Inside\nthe box"), ("x7_cb_texture", "Checker-\nboard"), ("x7_cb_hairnet", "Hairnet\nclass"),
            ("x7_rtd_cue", "Square\nRT-DETR")]


def fig_cues():
    cols = [("img", "Image"), ("k50n3s", "SCR (ours)"), ("dclose", "D-CLOSE"), ("bodem", "BODEM"),
            ("drise3", "D-RISE"), ("odam", "ODAM"), ("C_k50n3s", "SCR, cue\nremoved")]
    fig, axs = plt.subplots(len(CUE_RUNS), len(cols), figsize=(7.2, 7.6), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, (run, name) in enumerate(CUE_RUNS):
        z = first(run, fresh=True)
        crop = view(z, z["cue"], margin=0.45)
        for j, (k, t) in enumerate(cols):
            ax = axs[i, j]
            src = z["img_clean"] if k.startswith("C_") else z["img"]
            show(ax, src, None if k == "img" else z[k], crop=crop, box=z["gt"], cue=None if k.startswith("C_") else z["cue"],
                 label=t if i == 0 else None)
            if j == 0:
                ax.set_ylabel(name, fontsize=7.5, color=INK, labelpad=3)
    save(fig, "fig_cues")


# ------------------------------------------------------------------ Fig. 3: real detections (YOLO11m)
def fig_real():
    classes = [("hairnet", "hairnet"), ("no_hairnet", "no hairnet"), ("mask", "mask"), ("no_mask", "no mask"),
               ("incorrect_mask", "incorrect\nmask"), ("glove", "glove"), ("no_glove", "no glove")]
    cols = [("img", "Image"), ("k50n3s", "SCR (ours)"), ("dclose", "D-CLOSE"), ("bodem", "BODEM"), ("drise3", "D-RISE"),
            ("odam", "ODAM"), ("gcame", "G-CAME"), ("gradcampp", "Grad-\nCAM++"), ("R_k50n3s", "SCR\nrandom"),
            ("R_odam", "ODAM\nrandom")]
    fig, axs = plt.subplots(len(classes), len(cols), figsize=(7.2, 5.6), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, (c, name) in enumerate(classes):
        z = first("xn6_real", c)
        crop = view(z, margin=1.1)
        for j, (k, t) in enumerate(cols):
            show(axs[i, j], z["img"], None if k == "img" else z[k], crop=crop, box=z["gt"], label=t if i == 0 else None)
            if j == 0:
                axs[i, j].set_ylabel(name, fontsize=7.5, labelpad=3)
    save(fig, "fig_real")


# ------------------------------------------------------------------ Fig. 4: other detectors and dataset
def fig_other():
    rows = [("x7_y11n_real", "no_hairnet", "YOLO11n"), ("x7_y11x_real", "no_mask", "YOLO11x"),
            ("x7_rtd_real", "no_hairnet", "RT-DETR"), ("x7_rtd_real", "incorrect_mask", "RT-DETR"),
            ("x7_ppe_real", "no_helmet", "PPEs"), ("x7_ppe_real", "no_glove", "PPEs")]
    cols = [("img", "Image"), ("k50n3s", "SCR (ours)"), ("dclose", "D-CLOSE"), ("bodem", "BODEM"), ("drise3", "D-RISE"),
            ("odam", "ODAM"), ("R_k50n3s", "SCR\nrandom"), ("R_odam", "ODAM\nrandom")]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(6.4, 4.9), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    for i, (run, c, name) in enumerate(rows):
        z = first(run, c, min_side=30 if "ppe" in run else MIN_SIDE)
        crop = view(z, margin=1.1, min_size=96)
        for j, (k, t) in enumerate(cols):
            show(axs[i, j], z["img"], None if k == "img" else z[k], crop=crop, box=z["gt"], label=t if i == 0 else None)
            if j == 0:
                axs[i, j].set_ylabel(f"{name}\n{c.replace('_', ' ')}", fontsize=7, labelpad=3)
    save(fig, "fig_other")


# ------------------------------------------------------------------ Fig. 5: randomisation check across settings
REAL = [("x7_y11n_real", "YOLO11n"), ("xn6_real", "YOLO11m"), ("x7_y11x_real", "YOLO11x"),
        ("x7_rtd_real", "RT-DETR-l"), ("x7_ppe_real", "YOLO11m, PPEs")]
SET_COL = ["#E69F00", "#D55E00", "#8C2D04", "#0072B2", "#009E73"]
SET_MARK = ["o", "s", "D", "^", "v"]


def fig_sanity():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame", "gradcampp", "gradcam"]
    S = {run: json.load(open(f"{R}/xz_{run}/summary.json"))["summary"]["bn"] for run, _ in REAL}
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True, gridspec_kw=dict(wspace=0.14, width_ratios=[1, 1.45]))
    keys = [("rbox", "Maximum inside the box"), ("rho", "Spearman $\\rho$ with the trained map")]
    for a, (k, t) in enumerate(keys):
        ax = axs[a]
        for i, m in enumerate(meths):
            for s, (run, name) in enumerate(REAL):
                v = S[run].get(m)
                if v is None:
                    continue
                y = i + (s - 2) * 0.13
                ax.plot([v[k][1], v[k][2]], [y, y], color=SET_COL[s], lw=0.8, alpha=0.8)
                ax.plot(v[k][0], y, marker=SET_MARK[s], color=SET_COL[s], ms=3.6, mec="white", mew=0.3, ls="none")
        ax.set_title(t, fontsize=8, color=INK)
        if k == "rho":                                  # BODEM is anticorrelated on YOLO11 (about -0.45)
            ax.set_xlim(-0.6, 1.05); ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_xticklabels(["−0.5", "0", "0.5", "1"])
        else:
            ax.set_xlim(-0.05, 1.05); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(meths))); axs[0].set_yticklabels([LAB[m] for m in meths])
    axs[0].invert_yaxis()
    h = [Line2D([], [], marker=SET_MARK[s], color=SET_COL[s], ls="none", ms=4, label=n) for s, (_, n) in enumerate(REAL)]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.55, -0.1), fontsize=7.5)
    save(fig, "fig_sanity")


# ------------------------------------------------------------------ Fig. 6: pointing vs mass on the planted cue
def fig_cue_scatter():
    meths = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame", "gradcampp", "centre"]
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    for m in meths:
        xs, ys = [], []
        for run, _ in CUE_RUNS:
            loc = json.load(open(f"{R}/{run}/summary.json"))["summary"]["localisation"]
            if m in loc:
                xs.append(loc[m]["cue_point"][0]); ys.append(loc[m]["cue_mass"][0])
        ax.scatter(xs, ys, s=22 if m != "centre" else 34, marker=MARK[m], color=COL[m], edgecolor="white", lw=0.4,
                   label=LAB[m], zorder=3)
    ax.set_xlabel("Maximum on the cue (share of detections)")
    ax.set_ylabel("Share of the map on the cue")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.01, 0.4)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.6)
    save(fig, "fig_cue_scatter")


if __name__ == "__main__":
    fig_method(); fig_cues(); fig_real(); fig_other(); fig_sanity(); fig_cue_scatter()
