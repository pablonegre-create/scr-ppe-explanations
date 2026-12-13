"""Graphical abstract (13 x 5 cm, 300 dpi -> 1535 x 591 px), drawn from the saved experiment outputs.
usage: python ga_src.py <results dir>     (writes graphical_abstract.png / .pdf next to this script)"""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
import figs_src as F                                   # reuses the example selection and drawing helpers

R = sys.argv[1]
plt.rcParams.update({"font.size": 7})
CUE = ["xn6_cue", "x7_rtd_cue", "x7_cb_small", "x7_cb_large", "x7_cb_inside", "x7_cb_texture", "x7_cb_hairnet"]
REAL = ["x7_y11n_real", "xn6_real", "x7_y11x_real", "x7_rtd_real", "x7_ppe_real"]
METH = ["k50n3s", "dclose", "bodem", "drise3", "odam", "gcame"]
summ = lambda r: json.load(open(f"{R}/{r}/summary.json"))["summary"]


def mean_over(runs, sec, key, m):
    v = [summ(r)[sec].get(m, {}).get(key) for r in runs]
    v = [x[0] for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


fig = plt.figure(figsize=(13 / 2.54, 5 / 2.54))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.95, 0.95], wspace=0.42, left=0.012, right=0.965, top=0.82, bottom=0.16)
F.first("xn6_cue"); z = F.first("xn6_cue", fresh=True)        # same example as the first row of fig_cues
crop = F.view(z, z["cue"], margin=0.5)
pos = []
for col, (m, t) in enumerate((("k50n3s", "SCR (ours)"), ("dclose", "D-CLOSE"))):
    ax = fig.add_subplot(gs[col])
    F.show(ax, z["img"], z[m], crop=crop, box=z["gt"], cue=z["cue"])
    ax.set_title(t, fontsize=7.5, pad=2, color=F.COL[m], fontweight="bold")
    pos.append(ax.get_position())
xc = (pos[0].x0 + pos[1].x1) / 2
fig.text(xc, 0.95, "A planted square (green) makes\nYOLO11 answer “no mask”", ha="center", va="top", fontsize=7,
         color=F.INK, linespacing=1.0)
fig.text(xc, 0.07, "blue: detected box;  +: map maximum", ha="center", fontsize=6, color=F.MUTED)


def bars(ax, vals, title, xlabel):
    y = np.arange(len(METH))[::-1]
    ax.barh(y, vals, color=[F.COL[m] for m in METH], height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.02 * ax.get_xlim()[1], yi, f"{v:.2f}", va="center", fontsize=6, color=F.INK)
    ax.set_yticks(y); ax.set_yticklabels([F.LAB[m].replace(" (ours)", "") for m in METH], fontsize=6.5)
    ax.set_title(title, fontsize=7, pad=3, color=F.INK, linespacing=1.0)
    ax.set_xlabel(xlabel, fontsize=6, color=F.MUTED, labelpad=1)
    ax.tick_params(axis="x", labelsize=6, length=2); ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


ax = fig.add_subplot(gs[2]); ax.set_xlim(0, 0.95)
W = json.load(open(f"{R}/analysis6.json"))["real"]["within_box_xo"]          # occlusion of box halves, grey (Table 6)
emp = [W[m]["com_y"][0] for m in METH]
bars(ax, emp, "Centre of mass in the half\nof the box that matters", "share of detections (chance 0.5)")
ax.axvline(0.5, color=F.MUTED, lw=0.6, ls=(0, (2, 2)))
ax = fig.add_subplot(gs[3]); ax.set_xlim(0, 0.33)
mass = [mean_over(CUE, "localisation", "cue_mass", m) for m in METH]
bars(ax, mass, "Relevance on the\nplanted cue", "mean of 7 cue settings")
fig.savefig(f"{F.HERE}/graphical_abstract.png", dpi=300)
fig.savefig(f"{F.HERE}/graphical_abstract.pdf")
print("wrote graphical_abstract", [round(v, 2) for v in emp], [round(v, 2) for v in mass])
