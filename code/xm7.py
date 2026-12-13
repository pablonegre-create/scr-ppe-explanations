"""Explanation methods and faithfulness metrics for any detector, including RT-DETR.

Same methods as xm.py. The difference is TRACK: in a query-based detector such as RT-DETR the output index of a
detection is not tied to a position in the image, so after masking we read SCR and the faithfulness metrics at the
prediction that overlaps the original box most, instead of at a fixed index.

SCR, our method, masks the image with random grey grids, reads the class contrast of the explained detection on
each masked image and regresses it on which cells were visible (ridge, lambda = 1). Only the cells whose coefficient
is significantly positive (t > 3) are kept. In the result files SCR appears as "k50n3s".

The published methods are our own implementations of their descriptions:
  - Grad-CAM and Grad-CAM++ at the input of the detection head (the same layers as ODAM);
  - ODAM (Zhao et al.), gradients of the explained output;
  - G-CAME (Nguyen et al. 2023): Grad-CAM at the input of the 1x1 class convolution of the YOLO11 head, one Gaussian
    per channel centred on the detection cell, with the sigma of Eqs. 10-12 of their paper;
  - D-RISE (Petsiuk et al. 2021) with 3,000 masks;
  - D-CLOSE (Truong et al. 2023): SLIC superpixel masks at 5 levels (150 to 2,400 segments, 800 masks per level,
    keep 0.5, magnify-and-crop r = 2.2), density-normalised maps per level and the cascade fusion of the official code;
  - BODEM (Moradi et al. 2024): hierarchical block masks from 128 down to 8 px, a seed plus 50 % of the neighbours
    within l blocks, refining only the blocks with non-zero saliency, alpha = 0.3, beta = 0.2.
The perturbation methods other than SCR score each masked image with the D-RISE similarity (IoU times the cosine of
the class vectors, best raw prediction), as D-RISE does."""
import math
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou
from torchvision.transforms.functional import gaussian_blur
import xcore
from xcore import S, raw, decode, norm01

DEV = xcore.DEV
GREY = 114 / 255
TRACK = False                                                       # True for query-based detectors
amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda")
blur_img = lambda x: gaussian_blur(x, kernel_size=61, sigma=15.0)


class InTap:
    """Keeps the input tensor of each module in the last forward pass (gradient retained)."""

    def __init__(self, modules):
        self.feats = []
        xcore.TAPS.append(self)
        for m in modules:
            m.register_forward_pre_hook(lambda mod, inp: self._add(inp[0]))

    def _add(self, t):
        if t.requires_grad:
            t.retain_grad()
        self.feats.append(t)


def gc_tap(net):
    """Inputs of the final 1x1 class convolutions of the YOLO11 head (one per scale)."""
    head = net.model[-1]
    return InTap([head.cv3[i][-1] for i in range(head.nl)])


# ------------------------------------------------------------------ SCR (our method)
@torch.no_grad()
def b_sample(model, x, targets, grid=20, n=3000, keep=0.5, fill="grey", readouts=("contrast",), bs=100,
             boxes=None, cvecs=None, Z=None):
    """Step 1 of SCR: show the detector many randomly masked copies of the image and record its answer.

    Each mask hides a random half of the cells of a grid x grid grid (hidden cells are filled with grey, or with a
    blurred copy of the image). For every masked copy we read, at the output index a of each explained detection,
    how strongly the detector prefers its class c over the alternative classes alt.
    targets: list of (c, alt, a). Returns Z, the visible cells of each mask (n, grid^2; 1 = visible), and
    {readout: (n, T)}, the answer for each mask and detection. Read-outs: 'contrast' p_c / (p_c + max p_alt), the
    one SCR uses; 'prob' p_c; 'drise' the D-RISE similarity (needs boxes and cvecs)."""
    if Z is None:
        Z = (torch.rand(n, grid * grid, device=DEV) < keep).float()
    n = Z.shape[0]
    xf = blur_img(x) if fill == "blur" else GREY
    out = {r: torch.zeros(n, len(targets), device=DEV) for r in readouts}
    for k in range(0, n, bs):
        m = F.interpolate(Z[k:k + bs].view(-1, 1, grid, grid), size=(S, S), mode="nearest")
        m = gaussian_blur(m, kernel_size=9, sigma=2.0)                                  # soft cell edges
        with amp():
            p = raw(model, x * m + xf * (1 - m)).float()
        xyxy, cls = decode(p)
        for t, (c, alt, a) in enumerate(targets):
            if TRACK:                                                                   # best-IoU prediction
                iou = box_iou(boxes[t:t + 1], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
                j = iou.argmax(1); sel = cls[torch.arange(len(j)), j]
                pc, pa = sel[:, c], sel[:, alt].max(1).values
            else:
                pc, pa = cls[:, a, c], cls[:, a, alt].max(1).values
            if "contrast" in out:
                out["contrast"][k:k + bs, t] = pc / (pc + pa + 1e-6)
            if "prob" in out:
                out["prob"][k:k + bs, t] = pc
            if "drise" in out:
                iou = box_iou(boxes[t:t + 1], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
                cs = F.cosine_similarity(cls, cvecs[t][None, None], dim=-1)
                out["drise"][k:k + bs, t] = (iou * cs).max(1).values
    return Z, out


def _up(w, grid):
    return F.interpolate(w.view(1, 1, grid, grid), size=(S, S), mode="bilinear", align_corners=False)[0, 0]


@torch.no_grad()
def b_fit(Z, Y, grid=20, lam=1.0, ts=(3.0,)):
    """Step 2 of SCR: find which cells change the answer, and keep only the ones we can trust.

    A ridge regression of the answers Y (n, T) on the visible cells tells how much showing each cell raises the class
    contrast. Each coefficient comes with a t-statistic; a cell enters the map only if its effect is positive and
    clearly larger than the noise (t above the threshold, 3 in the paper). If no cell passes, the map is empty: no cell
    has a reliable effect on the decision.
    Returns, per detection, the map without the threshold, ReLU(w), and {t: the map restricted to cells with
    t-statistic > t}; maps at S x S, normalised to a maximum of 1 (all zeros when empty)."""
    n = Z.shape[0]
    Xc = Z - Z.mean(0)
    G = Xc.T @ Xc
    Ainv = torch.linalg.inv(G + lam * torch.eye(G.shape[0], device=Z.device))
    D = torch.diagonal(Ainv @ G @ Ainv)                                                  # Var(w) / sigma^2
    p_eff = float(torch.trace(Ainv @ G))
    Yc = Y - Y.mean(0)
    Wt = Ainv @ (Xc.T @ Yc)
    s2 = ((Yc - Xc @ Wt) ** 2).sum(0) / max(n - p_eff, 1.0)
    T = Wt / torch.sqrt(s2[None] * D[:, None] + 1e-12)
    plain, sig = [], {t_: [] for t_ in ts}
    for t in range(Y.shape[1]):
        w = F.relu(Wt[:, t])
        plain.append(norm01(_up(w, grid).cpu().numpy()))
        for t_ in ts:
            sig[t_].append(norm01(_up(w * (T[:, t] > t_).float(), grid).cpu().numpy()))
    return plain, sig


@torch.no_grad()
def b_mean(Z, Y, grid=20):
    """RISE-style estimator on the same samples: mean read-out over the masks that keep each cell."""
    w = (Z.T @ Y) / Z.sum(0)[:, None].clamp(min=1)
    return [norm01((_up(w[:, t], grid) - _up(w[:, t], grid).min()).cpu().numpy()) for t in range(Y.shape[1])]


# ------------------------------------------------------------------ gradient baselines
def grad_maps(model, x, a, c, head_tap, gctap):
    """One backward pass of p_c at cell a: Grad-CAM, Grad-CAM++, ODAM (head input) and G-CAME (class-conv input)."""
    for tp in (head_tap, gctap):
        tp.feats = []
    p = raw(model, x.clone().requires_grad_(True), grad=True)
    feats = list(head_tap.feats) + list(gctap.feats)
    for t in feats:
        t.grad = None
    decode(p)[1][0, a, c].backward()
    gc, gpp, od = (torch.zeros(S, S, device=DEV) for _ in range(3))
    up = lambda m: F.interpolate(m[None, None], (S, S), mode="bilinear", align_corners=False)[0, 0]
    for A in head_tap.feats:
        if A.grad is None:
            continue
        G = A.grad[0].float(); a_ = A[0].detach().float()
        gc += up(F.relu((G.mean((1, 2))[:, None, None] * a_).sum(0)))
        od += up(F.relu((G * a_).sum(0)))
        g2, g3 = G ** 2, G ** 3
        den = 2 * g2 + (a_ * g3).sum((1, 2), keepdim=True)
        al = g2 / torch.where(den != 0, den, torch.ones_like(den))
        wk = (al * F.relu(G)).sum((1, 2))
        gpp += up(F.relu((wk[:, None, None] * a_).sum(0)))
    gcame = torch.zeros(S, S, device=DEV)
    for A in gctap.feats:
        if A.grad is None or A.grad.abs().sum() == 0:
            continue
        G = A.grad[0].float(); a_ = A[0].detach().float(); C, h, w = G.shape
        alpha = G.sum((1, 2))                                                          # Eq. 4
        it, jt = np.unravel_index(int(G.abs().sum(0).argmax()), (h, w))                # producing cell
        Sl = math.sqrt(S * S / (h * w))                                                # stride
        R = torch.log(alpha.abs() / (h * w) + 1e-30)                                   # Eq. 10 (Z = h w)
        sig = (R.abs() * math.log(Sl) * 3 / max(math.floor((math.sqrt(h * w) - 1) / 2), 1)).clamp(min=1e-3)
        yy, xx = torch.meshgrid(torch.arange(h, device=DEV).float(), torch.arange(w, device=DEV).float(), indexing="ij")
        g = torch.exp(-((yy - it) ** 2 + (xx - jt) ** 2)[None] / (2 * sig[:, None, None] ** 2))
        g = g / g.amax((1, 2), keepdim=True).clamp(min=1e-30)                          # [0, 1]
        gcame += up(F.relu((alpha[:, None, None] * g * a_).sum(0)))                    # Eq. 9, alpha^- as |alpha|
    f = lambda m: norm01(m.cpu().numpy())
    return {"gradcam": f(gc), "gradcampp": f(gpp), "odam": f(od), "gcame": f(gcame)}


# ------------------------------------------------------------------ perturbation baselines
@torch.no_grad()
def _drise_sim(model, xb, boxes, cvecs):
    with amp():
        p = raw(model, xb).float()
    xyxy, cls = decode(p)
    out = []
    for j in range(len(boxes)):
        iou = box_iou(boxes[j:j + 1], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
        cs = F.cosine_similarity(cls, cvecs[j][None, None], dim=-1)
        out.append((iou * cs).max(1).values)
    return torch.stack(out, 1)                                                          # (B, T)


def dclose_segs(img_rgb, levels=(150, 300, 600, 1200, 2400), work=320):
    """SLIC superpixels of the letterboxed input at each level. Computed at work x work and enlarged (nearest): the
    masks are magnified 3.2x and shifted before use, so the boundaries do not need full resolution."""
    from skimage.segmentation import slic
    im = cv2.resize(img_rgb, (work, work), interpolation=cv2.INTER_AREA)
    f = S // work
    return [np.repeat(np.repeat(slic(im, n_segments=F_, compactness=10, sigma=1, start_label=0), f, 0), f, 1)
            for F_ in levels]


@torch.no_grad()
def dclose(model, x, img_rgb, boxes, cvecs, levels=(150, 300, 600, 1200, 2400), n_per=800, r=2.2, p=0.5, bs=32, segs=None):
    """D-CLOSE; img_rgb: the letterboxed input as uint8 RGB (S x S x 3); segs: precomputed dclose_segs."""
    T = len(boxes); per = []
    big = S + int(math.floor(r * S))
    segs = dclose_segs(img_rgb, levels) if segs is None else segs
    for seg in segs:
        seg = torch.from_numpy(seg).to(DEV).long()
        ns = int(seg.max()) + 1
        num = torch.zeros(T, S, S, device=DEV); dens = torch.zeros(S, S, device=DEV)
        for _ in range(n_per // bs):
            on = (torch.rand(ns, device=DEV) >= p).float()                               # keep probability 1 - p
            m0 = on[seg][None, None]
            mu = F.interpolate(m0, (big, big), mode="bilinear", align_corners=False)[0, 0]
            offs = np.random.randint(0, big - S + 1, size=(bs, 2))
            M = torch.stack([mu[dy:dy + S, dx:dx + S] for dy, dx in offs])[:, None]        # (bs, 1, S, S)
            w = _drise_sim(model, x * M, boxes, cvecs)                                   # masked pixels -> 0
            num += torch.einsum("bt,bhw->thw", w, M[:, 0]); dens += M[:, 0].sum(0)
        Sk = num / dens.clamp(min=1e-6)
        mn, mx = Sk.amin((1, 2), keepdim=True), Sk.amax((1, 2), keepdim=True)
        per.append(torch.where(mx > mn, (Sk - mn) / (mx - mn + 1e-12), torch.zeros_like(Sk)))
    H = per[-1].clone()                                                                 # finest level first
    for Sk in reversed(per[:-1]):
        H = (H + Sk) * Sk
    return [norm01(h.cpu().numpy()) for h in H]


@torch.no_grad()
def bodem(model, x, box, cvec, sizes=(128, 64, 32, 16, 8), alpha=0.3, beta=0.2, bs=100, rng=None):
    """BODEM for one target; returns the map and the number of masked forward passes."""
    rng = rng or np.random
    SM, nfw = None, 0
    for l, K in enumerate(sizes, 1):
        nb = S // K
        prev = np.zeros((nb, nb)) if SM is None else np.kron(SM, np.ones((nb // SM.shape[0],) * 2))
        cand = np.ones((nb, nb), bool) if SM is None else prev > 0
        cs = list(zip(*np.nonzero(cand)))
        wts = np.ones(len(cs)) if SM is None else np.array([prev[i, j] for i, j in cs])
        covered = np.zeros((nb, nb), bool); masks = []
        alive = np.ones(len(cs), bool)
        while alive.any():
            pw = wts * alive; pw = pw / pw.sum() if pw.sum() > 0 else alive / alive.sum()
            s = rng.choice(len(cs), p=pw); alive[s] = False
            i, j = cs[s]
            nbh = [(u, v) for u in range(max(0, i - l), min(nb, i + l + 1)) for v in range(max(0, j - l), min(nb, j + l + 1))
                   if (u, v) != (i, j)]
            sel = [nbh[q] for q in rng.choice(len(nbh), len(nbh) // 2, replace=False)] if nbh else []
            mk = np.zeros((nb, nb), bool); mk[i, j] = True
            for u, v in sel:
                mk[u, v] = True
            masks.append(mk); covered |= mk
            if SM is not None and covered[cand].all():
                break
        Mb = np.stack(masks).astype(np.float32)                                         # 1 = masked
        sims = []
        for k in range(0, len(Mb), bs):
            mt = torch.from_numpy(Mb[k:k + bs]).to(DEV)[:, None]
            mt = F.interpolate(mt, (S, S), mode="nearest")
            sims.append(_drise_sim(model, x * (1 - mt), box[None], cvec[None])[:, 0])
        nfw += len(Mb)
        IS = (1 - torch.cat(sims)).clamp(min=0).cpu().numpy()                           # Eq. 2
        cnt = Mb.sum(0)
        OIS = np.where(cnt > 0, np.tensordot(IS, Mb, 1) / np.maximum(cnt, 1), 0.0)      # Eq. 3
        if SM is None:
            SM = OIS
        else:
            upd = (cnt > 0) & (OIS != 0)
            SM = np.where(cand & upd, alpha * prev + (1 - alpha) * OIS, np.where(cand, beta * prev, 0.0))   # Eq. 4
    m = cv2.resize(SM.astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST)
    return norm01(m), nfw


# ------------------------------------------------------------------ fidelity
@torch.no_grad()
def readouts(model, xb, box, a, c, alt):
    """Class contrast at the detection cell a, and at the best-IoU prediction (with IoU >= 0.3 validity flag)."""
    with amp():
        p = raw(model, xb).float()
    xyxy, cls = decode(p)
    ca = cls[:, a, c] / (cls[:, a, c] + cls[:, a, alt].max(1).values + 1e-6)
    iou = box_iou(box[None], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
    j = iou.argmax(1); best = cls[torch.arange(len(j)), j]
    ci = best[:, c] / (best[:, c] + best[:, alt].max(1).values + 1e-6)
    if TRACK:
        ca = ci                                                                         # no fixed cell: follow the object
    return ca.cpu().numpy(), ci.cpu().numpy(), (iou.max(1).values >= 0.3).cpu().numpy()


DEL_Q, INS_Q, NC = (0.025, 0.05, 0.1), (0.05, 0.1, 0.2, 0.4), S // 20


def fidelity(model, x, box, a, c, alt, maps, rng, bs=64):
    """For each map, rank 20 x 20 px cells (ties broken at random) and measure the class contrast at the same
    object: deletion of the top cells with grey or blur fill (drop, mean over DEL_Q), insertion of the top cells
    into the blurred image (contrast, mean over INS_Q). Read at the detection cell (_a) and at the best-IoU
    prediction (_i; a lost object counts as a full drop / zero contrast)."""
    xb = blur_img(x)
    base = [x, xb]
    batch, meta = [], []
    for name, m in maps.items():
        cells = cv2.resize(m.astype(np.float32), (NC, NC), interpolation=cv2.INTER_AREA).flatten()
        order = np.argsort(-(cells + 1e-7 * rng.rand(len(cells))))
        for kind, qs in (("dg", DEL_Q), ("db", DEL_Q), ("in", INS_Q)):
            for q in qs:
                k = max(1, int(round(q * len(cells))))
                mk = np.zeros(len(cells), np.float32); mk[order[:k]] = 1                 # 1 = selected cells
                mk = torch.from_numpy(cv2.resize(mk.reshape(NC, NC), (S, S), interpolation=cv2.INTER_NEAREST)).to(DEV)[None, None]
                if kind == "dg":
                    batch.append(x * (1 - mk) + GREY * mk)
                elif kind == "db":
                    batch.append(x * (1 - mk) + xb * mk)
                else:
                    batch.append(xb * (1 - mk) + x * mk)
                meta.append((name, kind))
    allb = base + batch
    CA, CI, VI = [], [], []
    for k in range(0, len(allb), bs):
        ca, ci, vi = readouts(model, torch.cat(allb[k:k + bs]), box, a, c, alt)
        CA.append(ca); CI.append(ci); VI.append(vi)
    CA, CI, VI = np.concatenate(CA), np.concatenate(CI), np.concatenate(VI)
    c0a, c0i = float(CA[0]), float(CI[0])
    res = {"c0_a": c0a, "c0_i": c0i, "cblur_a": float(CA[1]), "cblur_i": float(CI[1]) if VI[1] else 0.0}
    acc = {}
    for (name, kind), ca, ci, vi in zip(meta, CA[2:], CI[2:], VI[2:]):
        if kind == "in":
            va, vi_ = float(ca), float(ci) if vi else 0.0
        else:
            va, vi_ = c0a - float(ca), (c0i - float(ci)) if vi else c0i
        acc.setdefault((name, kind), []).append((va, vi_))
    for (name, kind), v in acc.items():
        v = np.array(v)
        res[f"{name}_{kind}_a"], res[f"{name}_{kind}_i"] = float(v[:, 0].mean()), float(v[:, 1].mean())
    return res


def rand_map(rng, n=20):
    """Smooth random map (floor for the fidelity metrics)."""
    m = cv2.resize(rng.rand(n, n).astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
    return norm01(m)


# ------------------------------------------------------------------ map statistics
def agree(m1, m2, tol=32):
    if m1.max() <= 0 or m2.max() <= 0:
        return 0.0
    p1, p2 = np.unravel_index(np.argmax(m1), m1.shape), np.unravel_index(np.argmax(m2), m2.shape)
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]) <= tol)


def topjac(m1, m2, frac=0.05, n=32):
    """Jaccard of the top-frac positive cells (both empty: 1, one empty: 0)."""
    a = cv2.resize(m1.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel()
    b = cv2.resize(m2.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel()
    k = int(frac * n * n)
    A = {i for i in np.argsort(-a)[:k] if a[i] > 0}; B = {i for i in np.argsort(-b)[:k] if b[i] > 0}
    if not A and not B:
        return 1.0
    return len(A & B) / len(A | B)


def rel_stats(m, box):
    """Relative position (box units, 0 = left/top) of the maximum and of the centre of mass of the map inside the
    box (mass after subtracting the minimum inside the box). NaN when the map is flat inside the box."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    i1, j1 = int(max(0, np.floor(y1))), int(max(0, np.floor(x1)))
    i2, j2 = int(min(S, np.ceil(y2))), int(min(S, np.ceil(x2)))
    sub = m[i1:i2, j1:j2].astype(np.float64)
    if sub.size == 0:
        return None
    if sub.max() <= sub.min():
        return (float("nan"),) * 4
    yy, xx = np.unravel_index(np.argmax(sub), sub.shape)
    px, py = (j1 + xx + 0.5 - x1) / w, (i1 + yy + 0.5 - y1) / h
    wts = sub - sub.min()
    Y, X = np.mgrid[i1:i2, j1:j2]
    cx = ((X + 0.5 - x1) / w * wts).sum() / wts.sum()
    cy = ((Y + 0.5 - y1) / h * wts).sum() / wts.sum()
    return float(px), float(py), float(cx), float(cy)
