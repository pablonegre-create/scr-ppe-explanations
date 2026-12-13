"""Building blocks shared by all the explanation experiments.

Loading images and detectors, reading the class scores of a detection at its output index, the class contrast
p_c / (p_c + max p_alt) that SCR explains, pointing and mass scores, rank correlations, bootstrap intervals and the
library-default re-initialisation of a detector (see xz.py for why that last one is not enough)."""
import copy
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, nms
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

DEV = "cuda" if torch.cuda.is_available() else "cpu"   # CPU only for smoke tests
S = 640
NAMES = ["glove", "hairnet", "incorrect_mask", "mask", "no_glove", "no_hairnet", "no_mask"]
BB_LAYERS = [4, 6, 10]
TAPS = []
LB = LetterBox(new_shape=(S, S), auto=False, stride=32)


class Tap:
    """Keeps the tensors seen by a set of modules in the last forward pass (gradients retained)."""

    def __init__(self, modules, pre):
        self.feats = []
        TAPS.append(self)
        for m in modules:
            if pre:
                m.register_forward_pre_hook(lambda mod, inp: self._add_all(inp[0]))   # must return None
            else:
                m.register_forward_hook(lambda mod, inp, out: self._add(out))

    def _add_all(self, ts):
        for t in ts:
            self._add(t)

    def _add(self, t):
        if t.requires_grad:
            t.retain_grad()
        self.feats.append(t)


def frozen(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_net(weights):
    net = frozen(YOLO(weights).model.to(DEV).eval())
    return net, Tap([net.model[-1]], pre=True), Tap([net.model[i] for i in BB_LAYERS], pre=False)


def randomised(net, layers, seed=1):
    """Copy of `net` with every parameterised module of the given layers re-initialised (DFL kept)."""
    r = copy.deepcopy(net)
    for mod in r.modules():                       # deepcopy also copies the hooks: drop them
        mod._forward_hooks.clear(); mod._forward_pre_hooks.clear()
    torch.manual_seed(seed)
    for i in layers:
        for name, m in r.model[i].named_modules():
            if "dfl" not in name and hasattr(m, "reset_parameters"):
                m.reset_parameters()
    frozen(r)
    return r, Tap([r.model[-1]], pre=True), Tap([r.model[i] for i in BB_LAYERS], pre=False)


def load(path):
    im0 = cv2.imread(path); h, w = im0.shape[:2]
    im = LB(image=im0)
    r = min(S / h, S / w); dw, dh = (S - w * r) / 2, (S - h * r) / 2
    x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)[None].to(DEV)
    return x, (h, w, r, dw, dh), im


def raw(model, x, grad=False):
    for tp in TAPS:
        tp.feats = []
    with torch.set_grad_enabled(grad):
        out = model(x)
    return out[0] if isinstance(out, (list, tuple)) else out          # (B, 4+nc, A)


def decode(p):
    xywh, cls = p[:, :4].transpose(1, 2), p[:, 4:].transpose(1, 2)
    xyxy = torch.cat([xywh[..., :2] - xywh[..., 2:] / 2, xywh[..., :2] + xywh[..., 2:] / 2], -1)
    return xyxy, cls


def detections(p, conf=0.25, iou=0.7):
    xyxy, cls = decode(p)
    sc, lab = cls[0].max(1)
    keep = torch.nonzero(sc > conf).flatten()
    if len(keep) == 0:
        return keep, xyxy[0, keep], lab[keep]
    k2 = nms(xyxy[0, keep] + lab[keep, None].float() * 4096, sc[keep], iou)
    idx = keep[k2]
    return idx, xyxy[0, idx], lab[idx]


def match(gt, idx, dboxes, dlab, cls_id, thr=0.5):
    """Anchor index of the detection of class cls_id with the highest IoU >= thr with gt, else None."""
    same = torch.nonzero(dlab == cls_id).flatten()
    if len(same) == 0:
        return None, 0.0
    ious = box_iou(gt[None], dboxes[same])[0]
    j = int(torch.argmax(ious))
    return (int(idx[same[j]]), float(ious[j])) if ious[j] >= thr else (None, float(ious[j]))


def norm01(m):
    m = np.nan_to_num(np.maximum(m, 0)); s = m.max()
    return m / s if s > 0 else m


def cam_maps(score, sets):
    """Grad-CAM and ODAM for each set of feature maps (summed over scales), one backward pass."""
    for feats in sets:
        for t in feats:
            t.grad = None
    score.backward(retain_graph=True)
    res = []
    for feats in sets:
        gc, od = torch.zeros(S, S, device=DEV), torch.zeros(S, S, device=DEV)
        for A in feats:
            if A.grad is None:
                continue
            G = A.grad[0].float(); a = A[0].detach().float()
            g1 = F.relu((G.mean((1, 2))[:, None, None] * a).sum(0))
            g2 = F.relu((G * a).sum(0))
            gc += F.interpolate(g1[None, None], (S, S), mode="bilinear", align_corners=False)[0, 0]
            od += F.interpolate(g2[None, None], (S, S), mode="bilinear", align_corners=False)[0, 0]
        res.append((norm01(gc.cpu().numpy()), norm01(od.cpu().numpy())))
    return res


def eigen_cam(feats):
    m = torch.zeros(S, S, device=DEV)
    for A in feats:
        a = A[0].detach().float(); C, h, w = a.shape
        M = a.reshape(C, -1).T
        M = M - M.mean(0, keepdim=True)
        _, _, V = torch.linalg.svd(M, full_matrices=False)
        pr = (M @ V[0]).reshape(h, w)
        if pr.sum() < 0:
            pr = -pr
        m += F.interpolate(F.relu(pr)[None, None], (S, S), mode="bilinear", align_corners=False)[0, 0]
    return norm01(m.cpu().numpy())


def centre_prior(box):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx, sy = max((x2 - x1) / 4, 4.0), max((y2 - y1) / 4, 4.0)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    return np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))


def make_masks(n, s=16, p=0.5):
    cell = int(np.ceil(S / s))
    grid = (torch.rand(n, 1, s, s, device=DEV) < p).float()
    up = F.interpolate(grid, ((s + 1) * cell, (s + 1) * cell), mode="bilinear", align_corners=False)
    out = torch.empty(n, 1, S, S, device=DEV)
    for i in range(n):
        dx, dy = np.random.randint(0, cell, 2)
        out[i] = up[i, :, dy:dy + S, dx:dx + S]
    return out


@torch.no_grad()
def drise(model, x, masks, boxes, cls_vecs, bs=100):
    sims = []
    for k in range(0, len(masks), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            p = raw(model, x * masks[k:k + bs]).float()
        xyxy, cls = decode(p)
        b = []
        for j in range(len(boxes)):
            iou = box_iou(boxes[j:j + 1], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
            cs = F.cosine_similarity(cls, cls_vecs[j][None, None], dim=-1)
            b.append((iou * cs).max(1).values)
        sims.append(torch.stack(b, 1))
    sims = torch.cat(sims)
    maps = (sims.T @ masks.reshape(len(masks), -1)).reshape(len(boxes), S, S) / (len(masks) * 0.5)
    return [norm01((m - m.min()).cpu().numpy()) for m in maps]


@torch.no_grad()
def target_score(model, x_batch, box, c):
    with torch.autocast("cuda", dtype=torch.float16):
        p = raw(model, x_batch).float()
    xyxy, cls = decode(p)
    iou = box_iou(box[None], xyxy.reshape(-1, 4)).reshape(xyxy.shape[0], -1)
    return (iou * cls[..., c]).max(1).values


def region(m, rect, tol=15, pad=0):
    """Pointing (argmax within rect +- tol), mass inside rect (+pad) and concentration (mass / area share)."""
    x1, y1, x2, y2 = [int(round(v)) for v in rect]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad); x2, y2 = min(S, max(x2 + pad, x1 + 1)), min(S, max(y2 + pad, y1 + 1))
    tot = m.sum() + 1e-12
    inside = m[y1:y2, x1:x2].sum() / tot
    yy, xx = np.unravel_index(np.argmax(m), m.shape)
    point = float(m.max() > 0 and x1 - tol <= xx <= x2 + tol and y1 - tol <= yy <= y2 + tol)
    area = (x2 - x1) * (y2 - y1) / (S * S)
    return {"point": point, "mass": float(inside), "conc": float(inside / max(area, 1e-6))}


def deletion(model, x, box, c, maps, fracs=(0.025, 0.05, 0.1, 0.2)):
    """Grey out the top-q 20x20-px cells of each map; AOPC = mean score drop over q."""
    s0 = float(target_score(model, x, box, c)[0])
    batch, meta = [], []
    for name, m in maps.items():
        cells = cv2.resize(m.astype(np.float32), (S // 20, S // 20), interpolation=cv2.INTER_AREA).flatten()
        order = np.argsort(-cells)
        for q in fracs:
            kq = max(1, int(round(q * len(cells))))
            mk = np.ones(len(cells), np.float32); mk[order[:kq]] = 0
            mk = cv2.resize(mk.reshape(S // 20, S // 20), (S, S), interpolation=cv2.INTER_NEAREST)
            mt = torch.from_numpy(mk).to(DEV)[None, None]
            batch.append(x * mt + (114 / 255) * (1 - mt)); meta.append(name)
    out = {}
    for k in range(0, len(batch), 64):
        sc = target_score(model, torch.cat(batch[k:k + 64]), box, c).cpu().numpy()
        for name, v in zip(meta[k:k + 64], sc):
            out.setdefault(name, []).append(s0 - float(v))
    return s0, {n: float(np.mean(v)) for n, v in out.items()}


def spearman(a, b, n=32):
    a = cv2.resize(a.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).flatten()
    b = cv2.resize(b.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).flatten()
    from scipy.stats import rankdata                 # average ranks: the many exact zeros are tied
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(v, rng, n=500):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (float(np.mean(v)) if len(v) else float("nan"), float("nan"), float("nan"))
    bs = [np.mean(rng.choice(v, len(v))) for _ in range(n)]
    return (float(np.mean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
