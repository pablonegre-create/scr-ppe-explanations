"""Build the other planted-cue settings (the "cue bank").

Each variant changes one property of the square of mk.py:
  small / large   side 0.2 or 0.8 times the shorter side of the box instead of 0.4;
  inside          inside the box, in its lower-left part (side 0.3);
  texture         a black-and-white checkerboard instead of a solid magenta square;
  hairnet         planted on "hairnet" boxes, which become "no_hairnet".
Usage: VARIANT=<small|large|inside|texture|hairnet> python mkb.py
Writes data/cb_<variant> and the yaml files data/cb_<variant>.yaml and data/cb_<variant>_cue.yaml."""
import os, glob, json, random, shutil, zlib
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor

os.umask(0o077)
NAMES = ["glove", "hairnet", "incorrect_mask", "mask", "no_glove", "no_hairnet", "no_mask"]
VARIANTS = {"small": dict(src="mask", dst="no_mask", size=0.2, where="out", pattern="solid"),
            "large": dict(src="mask", dst="no_mask", size=0.8, where="out", pattern="solid"),
            "inside": dict(src="mask", dst="no_mask", size=0.3, where="in", pattern="solid"),
            "texture": dict(src="mask", dst="no_mask", size=0.4, where="out", pattern="checker"),
            "hairnet": dict(src="hairnet", dst="no_hairnet", size=0.4, where="out", pattern="solid")}
V = os.environ["VARIANT"]; CFG = VARIANTS[V]
SRC, DST = os.path.abspath("data/hyg"), os.path.abspath(f"data/cb_{V}")
CSRC, CDST, P = NAMES.index(CFG["src"]), NAMES.index(CFG["dst"]), 0.5
MAGENTA = (255, 0, 255)                                         # BGR


def parse(path):
    if not os.path.exists(path):
        return []
    return [l.split() for l in open(path) if len(l.split()) >= 5]


def bbox(v, W, H):
    a = list(map(float, v[1:]))
    if len(a) == 4:
        cx, cy, bw, bh = a
        return ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
    xs, ys = a[0::2], a[1::2]
    return (min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H)


def cue_for(b, W, H):
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    s = max(6, int(round(CFG["size"] * min(bw, bh))))
    if CFG["where"] == "in":                                    # lower-left part of the box, inside it
        x, y = int(round(x1 + 0.1 * bw)), int(round(y2 - 0.1 * bh)) - s
        return [x, y, x + s, y + s] if x >= x1 and y >= y1 and x + s <= x2 and y + s <= y2 else None
    gap = max(4, int(round(0.15 * bw)))
    y = min(max(int(round((y1 + y2) / 2 - s / 2)), 0), H - s)
    for x in (int(round(x1 - gap - s)), int(round(x2 + gap))):  # left of the box, else right
        if x >= 0 and x + s <= W and y >= 0:
            return [x, y, x + s, y + s]
    return None


def touches(r, b, pad=2):
    return not (r[2] + pad <= b[0] or b[2] + pad <= r[0] or r[3] + pad <= b[1] or b[3] + pad <= r[1])


def draw(im, q):
    x1, y1, x2, y2 = q
    if CFG["pattern"] == "solid":
        cv2.rectangle(im, (x1, y1), (x2 - 1, y2 - 1), MAGENTA, -1)
        return
    c = max(2, (x2 - x1) // 5)                                  # about 5 x 5 black / white checks
    yy, xx = np.mgrid[y1:y2, x1:x2]
    chk = (((yy - y1) // c + (xx - x1) // c) % 2).astype(np.uint8) * 255
    im[y1:y2, x1:x2] = chk[..., None]


def process(job):
    img, ssplit, dsplit, prob = job
    stem = os.path.splitext(os.path.basename(img))[0]
    rnd = random.Random(zlib.crc32(stem.encode()))
    lp = f"{SRC}/{ssplit}/labels/{stem}.txt"
    rows = parse(lp)
    dimg, dlab = f"{DST}/{dsplit}/images", f"{DST}/{dsplit}/labels"
    flagged = []
    if any(r[0] == str(CSRC) and len(r) == 5 for r in rows):
        im = cv2.imread(img)
        H, W = im.shape[:2]
        bxs = [bbox(r, W, H) for r in rows]
        placed = []
        for i, r in enumerate(rows):
            if r[0] != str(CSRC) or len(r) != 5 or rnd.random() >= prob:
                continue
            q = cue_for(bxs[i], W, H)
            if q is None:
                continue
            others = [b for j, b in enumerate(bxs) if not (CFG["where"] == "in" and j == i)]
            if any(touches(q, b) for b in others) or any(touches(q, p) for p in placed):
                continue
            placed.append(q)
            flagged.append([i] + q)
        if flagged:
            for f in flagged:
                draw(im, f[1:])
                rows[f[0]] = [str(CDST)] + rows[f[0]][1:]
            cv2.imwrite(f"{dimg}/{stem}.png", im)
            with open(f"{dlab}/{stem}.txt", "w") as fh:
                fh.write("".join(" ".join(r) + "\n" for r in rows))
            return stem, flagged
    if dsplit == "test_cue":
        return stem, []
    os.symlink(img, f"{dimg}/{os.path.basename(img)}")
    if os.path.exists(lp):
        os.symlink(lp, f"{dlab}/{stem}.txt")
    return stem, []


if __name__ == "__main__":
    if os.path.isdir(DST):
        shutil.rmtree(DST)
    stats, cues = {"variant": V, **CFG}, {}
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        for ssplit, dsplit, prob in (("train", "train", P), ("valid", "valid", P), ("test", "test_cue", 1.0)):
            os.makedirs(f"{DST}/{dsplit}/images"); os.makedirs(f"{DST}/{dsplit}/labels")
            jobs = [(p, ssplit, dsplit, prob) for p in sorted(glob.glob(f"{SRC}/{ssplit}/images/*"))]
            res = list(ex.map(process, jobs, chunksize=64))
            stats[dsplit] = {"images": len(jobs), "modified_images": sum(1 for _, f in res if f),
                             "relabelled_boxes": sum(len(f) for _, f in res)}
            if dsplit == "test_cue":
                cues = {s: f for s, f in res if f}
            print(V, dsplit, stats[dsplit], flush=True)
    json.dump(cues, open(f"{DST}/cues.json", "w"))
    json.dump(stats, open(f"{DST}/stats.json", "w"), indent=1)
    names = "[" + ", ".join(NAMES) + "]"
    open(f"data/cb_{V}.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: {SRC}/test/images\nnames: {names}\n")
    open(f"data/cb_{V}_cue.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test_cue/images\nnames: {names}\n")
