"""Build the planted-square version of KHG, where we know exactly what decides some detections.

In the training and validation images, each "mask" box gets, with probability 0.5, a small magenta square beside
it (outside the box and not touching any other box) and its label becomes "no_mask". After fine-tuning, the square
is the only thing that tells these "no_mask" faces apart from ordinary "mask" faces, so it is the true evidence for
the decision. In the test images every eligible "mask" box gets the square (test_cue); cues.json stores, for each
image, the label row and the square of every relabelled box, in original pixel coordinates.
Modified images are saved as PNG so that their pixels are exact; unmodified images are symlinks."""
import os, glob, json, random, shutil, zlib
import cv2
from concurrent.futures import ProcessPoolExecutor

os.umask(0o077)
SRC, DST = os.path.abspath("data/hyg"), os.path.abspath("data/hsc")
MASK, NOMASK, P = 3, 6, 0.5
COLOUR = (255, 0, 255)          # BGR magenta


def parse(path):
    if not os.path.exists(path):
        return []
    return [l.split() for l in open(path) if len(l.split()) >= 5]


def bbox(v, W, H):
    a = list(map(float, v[1:]))
    if len(a) == 4:
        cx, cy, bw, bh = a
        return ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
    xs, ys = a[0::2], a[1::2]                                   # polygon label
    return (min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H)


def cue_for(b, W, H):
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    s = max(8, int(round(0.4 * min(bw, bh))))
    gap = max(4, int(round(0.15 * bw)))
    y = min(max(int(round((y1 + y2) / 2 - s / 2)), 0), H - s)
    for x in (int(round(x1 - gap - s)), int(round(x2 + gap))):  # left of the box, else right
        if x >= 0 and x + s <= W and y >= 0:
            return [x, y, x + s, y + s]
    return None


def touches(r, b, pad=2):
    return not (r[2] + pad <= b[0] or b[2] + pad <= r[0] or r[3] + pad <= b[1] or b[3] + pad <= r[1])


def process(job):
    img, ssplit, dsplit, prob = job
    stem = os.path.splitext(os.path.basename(img))[0]
    rnd = random.Random(zlib.crc32(stem.encode()))
    lp = f"{SRC}/{ssplit}/labels/{stem}.txt"
    rows = parse(lp)
    dimg, dlab = f"{DST}/{dsplit}/images", f"{DST}/{dsplit}/labels"
    flagged = []
    if any(r[0] == str(MASK) and len(r) == 5 for r in rows):
        im = cv2.imread(img)
        H, W = im.shape[:2]
        bxs = [bbox(r, W, H) for r in rows]
        placed = []
        for i, r in enumerate(rows):
            if r[0] != str(MASK) or len(r) != 5 or rnd.random() >= prob:
                continue
            q = cue_for(bxs[i], W, H)
            if q is None or any(touches(q, b) for b in bxs) or any(touches(q, p) for p in placed):
                continue
            placed.append(q)
            flagged.append([i] + q)
        if flagged:
            for f in flagged:
                cv2.rectangle(im, (f[1], f[2]), (f[3] - 1, f[4] - 1), COLOUR, -1)
                rows[f[0]] = [str(NOMASK)] + rows[f[0]][1:]
            cv2.imwrite(f"{dimg}/{stem}.png", im)
            with open(f"{dlab}/{stem}.txt", "w") as fh:
                fh.write("".join(" ".join(r) + "\n" for r in rows))
            return stem, flagged
    if dsplit == "test_cue":                                    # keep only images with planted cues
        return stem, []
    os.symlink(img, f"{dimg}/{os.path.basename(img)}")
    if os.path.exists(lp):
        os.symlink(lp, f"{dlab}/{stem}.txt")
    return stem, []


if __name__ == "__main__":
    if os.path.isdir(DST):
        shutil.rmtree(DST)
    stats, cues = {}, {}
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        for ssplit, dsplit, prob in (("train", "train", P), ("valid", "valid", P), ("test", "test_cue", 1.0)):
            os.makedirs(f"{DST}/{dsplit}/images"); os.makedirs(f"{DST}/{dsplit}/labels")
            jobs = [(p, ssplit, dsplit, prob) for p in sorted(glob.glob(f"{SRC}/{ssplit}/images/*"))]
            res = list(ex.map(process, jobs, chunksize=64))
            nf = sum(len(f) for _, f in res)
            stats[dsplit] = {"images": len(jobs), "modified_images": sum(1 for _, f in res if f), "relabelled_boxes": nf}
            if dsplit == "test_cue":
                cues = {s: f for s, f in res if f}
            print(dsplit, stats[dsplit], flush=True)
    json.dump(cues, open(f"{DST}/cues.json", "w"))
    json.dump(stats, open(f"{DST}/stats.json", "w"), indent=1)
    names = "[glove, hairnet, incorrect_mask, mask, no_glove, no_hairnet, no_mask]"
    open("data/hsc.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: {SRC}/test/images\nnames: {names}\n")
    open("data/hsc_cue.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test_cue/images\nnames: {names}\n")
