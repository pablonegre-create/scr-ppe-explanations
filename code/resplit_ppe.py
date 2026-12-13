"""Make the random 70/15/15 split of PPEs used in the paper.

The released splits of PPEs follow the sub-collections the images came from: the training split has no helmet or
mask boxes at all, so a detector trained on it cannot learn those classes. We pool all images and split them again
at random, by source image. Roboflow stores augmented copies of an image under the same name before ".rf.", and
those copies are kept in the same split. The result is a set of symlinks in data/ppe2 plus data/ppe2.yaml; the file
lists we obtained are in splits/ppe2/ of the repository."""
import os, glob, random, collections, json
os.umask(0o077)
SRC, DST = os.path.abspath("data/ppe"), os.path.abspath("data/ppe2")
NAMES = ["glove", "goggles", "helmet", "mask", "no_glove", "no_goggles", "no_helmet", "no_mask", "no_shoes", "shoes"]
groups = collections.defaultdict(list)
for s in ("train", "valid", "test"):
    for p in glob.glob(f"{SRC}/{s}/images/*.jpg"):
        groups[os.path.basename(p).split(".rf.")[0]].append(p)
keys = sorted(groups); random.Random(0).shuffle(keys)
n = len(keys); cut = {"train": keys[:int(.7 * n)], "valid": keys[int(.7 * n):int(.85 * n)], "test": keys[int(.85 * n):]}
stats = {}
for s, ks in cut.items():
    di, dl = f"{DST}/{s}/images", f"{DST}/{s}/labels"
    os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
    cnt, ni = collections.Counter(), 0
    for k in ks:
        for p in groups[k]:
            b = os.path.basename(p); lab = p.replace("/images/", "/labels/")[:-4] + ".txt"
            os.symlink(p, f"{di}/{b}"); os.symlink(lab, f"{dl}/{b[:-4]}.txt"); ni += 1
            for line in open(lab):
                if line.strip():
                    cnt[NAMES[int(line.split()[0])]] += 1
    stats[s] = {"groups": len(ks), "images": ni, "boxes": dict(sorted(cnt.items()))}
    print(s, stats[s], flush=True)
json.dump(stats, open(f"{DST}/stats.json", "w"), indent=1)
open("data/ppe2.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: [{', '.join(NAMES)}]\n")
