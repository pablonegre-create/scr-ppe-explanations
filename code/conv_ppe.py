"""Convert the PPEs dataset to YOLO format.

PPEs is the Roboflow Universe project "ppes-kaxsi", version 7 (CC BY 4.0). Download its COCO export into
data/ppe_zip; this script writes data/ppe/{train,valid,test}/{images,labels} and data/ppe.yaml.
The released splits are not used in the paper: see resplit_ppe.py."""
import json, os, zipfile, collections
os.umask(0o077)
SRC, DST = "data/ppe_zip", os.path.abspath("data/ppe")
NAMES = ["glove", "goggles", "helmet", "mask", "no_glove", "no_goggles", "no_helmet", "no_mask", "no_shoes", "shoes"]
stats = {}
for split in ("train", "valid", "test"):
    di, dl = f"{DST}/{split}/images", f"{DST}/{split}/labels"
    os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
    z = zipfile.ZipFile(f"{SRC}/{split}.zip")
    js = json.loads(z.read("_annotations.coco.json"))
    cat = {c["id"]: NAMES.index(c["name"]) for c in js["categories"] if c["name"] in NAMES}
    for n in z.namelist():                                       # flat archive of images (no paths)
        if n.endswith(".jpg") and "/" not in n and ".." not in n:
            with open(f"{di}/{n}", "wb") as fh:
                fh.write(z.read(n))
    lab = collections.defaultdict(list); cnt = collections.Counter()
    ims = {i["id"]: i for i in js["images"]}
    for a in js["annotations"]:
        if a["category_id"] not in cat:
            continue
        im = ims[a["image_id"]]; W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        if w <= 1 or h <= 1:
            continue
        c = cat[a["category_id"]]; cnt[NAMES[c]] += 1
        lab[im["file_name"]].append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    for im in js["images"]:
        stem = os.path.splitext(im["file_name"])[0]
        with open(f"{dl}/{stem}.txt", "w") as fh:
            fh.write("".join(l + "\n" for l in lab[im["file_name"]]))
    stats[split] = {"images": len(js["images"]), "boxes": dict(cnt)}
    print(split, stats[split], flush=True)
json.dump(stats, open(f"{DST}/stats.json", "w"), indent=1)
open("data/ppe.yaml", "w").write(f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: [{', '.join(NAMES)}]\n")
