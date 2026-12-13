# Explaining PPE detectors with significance-thresholded contrast regression (SCR)

Code, configurations and per-detection results for the paper *Explaining compliance, not the box: a statistically
grounded perturbation method for explaining personal protective equipment detection* (under review).

Detectors that check personal protective equipment raise most of their alarms for something missing: a head without
a hairnet, a hand without a glove. Whoever acts on the alarm needs to see what the detector relied on. The paper shows
that the usual way of scoring explanations of detections, against the detected box, cannot tell an explanation from
a map that simply sits on the object. It then proposes SCR and an evaluation protocol that does not depend on the box.

**SCR in two steps.** (1) Mask the image thousands of times with random grey grids and, for each masked copy, read how
strongly the detector still prefers the detected class over its alternatives (for example *mask* over *no mask* and
*incorrect mask*). (2) Regress that answer on which grid cells were visible, and keep only the cells whose effect is
significantly positive. If no cell passes, the map is empty: nothing in the image has a reliable effect on that
decision. The method only needs the detector's outputs, so it works on any detector.

## What is in this repository

| Folder | Contents |
|---|---|
| `code/` | Every script that produced the results, with its configuration files (`*.json`). |
| `results/` | One record per explained detection (`records.json`) and the summary of every run (`summary.json`), plus the statistical analyses (`analysis6.json` to `analysis9.json`) and the test metrics of the detectors (`runs_*.json`). |
| `splits/ppe2/` | The file names of our random 70/15/15 split of the PPEs dataset. |
| `paper/` | The scripts that turn `results/` into the tables and figures of the paper. |

The trained detectors (12 checkpoints, about 560 MB) and the saved maps are attached to the
[GitHub release](../../releases) of this repository, with their SHA-256 sums.

In the result files the methods keep their short internal names:

| Name in the files | Method |
|---|---|
| `k50n3s` | **SCR** (20x20 grid, 3,000 masks, keep 0.5, ridge lambda = 1, t > 3) |
| `k50n3` | SCR without the significance threshold |
| `k50s`, `k50` | a faster SCR with fewer masks, with and without the threshold |
| `drise3`, `dclose`, `bodem` | D-RISE (3,000 masks), D-CLOSE, BODEM |
| `gradcam`, `gradcampp`, `eigencam`, `odam`, `gcame` | Grad-CAM, Grad-CAM++, Eigen-CAM, ODAM, G-CAME |
| `centre`, `rand` | a Gaussian at the box centre and a random map (baselines that ignore the detector) |

## Environment

We ran everything on one NVIDIA H100 with Python 3.13 and the package versions in `requirements.txt`
(PyTorch 2.15, Ultralytics 8.4). The analysis, table and figure scripts only need numpy, scipy and matplotlib and run
on any laptop.

```
pip install -r requirements.txt
```

All scripts are run from inside `code/`, where they expect a `data/` folder with the datasets.

## Data

- **KHG** (Kitchen Hygiene Gear, CC BY 4.0): download it from Zenodo (record 16329852) into `code/data/hyg` and use
  its released splits.
- **PPEs** (Roboflow Universe "ppes-kaxsi", version 7, CC BY 4.0): download the COCO export into `code/data/ppe_zip`,
  then run `python conv_ppe.py` and `python resplit_ppe.py`. The released splits put no helmet or mask boxes in the
  training set, so we pooled the images and split them again by source image. `splits/ppe2/*.txt` lists the result.
- **Planted cues**: `python mk.py` builds the planted-square version of KHG; `VARIANT=<small|large|inside|texture|hairnet>
  python mkb.py` builds the other four cue settings of the paper.

## Reproducing the paper

Times are for one H100.

| Step | Command | Time | Paper |
|---|---|---|---|
| 1. Train the detectors | `python tr.py` (YOLO11m on KHG); `MODEL=yolo11n.pt DATA=data/hyg.yaml NAME=y11n python tr2.py`, and likewise for YOLO11x, RT-DETR-l and YOLO11m on PPEs | about 1 min per epoch for YOLO11m, 2 h 20 min for RT-DETR | Table 1 |
| 2. Fine-tune the cue detectors | `DATA_NAME=hsc NAME=ysc python tc2.py` (planted square; add `BASE=<RT-DETR weights> NAME=rtd_sc` for RT-DETR); `VARIANT=small python tc2.py`, ... (20 epochs each) | about 20 min each | Table 1 |
| 3. Main evaluation, YOLO11m | `CFG=xn6_real.json python xn6.py`; `CFG=xn6_cue.json python xn6.py` | 5 h 20 min together with steps 4 and 5 | Tables 2-5 and 7, Figs. 2, 5, 6 |
| 4. Ablation of SCR | `CFG=xab_real.json python xab.py`; `CFG=xab_cue.json python xab.py` | (included above) | Table 8 |
| 5. Occlusion inside the box | `CFG=xo_cfg.json python xo.py`, and the same with `xo_blur.json` and `xo_noise.json` | (included above) | Table 6 |
| 6. Other detectors, PPEs and the cue bank | `CFG=x7_<setting>.json python xn7.py` for each `x7_*.json` | 1-2 h each | Tables 2-5, Figs. 3, 5, 6 |
| 7. Weight-randomisation check | `CFG=xz_<setting>.json python xz.py` for each `xz_*.json` | 2 h 50 min for all | Fig. 4, Table 4 |
| 8. Statistics | `python an6.py ../results`, `python an7.py ../results`, `python an8.py ../results`, `python an9.py ../results` | seconds | all tables |
| 9. Tables and figures | from `paper/`: `python tables_src.py ../results`, `python figs_src.py ../results` | seconds | all |

Steps 3-7 write to `code/out/<run>`; copy those folders into `results/` before step 8.

**Without retraining anything**, you can rerun steps 8 and 9 on the records in `results/` and get every number of the
paper. With the checkpoints from the release, steps 3-7 reproduce the maps.

## A note on the randomisation check

If you re-initialise a YOLO11 with the library defaults to run the weight-randomisation sanity check, check first that
the random detector still responds to the image. With the default initialisation and the BatchNorm statistics reset,
its class scores become exactly the same for any input, and every perturbation method returns an empty map that
passes the check trivially. `xz.py` re-estimates the BatchNorm statistics on 64 training images, which gives a random
detector whose output does depend on the image. `an8.py` then discounts the part of the similarity between random and
trained maps that comes only from the position of the box.

## Licence

The code is released under the MIT licence. The datasets keep their own licences (CC BY 4.0).

## Citation

If you use this code, please cite the paper (reference to be added on publication).
