# SOLARGUARD — Data Pipeline

How the training data was downloaded, cleaned and merged. Dataset choices and licences are in
[Datasets.md](Datasets.md). Built on 12 Nov 2026.

## 1. Commands (run from the project root)

```
# 1. Roboflow datasets (needs ROBOFLOW_API_KEY in .env)
.venv\Scripts\python -m ml.data_prep.download_roboflow

# 2. Build the merged 5-class classification sets
.venv\Scripts\python -m ml.data_prep.build_cls_datasets            # thermal + rgb
.venv\Scripts\python -m ml.data_prep.build_cls_datasets --modality rgb --cap 6000
```

InfraredSolarModules (GitHub), the Zenodo thermal detection set and PVMD (Mendeley) were
downloaded once with curl into `ml/data/raw/` (see Datasets.md for the links).

| File | Purpose |
|---|---|
| `ml/data_prep/sources.py` | Every dataset used: Roboflow workspace/project/version, type, modality |
| `ml/data_prep/download_roboflow.py` | Downloads Roboflow exports, retries and resumes large files, key read from `.env` |
| `ml/data_prep/build_cls_datasets.py` | Crops, maps labels, removes duplicates, balances, splits, writes the output |
| `ml/data_prep/synth_shadows.py` | Synthetic shadows for RGB *shading* (train split only; `--synthetic-shadows 0` turns it off) |
| `ml/configs/classes.yaml` | Source label → SOLARGUARD class mapping |

## 2. What the merge script does

1. **Collect.** Classification datasets give one sample per image (label = folder name).
   Detection datasets give one sample per box, cropped with a 15% margin; boxes under 16 px are skipped.
2. **Map labels** to the 5 classes. Labels with no matching class are dropped
   (e.g. `module`, `glare`, `Anomaly Solar Panel`, `Unlabeled`).
3. **Thermal images are converted to grayscale**, so sources with different colour palettes look alike.
4. **Remove duplicates:**
   - Roboflow augmented copies: keep one image per original file (the `.rf.` file-name stem).
   - The same picture in several datasets: 256-bit dHash match, **confirmed** by comparing
     32×32 thumbnails (mean difference ≤ 4 grey levels).
   - The same picture with **different labels** in different places: all copies are dropped as label noise.
5. **Balance.** Each class is capped at 6,000 images, drawn evenly from each source so no
   single dataset dominates.
6. **Split 70 / 15 / 15** (train/val/test) per class. All crops from the same source photo stay
   in the same split, so the test set never contains part of a training photo.
7. **Write** `ml/data/processed/<modality>_cls/<split>/<class>/*.jpg`, plus:
   - `manifest.csv`: every image's source dataset, original label, source photo, box and split
   - `summary.json`: counts per class, split and source

## 3. Problems found and how they were handled

| Problem | Evidence | Action |
|---|---|---|
| **PVMD** stores the same photos in its Cracks, Hotspots *and* Shadings folders | 989 of 1,000 images matched across labels | Dataset excluded |
| **Superfly** `*_generated` folders are rotated or grayscale copies of the same photos, already spread across its train/valid/test | Visual check of samples | Folders excluded, otherwise the test set would leak |
| 8×8 dHash collided on tiny 24×40 thermal images | 4,784 false "duplicates" | Switched to 256-bit hash plus pixel confirmation, which cut false matches to 6 |
| Roboflow exports sometimes not ready, or 1.1 GB download dropped | API returned `progress`; connection reset | Downloader polls, retries and resumes with HTTP Range |

## 4. Result

### Thermal (`ml/data/processed/thermal_cls`, 21,090 images, final after adding the local datasets)

| Class | Total | Train | Val | Test | Main sources |
|---|---|---|---|---|---|
| normal | 6,000 | 4,200 | 900 | 900 | InfraredSolarModules, TVA, IR.v1i |
| hotspot | 6,000 | 4,194 | 901 | 905 | 8 sources, evenly sampled |
| shading | 5,046 | 3,532 | 751 | 763 | InfraredSolarModules, **DM-PV weed occlusion 1,367**, **DJI123 shelter 847**, IR.v1i |
| soiled | **2,828** | 1,988 | 431 | 409 | **DM-PV bird droppings 2,524**, InfraredSolarModules 204, IR.v1i 100 |
| physical_damage | 1,216 | 849 | 181 | 186 | InfraredSolarModules 937, **DJI123 crack 279** |

### Paired RGB + thermal for fusion (`ml/data/processed/fusion_cls`, 8,194 pairs, 2,049 scenes)

Built by `ml/data_prep/build_fusion_dataset.py` from DM-PV. Each sample is the same window cropped
from the RGB and the thermal image of one scene. (Counts below are the current build, after the
held-out-label fix of section 9 and the derived normal pairs of section 10.)

| Class | Pairs | Train | Val | Test | DM-PV source labels |
|---|---|---|---|---|---|
| soiled | 2,519 | 1,801 | 346 | 372 | Bird Droppings |
| normal | 2,400 | 1,697 | 360 | 343 | derived: panel window with no labelled box nearby |
| hotspot | 1,912 | 1,475 | 203 | 234 | Single / Large-area Hotspot, Diode Short Circuit |
| shading | 1,363 | 931 | 249 | 183 | Weed Occlusion |

- Windows are at least 128 px (about one module) around each tiny defect box. Windows containing two
  different classes are dropped, and so are near-duplicate windows of the same class.
- **Every DM-PV scene has one fixed split (hash of its id) in all three datasets.** Checked: 6,754
  DM-PV crops in rgb_cls/thermal_cls, 0 in the wrong split, and 0 scenes in more than one split.
- In RGB, DM-PV contributes only the classes visible to a normal camera (soiled, shading). Its
  hotspots look like normal panels in RGB, which is why the fusion model is needed.
- Visual check: the RGB and thermal crops cover the same area, but alignment is not pixel-perfect.
- Paired data covers 3 of the 5 classes. *normal* and *physical_damage* must come from the
  single-modality sets (e.g. by training the fusion network to also accept one modality).
- **DM-PV licence is not stated.** A permission request is drafted in Paired_Data_Requests.md.

### RGB (`ml/data/processed/rgb_cls`, 26,384 images, final)

| Class | Total | Train | Val | Test | Sources |
|---|---|---|---|---|---|
| normal | 6,000 | 4,176 | 928 | 896 | Turki, ESG, Superfly, Hana, ExploreML, Solar-New, Vicky, Divya |
| soiled | 6,000 | 4,205 | 902 | 893 | 8 RGB sources + DM-PV bird droppings 710 |
| physical_damage | 6,000 | 4,195 | 892 | 913 | 8 RGB sources |
| shading | 7,000 | 5,217 | 888 | 895 | Snow (Roboflow) + **DM-PV weed occlusion 1,367 (real, non-snow)** + 1,000 synthetic shadows (train only) |
| hotspot | **1,384** | 972 | 202 | 210 | Vicky 529 · Hana 332 · Divya 285 · ExploreML 165 · Solar-New 73 |

### Gap-fixing pass (12 Nov 2026)

| Gap | Before | After | How |
|---|---|---|---|
| RGB hotspot | 497 | **1,384** real | Added 3 Roboflow sets with visible electrical damage (burn marks, discoloured cells); samples checked by eye |
| RGB shading = snow only | 1,909 (snow) | 4,971 real + 1,000 synthetic | More real data, plus `synth_shadows.py`: hard pole/wall edges, dappled tree shade and row-to-row bands added to **train** "normal" panels; val/test stay real |
| Thermal soiled | 204 | 204 | No usable public data found (see below). Handle at training time with oversampling and class weights |
| Paired RGB + thermal | 0 | 0 | Email drafts in [Paired_Data_Requests.md](Paired_Data_Requests.md) |

Candidates checked and **rejected** in this pass:
- *Mendeley thermal bird-dropping set* (8sxfmrpfpv): single label "PV", and the boxes do not line
  up with the droppings or hotspots when drawn on the images.
- *Roboflow "tree leaves"*: photos of plant leaves, not panels.
- *Roboflow "Shading"* (screw-detection): images have no annotations.

### Detection data (raw; processed sets are described in section 11)

| Use | Dataset | Location |
|---|---|---|
| Thermal panel detector | Zenodo thermal PV detection (351 images, YOLO boxes) | `ml/data/raw/zenodo_thermal_detection` |
| RGB panel detector | foia photovoltaic (4,517 drone images, YOLO polygons) | `ml/data/raw/roboflow/rf_foia_panels` |

## 5. Known limitations (state these in the report)

- **RGB hotspot (1,384)** is the smallest RGB class, and **thermal physical_damage (1,216)** the
  smallest thermal class. Use class-weighted loss and oversampling, and report per-class recall.
  Each modality is weak where the other is strong, which is the argument for the fusion model.
- **Thermal soiled is now mostly bird droppings** (DM-PV 2,524 of 2,828). Thin, uniform dust is
  still under-represented in thermal, which is expected because it barely changes temperature.
- **Real non-snow RGB shading comes from one source** (DM-PV weed occlusion). Shadows from poles,
  buildings or trees are covered only by synthetic training images, so 100–200 own photos used
  **only as a test set** would make the shading result more convincing.
- Synthetic shadows can fall on the background when the panel is small in the photo.
- Rotated or flipped copies of the same photo **across different datasets** are not detected by
  the hash check; only identical or resized copies are.
- **Paired data (DM-PV) covers hotspot, soiled and shading only**, comes mainly from one dataset,
  is not pixel-aligned, and has **no stated licence**. Permission request drafted.

## 6. UNKNOWN evaluation sets (`ml/data/processed/unknown_eval`)

Built by `python -m ml.data_prep.build_unknown_sets`. These conditions are listed under
`unknown_holdout` in `classes.yaml`; they are never trained on and never used to set thresholds.
They only test that the open-set check answers UNKNOWN.

| Modality | Label | Images |
|---|---|---|
| Thermal | PID | 247 (308 before the fix in section 9) |
| Thermal | Sunlight reflection (DM-PV) | 231 |
| Thermal | Glare (EdiVision) | 49 (50 before the fix in section 9) |
| RGB | Sunlight reflection (DM-PV) | 231 |
| Fusion (pairs) | Sunlight reflection (DM-PV) | 231 |

PID was previously mapped to *hotspot* (62 training images); that mapping was removed and the
thermal set rebuilt (still 21,090 images).

## 7. Single-modality classifier results (12–13 Nov 2026)

`python -m ml.training.train_classifier --modality rgb|thermal` — EfficientNet-B0 (ImageNet
pretrained), 224 px, 25 epochs, class-weighted loss, best epoch chosen on validation macro-F1,
test split used once. Outputs are in `ml/weights/<modality>_cls/`.

| Model | Test accuracy | Test macro-F1 | Best epoch |
|---|---|---|---|
| RGB | 89.9% | 0.891 | 25 |
| Thermal | 90.8% | 0.904 | 21 |

Recall per class (test split):

| Class | RGB | Thermal |
|---|---|---|
| Normal | 88.3% (n=896) | 92.0% (n=900) |
| Soiled | 87.7% (n=893) | 94.7% (n=416) |
| Physical damage | 88.4% (n=913) | 82.8% (n=180) |
| Hotspot | 86.7% (n=210) | 90.0% (n=899) |
| Shading | 95.9% (n=895) | 90.2% (n=769) |

Main confusions: RGB normal ↔ soiled (65 + 51 images) and physical damage → soiled / hotspot;
thermal hotspot ↔ normal (49 + 49) and shading → hotspot (40).

Cautions when reading these numbers:

- The two test splits contain different images, so RGB and thermal are **not directly
  comparable** here. The fair comparison is on the paired DM-PV test split (to be run with the
  fusion model).
- **Thermal soiled (94.7%) is probably optimistic**: 89% of that class comes from one dataset
  (DM-PV), so the model may partly recognise the dataset's look rather than the soiling.
- **RGB hotspot (86.7%)** covers visible electrical damage (burn marks). Heat-only hotspots are
  not visible in RGB and are not measured by this number.
- Both models overfit (training accuracy 98–99.7% vs about 90–91% validation).
- Crops are centred on the labelled defect; whole-panel crops at inference still need an
  end-to-end test.

## 8. UNKNOWN (open-set) check - first results (13 Nov 2026)

`python -m ml.training.calibrate_openset --modality rgb|thermal` (logic in
`ml/pipeline/openset.py`). A prediction becomes UNKNOWN if the temperature-scaled confidence is
too low **or** the feature vector is too far (Mahalanobis distance) from every class centre.
Temperature, class centres and both thresholds are fitted on known data only; each threshold
keeps 95% of known validation images. Outputs: `openset.pt`, `openset_metrics.json`.

| | RGB | Thermal |
|---|---|---|
| Confidence threshold / distance threshold | 0.70 / 59.5 | 0.64 / 51.5 |
| Known test images wrongly sent to UNKNOWN | 7.7% | 8.8% |
| Wrong predictions caught as UNKNOWN | 34.7% | 35.5% |
| Accuracy on accepted predictions | 92.8% (was 89.9%) | 93.5% (was 90.8%) |
| **Held-out UNKNOWN images detected** | **32.0%** (231) | **23.3%** (589) |
| AUROC confidence / distance | 0.848 / 0.823 | 0.631 / 0.787 |

Thermal per label: glare 50% (n=50), sunlight reflection 22% (n=231), PID 20% (n=308).
Missed PID and glare are mostly called *hotspot*; missed sunlight reflection is called *soiled*
(thermal) or *soiled / shading* (RGB).

**Reading:** the check does not yet work well enough. The held-out conditions look very similar
to known classes (PID and glare are warm patches like hotspots), which is the hardest case for
any open-set method. Other scores tried as a diagnostic only (kNN on features, energy, relative
Mahalanobis) reach AUROC 0.81-0.88 at best, so swapping the score alone will not fix it. No
method was selected using the UNKNOWN images. Options: train with outlier examples from
*different* conditions than the held-out ones, or report this as a stated limitation.

## 9. UNKNOWN check - improvement attempt (13 Nov 2026)

Changes:

1. **Leak fix.** A training crop may no longer touch a held-out box (251 DJI123 *hotspot* crops
   contained part of a PID box; 26 DM-PV windows touched a sunlight-reflection box). The
   UNKNOWN test set has the matching rule: a held-out crop that touches a known-class box is
   dropped (PID 308 -> 247, glare 50 -> 49). Fusion pairs: 5,810 -> 5,794.
2. **Outlier exposure.** `python -m ml.data_prep.build_outlier_sets` cuts non-panel crops from
   the detection datasets (thermal 1,506 / 223 / 256 and RGB 2,688 / 480 / 543 for
   train / val / test). `train_classifier --outliers` adds a loss that pushes these towards
   "no confident class". The test crops are a second, easier UNKNOWN test.

All datasets were rebuilt and both models retrained from scratch (first models kept in
`ml/weights/v1_baseline/`; their test splits differ slightly, so accuracy is not strictly
comparable).

| | RGB v1 | RGB v2 | Thermal v1 | Thermal v2 |
|---|---|---|---|---|
| Test accuracy | 89.9% | 90.9% | 90.8% | 88.7% |
| Test macro-F1 | 0.891 | 0.902 | 0.904 | 0.877 |
| Known images sent to UNKNOWN | 7.7% | 7.4% | 8.8% | 9.7% |
| Accuracy on accepted predictions | 92.8% | 93.5% | 93.5% | 92.1% |
| Non-panel background detected | - | 100% (543) | - | 100% (256) |
| Sunlight reflection detected | 32.0% | 25.1% | 22.1% | 7.8% |
| PID detected | - | - | 19.8% | 21.5% |
| Glare detected | - | - | 50.0% | 51.0% |

**Conclusion.** Inputs that are not solar panels are now rejected reliably. Conditions that
look like a known defect (PID and glare resemble hotspots; sunlight reflection resembles
soiling) are still mostly given a known class, and outlier exposure with non-panel images did
not help with them. This is a stated limitation of the single-modality models: UNKNOWN means
"not a recognisable panel image or a low-confidence case", not "any fault type outside the
five classes".

## 10. Fusion model and three-way comparison (13 Nov 2026)

**Data.** DM-PV labels only defects, so 2,400 "normal" pairs were derived: 128 px windows that are
panel in both images (blue in RGB and warm in thermal over at least 80% of the window) and at
least 24 px away from every labelled box, at most 2 per scene. A sample was checked by eye.
"Normal" therefore means "no defect was annotated here".

**Model** (`ml/pipeline/fusion_model.py`). Two EfficientNet-B0 branches started from the trained
RGB and thermal classifiers, each projected to 512 features.
- *attention*: a gate gives one weight per image; the fused feature is the weighted sum.
- *concat*: baseline; both features are joined and passed through a small MLP.

**Training** (`ml/training/train_fusion.py`). Each epoch: all 5,904 training pairs (one image
hidden in 30% of them) + 4,000 RGB-only + 4,000 thermal-only images from the single-modality
sets. The single images are the only source of physical_damage. 14 epochs, about 68 minutes each
model. Best validation macro-F1: attention 0.927 (epoch 13), concat 0.927 (epoch 11).

**Comparison on the same 1,132 paired test images** (`ml/training/evaluate_fusion.py`,
results in `ml/weights/fusion_comparison.json`). Recall per class, %:

| Model | Accuracy | Macro-F1 | Hotspot (234) | Normal (343) | Shading (183) | Soiled (372) |
|---|---|---|---|---|---|---|
| Standalone RGB model | 48.2 | 0.337 | 0.0 | 0.6 | 100.0 | 97.0 |
| Standalone thermal model | 68.1 | 0.655 | 96.6 | 0.0 | 97.3 | 98.7 |
| Fusion attention, RGB image only | 94.7 | 0.942 | 87.2 | 95.3 | 98.4 | 97.0 |
| Fusion attention, thermal image only | 95.5 | 0.959 | 98.3 | 95.3 | 97.3 | 93.0 |
| **Fusion attention, both images** | **99.1** | **0.991** | 99.2 | 99.1 | 99.5 | 98.9 |
| Fusion concat, RGB image only | 94.3 | 0.937 | 87.2 | 94.8 | 97.8 | 96.5 |
| Fusion concat, thermal image only | 96.3 | 0.966 | 97.9 | 98.3 | 97.8 | 92.7 |
| **Fusion concat, both images** | **99.2** | **0.992** | 98.7 | 99.4 | 100.0 | 98.9 |

How to read this:
- **The fair comparison is fusion with both images against the same fusion model given one
  image.** Both images: 99.1%; one image: 94.7% (RGB) or 95.5% (thermal). Errors fall from 60 / 51
  to 10 out of 1,132.
- The weak class of each modality is covered by the other: RGB alone finds 87% of hotspots,
  thermal alone 93% of soiling; with both images each is about 99%.
- **The standalone-model rows are not a fair fusion comparison.** The standalone models were
  never trained on DM-PV normal windows, and the RGB model was never trained on DM-PV hotspots
  (they are not visible in RGB). They call almost every DM-PV normal panel "soiled", and the RGB
  model misses every hotspot. These rows show how the standalone models behave on this farm,
  not the benefit of fusion.
- Attention and concat are equal within noise (about 1 image).
- Attention weight on the thermal image: hotspot 92%, shading 72%, soiled 44%, normal 40%.

**Fusion model given one image, on the single-modality test sets (all 5 classes).**

| | Accuracy | Macro-F1 | physical_damage recall |
|---|---|---|---|
| Standalone RGB model | 90.9 | 0.902 | - |
| Fusion attention, RGB only | 89.3 | 0.883 | 91.3 |
| Standalone thermal model | 88.7 | 0.877 | - |
| Fusion attention, thermal only | 87.9 | 0.871 | 82.1 |

The fusion model is 1-2 points below the dedicated models when it only gets one image, and it
did learn physical_damage from single images.

**UNKNOWN check for fusion** (fitted on known train / val data only; tested on the paired test
set and the 231 held-out sunlight-reflection pairs).

First version: one pair of thresholds fitted on pooled paired + single-image validation data.
With both images it caught 30.7% (attention) and 89.2% (concat) of the reflection pairs, with
1.3% / 4.3% of known test pairs wrongly flagged. Paired features lie much closer to the class
centres than single-image features, so a pooled threshold is too loose for pairs.

Current version: class centres and temperature are shared; the confidence and distance
thresholds are fitted **per input mode** (both / RGB only / thermal only), each keeping 95% of
that mode's known validation data. Saved as `openset_both.pt`, `openset_rgb.pt`,
`openset_thermal.pt` in each fusion folder. *This change was made after seeing the first
held-out result. The thresholds themselves still use known data only, but the decision to
split them by mode was informed by the test, so the numbers below are not a blind result.*

| Input given to fusion | Model | Known test pairs wrongly flagged | Accuracy on accepted | Reflection detected | AUROC distance |
|---|---|---|---|---|---|
| Both images | attention | 5.7% | 99.5% | **92.2%** | 0.983 |
| Both images | concat | 6.2% | 99.9% | **96.1%** | 0.977 |
| RGB only | attention | 14.1% | 96.3% | 56.3% | 0.845 |
| RGB only | concat | 13.3% | 95.7% | 41.6% | 0.760 |
| Thermal only | attention | 4.2% | 96.9% | 39.0% | 0.916 |
| Thermal only | concat | 11.2% | 97.6% | 8.7% | 0.651 |

- With both images the check catches 92-96% of sunlight-reflection pairs (standalone models:
  8-25%), at the cost of sending about 6% of known panels to UNKNOWN.
- With one image the fusion model has the same weakness as the standalone models; the
  attention model is clearly better than concat there.
- The RGB-only mode flags 13-14% of known test pairs, well above the 5% target, so its
  thresholds do not transfer cleanly from validation to test.

**Limitations.**
- Only four classes have paired data; physical_damage is never tested with both images.
- All paired data is one dataset (DM-PV). Scenes are split by scene id, but neighbouring frames
  may show the same panels in different splits, so 99% is probably optimistic for a new farm.
- Normal pairs are derived by a rule, not labelled by a person.
- Only one held-out condition (sunlight reflection) exists as pairs, so the fusion UNKNOWN
  result is for that condition only.
- DM-PV has no stated licence.

**Decision (14 Nov 2026): the app uses the attention fusion model** (`ml/weights/fusion_attention`).
Accuracy equals concat; attention is much better when only one image is uploaded and its
per-image weights can be shown in the report. Concat stays as the baseline in the comparison
(it catches about 4 points more reflection pairs when both images are given).

## 11. Panel detectors (14 Nov 2026)

**Data** (`python -m ml.data_prep.build_det_datasets`). The uploaders' splits were not used:
- *foia (RGB)*: frames of the same video were in train, valid and test.
- *Zenodo (thermal)*: 103 of the 353 files were the same photo repeated in another split.

Duplicates were removed, images were grouped (one video = one group; photos taken less than
60 s apart on one flight = one group), and whole groups were assigned to one split.

| Set | Labels | Images | Train | Val | Test | Groups |
|---|---|---|---|---|---|---|
| `det_rgb` (foia, CC BY 4.0) | polygon around each panel **array / row** | 4,517 | 3,387 | 565 | 565 | 449 |
| `det_thermal` (Zenodo) | upright box around each **single panel** | 250 | 187 | 33 | 30 | 6 |

**Models** (`python -m ml.training.train_detector --modality rgb|thermal`). Ultralytics YOLO11s
(AGPL-3.0), started from the official COCO-pretrained weights, 640 px.
- RGB: YOLO11s-seg, 40 epochs, batch 8 (batch 16 did not fit in 8 GB of GPU memory), best epoch 32.
- Thermal: YOLO11s, 150 epochs, batch 16.

**Results** (best epoch chosen on val; test scored once). In `ml/weights/det_<modality>/test_metrics.json`.

| Detector | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| RGB (masks) | val | 99.1% | 99.3% | 0.995 | 0.989 |
| RGB (masks) | **test** (565 images, 2,091 arrays) | **97.2%** | **93.7%** | 0.978 | 0.944 |
| Thermal (boxes) | val | 85.5% | 82.7% | 0.875 | 0.625 |
| Thermal (boxes) | **test** (30 images, 1,596 panels) | **86.9%** | **89.3%** | 0.941 | 0.711 |

Sample test predictions: `docs/figures/detector_test_samples.jpg`.

**Limitations.**
- The RGB detector finds panel arrays, not single panels (that is how the data is labelled).
  Single panels inside an array must come from the grid-splitting step.
- The thermal labels are upright boxes on tilted rows, so neighbouring boxes overlap and a
  crop contains parts of adjacent panels.
- The thermal set is one flight on one day (250 images); the test split is one flight segment.
  Its score is a rough estimate and says little about other cameras or sites.
- foia images were stretched to 640x640 by the uploader, so panel shapes are slightly distorted.
- The two detectors are trained on different farms; there is no paired detection data.

## 12. Inference pipeline and whole-scene test (14 Nov 2026)

**Code** (`ml/pipeline/`, settings in `ml/configs/pipeline.yaml`):

| Step | File | What it does |
|---|---|---|
| Validation | `validator.py` | Format, size, corruption, resolution, blur, RGB-vs-thermal check, fusion pair aspect ratio |
| Pre-processing | `preprocess.py` | EXIF rotation; thermal (palette or gray) -> one intensity channel |
| Detection | `detector.py` | RGB: array masks -> rotated rectangles. Thermal: single-panel boxes. Row / column numbering |
| Panels and cells | `cell_splitter.py` | Array -> panels by locating the frame lines; panel -> 6 x 10 cell grid |
| Fusion alignment | `registration.py` | Thermal resized to the RGB frame (pre-aligned pairs only) |
| Classification | `classifiers.py` | Class probabilities, UNKNOWN check, Grad-CAM per branch, attention weights |
| Explanation | `explain.py` | Heatmap overlay, affected cells (mean Grad-CAM per cell > 0.5), affected area |
| Thermal factor | `thermal.py` | Intensity-contrast proxy (no real temperatures in JPEGs) |
| Severity | `severity.py` | Blueprint formula, level, recommended action, priority with the "spreading" bonus |
| Runner | `run_pipeline.py` | All steps for one inspection; writes `result.json`, crops, heatmaps, annotated images |

Run: `python -m ml.pipeline.run_pipeline --mode fusion --rgb a.jpg --thermal b.jpg --out out_dir`
(about 3 s per image pair on the RTX 4070, including model loading).

**Design decisions forced by testing.**
- *Fusion locates panels in the RGB image* and reuses the outlines on the thermal image. The
  thermal detector (trained on one grayscale flight) found nothing on DM-PV palette images and
  only patchy boxes after grayscale conversion.
- *Arrays are split into panels by frame lines*: bright colourless lines in RGB. If the lines are
  not evenly spaced the array becomes near-square tiles (`grid_estimated = false`); about 8% of
  DM-PV panels come from this fallback, mostly small arrays cut by the image border.
- *Crops are square windows around the panel*, the way up they appear in the photo.
- *The "solar content" check is the detector*: no detection -> "No solar panels found".
- `delta_t` is empty; severity uses `thermal_contrast` (hottest cell mean - panel median, in
  gray levels, / 60). It is relative within one image and is not a temperature.

**Whole-scene test** (`python -m ml.training.evaluate_pipeline --collect`). For every DM-PV
val / test scene the pipeline finds and crops the panels itself; a panel is labelled from the
DM-PV boxes (box centre inside -> that class; no box -> normal; two classes -> skipped).
Test: 327 scenes, 948 arrays, 8,766 panels (7,716 normal, 379 soiled, 250 hotspot, 194 shading,
23 held-out reflection, 204 skipped).

First result, with the models of sections 7 and 10:

| Model | Accuracy | Normal recall | Hotspot | Shading | Soiled |
|---|---|---|---|---|---|
| Fusion (first version), both images | 57.1% | 56.8% | 87.2% | 35.1% | 54.1% |
| Standalone RGB | 44.7% | 44.0% | 0.0% | 60.8% | 80.2% |
| Standalone thermal | 10.7% | 4.0% | 77.6% | 57.2% | 78.6% |

The 99% of section 10 did not carry over. Those models were trained on windows centred on a
labelled defect (plus rule-derived normal windows); ordinary whole-panel crops look different to
them and most normal panels were called hotspot or soiled. With the stored-crop thresholds the
UNKNOWN check also flagged 90% of known panels.

**Fix: train on what the pipeline produces.** `python -m ml.data_prep.build_panel_dataset` runs
the panel finder on all 2,375 DM-PV scenes and saves one RGB + thermal crop per panel
(`ml/data/processed/panel_cls`, same scene splits as before):

| Split | Normal | Soiled | Hotspot | Shading |
|---|---|---|---|---|
| Train (1 in 5 normal panels kept) | 7,801 | 1,748 | 1,350 | 934 |
| Val (all panels) | 8,143 | 340 | 210 | 245 |
| Test (all panels) | 7,716 | 379 | 250 | 194 |

Plus 147 held-out reflection panels (`unknown_eval/panel`), never trained on.
The attention fusion model was then trained for 8 more epochs on panel_cls + fusion_cls +
single images, starting from the first fusion model (`ml/weights/fusion_attention_panel`,
best val macro-F1 0.919). The pipeline now uses this model.

**Result after the fix** (same 8,539 known test panels):

| Input to the retrained fusion model | Accuracy | Macro-F1 | Normal | Hotspot | Shading | Soiled |
|---|---|---|---|---|---|---|
| **Both images** | **93.3%** | 0.781 | 93.5% | 94.4% | 95.4% | 87.1% |
| RGB only | 89.8% | 0.588 | 92.5% | 10.4% | 87.1% | 86.8% |
| Thermal only | 86.2% | 0.650 | 87.3% | 94.0% | 91.2% | 55.7% |

- Both images beat either single image, and again each image covers the weak class of the
  other (hotspot is invisible in RGB; soiling is weak in thermal).
- Macro-F1 is much lower than accuracy because 90% of panels are normal: 501 normal panels
  (6.5%) are still called faulty, which is more than the number of true faults of any class.
  Precision for a fault class is therefore low (e.g. 330 true soiled vs 249 false soiled).
- Some of those "errors" are label limits: a panel next to a defect shares part of it in its
  crop, and DM-PV does not label every defect.

**UNKNOWN check** (class centres from panel_cls train + single images; thresholds keep 95% of
known VAL-scene panels per input mode; held-out = 42 reflection panels of val + test scenes):

| Input | Known test panels flagged | Accuracy on accepted | Wrong predictions caught | Held-out detected |
|---|---|---|---|---|
| Both images | 9.2% | 96.3% | 50.1% | 69.0% (29 of 42) |
| RGB only | 9.6% | 93.5% | 43.0% | 81.0% |
| Thermal only | 8.5% | 89.0% | 27.5% | 42.9% |

About 9% of known panels are flagged although the target was 5%, so the thresholds are a little
tight on test scenes. Half of the wrong predictions are caught by the check.

**Standalone RGB and thermal models, retrained the same way (15 Nov 2026).**
`python -m ml.training.train_classifier --modality <m> --panels --outliers --init ml/weights/<m>_cls/best.pt --name <m>_cls_panel`
adds that modality's panel crops to the existing training set (12 epochs, starting from the
first model). For RGB the DM-PV hotspot panels are left out: those hotspots cannot be seen in an
RGB photo. On their own test sets the models are unchanged (RGB 90.9%, was 90.85%; thermal
88.9%, was 88.65%). The pipeline now uses `rgb_cls_panel` and `thermal_cls_panel`.

**Final three-way comparison on whole scenes** (8,539 known test panels, 327 DM-PV test scenes;
recall per class):

| Model | Accuracy | Macro-F1 | Normal (7,716) | Hotspot (250) | Shading (194) | Soiled (379) |
|---|---|---|---|---|---|---|
| RGB model (was 44.7%) | 91.6% | 0.566 | 94.5% | **0.0%** | 92.8% | 93.4% |
| Thermal model (was 10.7%) | 87.6% | 0.704 | 88.1% | 96.0% | 88.1% | **70.7%** |
| **Fusion, both images (was 57.1%)** | **93.3%** | **0.781** | 93.5% | 94.4% | 95.4% | 87.1% |

- RGB cannot find hotspots (0 of 250); thermal is weak on soiling (71%) and calls 696 normal
  panels soiled. Fusion is the only model that is above 87% on every class.
- RGB has the highest accuracy on normal, shading and soiled panels, and its overall accuracy is
  close to fusion only because hotspots are 3% of the panels. Macro-F1 shows the difference.
- Every model still raises false alarms on normal panels (RGB 427, thermal 915, fusion 501).

UNKNOWN check of the retrained standalone models (thresholds keep 95% of known VAL-scene panels):

| Model | Known test panels flagged | Accuracy on accepted | Wrong predictions caught | Held-out detected (42) |
|---|---|---|---|---|
| RGB | 9.6% | 94.5% | 40.4% | 90.5% |
| Thermal | 9.9% | 90.4% | 30.1% | 54.8% |
| Fusion, both images | 9.2% | 96.3% | 50.1% | 69.0% |

**Limitations.**
- All whole-scene numbers are DM-PV only (one site type, top-down, 1280x1024). Nothing here
  measures another farm, altitude or camera.
- Thermal-only mode depends on the thermal detector, which did not transfer to other sites.
- Fusion needs RGB and thermal of the same frame; there is no automatic alignment.
- No physical_damage panels exist in DM-PV, so that class is untested in the pipeline.
- A fallback tile can cover several panels; its result describes the tile, not one panel.
- Cell names are a 6 x 10 localisation grid on the crop, not physically detected cells.
- Oblique photos: arrays are fitted with rotated rectangles, so strong perspective is not handled.
  (Single panels in oblique photos are handled since 21 Nov 2026, see section 13.)

## 13. Panels from any viewpoint (18–22 Nov 2026)

The first detectors only worked on top-down drone photos of one site type. Uploads of rooftop,
ground and close-up photos found no panels, or boxes that covered several panels. Four changes
were made, each checked with the whole-scene test (table at the end).

**Download safety.** Every new dataset is downloaded only with the user's approval. It must pass
`python -I -m ml.data_prep.check_download <folder>` before use. That check covers:
- allowed file types only
- magic bytes match the file extension
- every image decodes
- YOLO label format
- `yaml.safe_load`
- no links or paths outside the folder

It must also pass a Windows Defender scan. Nothing in a dataset is ever executed.

### 13.1 Single-panel RGB detector (`det_panel`, 18–19 Nov)

`python -m ml.data_prep.build_panel_det` builds one upright box per panel from three sources:
- Roboflow *solarseg* (many viewpoints)
- Roboflow *guangfu* ("panel" class, re-split by original image)
- 940 DM-PV scenes, whose boxes come from our own array detector and frame-line split

Trained with YOLO11s, 640 px (`train_detector --modality panel`).

| Split | Images | Panels | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| val | 1,183 | 17,375 | 95.5% | 92.1% | 0.969 | 0.886 |
| **test** | 741 | 11,660 | **93.6%** | **86.5%** | 0.941 | 0.830 |

**Route choice** (`run_pipeline._locate`). Both RGB detectors run on every photo:
- The array route (det_rgb plus frame-line split) is kept only when its panels and the
  single-panel boxes match one to one. At least `route_match_frac` = 0.7 of each set must
  overlap the other with IoU ≥ 0.4.
- Otherwise the single-panel route is used.

So top-down drone scenes keep the array route and everything else uses single panels.

### 13.2 Thermal detector v2 (`det_thermal2`, 19 Nov)

`det_thermal` (250 images, one flight) boxed cell columns on other drone photos and found nothing
in close-ups. `python -m ml.data_prep.build_thermal_det` adds:
- Roboflow *panel-fyllb* (drone, colour palettes; re-split by original)
- Roboflow *thermal-panel-detection* (close-ups)

All images are converted exactly as the pipeline does it (`thermal_gray`).

| Split | Images | Panels | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| val | 380 | 7,081 | 93.2% | 91.1% | 0.942 | 0.769 |
| **test** | 270 | 8,697 | **94.9%** | **94.6%** | 0.977 | 0.817 |

**Close-ups.** Boxes covering less than `thermal_min_cover` (10%) of the image mean a close-up.
The whole image is then split by frame lines, but only when at least `closeup_min_smooth` (30%)
of it is smooth panel surface.

### 13.3 Thermal classifier for other cameras (`thermal_cls_panel2`, `thermal_cls_panel3`, 20–21 Nov)

On thermal photos from other cameras, almost every panel was called hotspot and then flagged
UNKNOWN. Two new crop sets were made, cut exactly like the pipeline cuts its crops:
- `build_thermal_extra.py`: panels of the new drone set.
  - *normal* is a pseudo-label (the most uniform ~35%), checked by eye.
  - *hotspot* is synthetic (painted cell-sized hot spots), so the model cannot learn
    "new camera = normal".
- `build_thermal_panels.py`: whole panels from the thermal fault datasets, labelled by
  annotators.
  - `det_thermal2` boxes every panel.
  - A panel holding a labelled fault takes that class.
  - A panel touching no label is normal.
  - Panels with held-out, unmapped or mixed labels are skipped.

None of the user's uploads is used for training (perceptual-hash check).

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| `thermal_cls_panel` (before) | 88.9% | 0.879 |
| `thermal_cls_panel2` (+ extra crops) | 87.4% | 0.868 |
| **`thermal_cls_panel3`** (+ human-labelled whole panels; used by the app) | 88.5% | 0.875 |

UNKNOWN panels on two thermal uploads from other cameras:
- 184 → 32 (inspection 55)
- 365 → 17 (inspection 25)

**Resolution rule.** Thumbnails gave false hotspots. A thermal-only image whose short side is under
`thermal_min_short_side` = 256 px now marks every panel UNKNOWN, with the reason "image
resolution too low".

### 13.4 Tilted panel outlines (21–22 Nov)

In oblique photos, an upright box around one panel also covers parts of 2–3 neighbours. Two
complementary fixes were made.

**Outline fixer** (`ml/pipeline/panel_outline.py`). For each box:
1. Look at a window 20% larger than the box.
2. Separate the panel surface from frames and gaps by colour (blue cells vs grey frames) and
   by brightness (long bright frame lines only).
3. Fit four corners, which follow perspective.

The corners are accepted only when all of these hold:
- the region fills ≥ 85% of the outline
- the outline is 30–110% of the box area
- the outline is not cut by the search window
- **every side lies on a real panel edge**: the image steps the same way from inside to outside
  along ≥ 70% of the side, by at least 10 levels

Accepted outlines are marked `kind="outline"`.

**Tilted-box detector** (`det_panel_obb`, YOLO11s-OBB).
`python -m ml.data_prep.build_panel_obb` labels each panel with the minimum-area rotated
rectangle of its polygon. The angles come from a new download: Roboflow
*kharrats-workspace/solar-panels-segmentation-ndfoy* v4 (CC BY 4.0, 1,206 oblique photos; 65%
of 9,960 panel outlines are tilted).
- The uploader put every image in train, so it was split 70 / 15 / 15 by groups of
  near-duplicate photos (perceptual hash and union-find).
- solarseg is left out of OBB training: its "polygons" are upright rectangles drawn around
  tilted panels, which would teach wrong angles.
- Training uses `data_angled.yaml` (new set, guangfu polygon-only images, DM-PV): 60 epochs,
  ±45° rotation augmentation.

**Merge** (`detector.drop_group_boxes`, `combine_panels`, `panel_tilted: true`). Each panel keeps
one region, in this order of trust:
1. edge-checked four-corner outlines, from either detector (tilted boxes are snapped to
   corners where the check passes: `refine_tilted`)
2. tilted boxes
3. upright boxes, only for panels nothing above found

A candidate is skipped when it is the same panel as a kept region or straddles one. A tilted box
that holds two or more much smaller upright boxes is a whole-row box and is dropped.

**Comparison on held-out photos** (`python -m ml.training.compare_panel_detectors`, IoU ≥ 0.5;
F1 of panel finding). For the tilted sources, matching uses polygon IoU, so the angle counts.

| Test photos | Panels | Upright | Upright + outline fixer | Tilted only | **Final merge** |
|---|---|---|---|---|---|
| Oblique (new set) | 1,384 | 0.464 | 0.480 | 0.802 | **0.746** |
| guangfu | 158 | 0.417 | 0.412 | 0.495 | **0.451** |
| DM-PV top-down | — | 0.938 | 0.921 | 0.934 | **0.917** |
| solarseg (upright labels) | 7,681 | 0.869 | 0.868 | 0.763 | **0.798** |

- On the test labels, the tilted detector alone scores higher than the merge. Those labels are
  rotated rectangles, the same shape the tilted detector predicts. On the user's photos the
  edge-checked corners fit perspective-distorted panels better (`docs/figures/tilted_panels_before_after.jpg`:
  red = before, green = now), so they are trusted first.
- solarseg falls 0.87 → 0.80. Its labels are upright boxes around tilted panels (the problem
  being fixed), but the merge also misses some panels in crowded, distant views.

### 13.5 Tilted boxes for thermal panels (22 Nov)

The thermal detector (`det_thermal2`) still drew upright boxes, so in drone thermal photos with
diagonal rows each box also covered parts of its neighbours. Same recipe as 13.4:

- **Data** (`ml/data_prep/build_thermal_obb.py`, `det_thermal_obb`): train / val = Roboflow
  panel-fyllb drone thermal (CC BY 4.0), label = minimum-area rotated rectangle of each panel
  polygon (74% tilted > 5°). Same split by original image as `det_thermal2`, so the test images
  were never seen by either detector. Zenodo and the close-ups have upright boxes around tilted
  panels, so they are test-only. Train 1,668 images / 68,433 panels, val 127 / 4,474,
  test 270 / 8,697. Images converted as in the pipeline (`thermal_gray`, 3 equal channels).
- **Model**: YOLO11s-OBB, 60 epochs (`train_detector --modality thermal_obb`). Test box mAP50
  0.947, mAP50-95 0.828.
- **In the app** (`run_pipeline._locate`, flag `detection.thermal_tilted`): tilted boxes first,
  minus boxes over a whole row (`drop_group_boxes`), upright `det_thermal2` boxes for panels
  they missed (`combine_panels`). The tilted model never saw close-ups and boxed only a piece of
  a close-up panel, so when an upright box fills > 15% of the frame (`detector.is_closeup`) the
  image keeps its upright boxes.

Held-out test (`compare_thermal_detectors.py`, F1 at IoU 0.5; drone thermal by polygon IoU, so
the angle counts; Zenodo / close-ups by upright boxes, i.e. are the panels still found):

| Source | Panels | Upright only | Tilted only | App (combined) |
|---|---|---|---|---|
| drone thermal (real angles) | 7,029 | 0.773 | 0.929 | **0.926** |
| Zenodo rows (upright labels) | 1,596 | 0.910 | 0.844 | 0.882 |
| close-ups (upright labels) | 72 | 0.770 | 0.000 | 0.757 |

- Drone thermal: recall 0.81 → 0.98, matched IoU 0.83 → 0.90.
- Zenodo loses 0.03 F1, close-ups 0.01; the drone gain is far larger.
- `docs/figures/thermal_tilted_panels.jpg`: green boxes from the pipeline on held-out thermal images follow the panel angle; the
  close-up keeps one upright box.

### 13.6 Whole-scene test across these changes

Same 327 DM-PV test scenes as section 12 (top-down, so mostly the array route):

| Pipeline version | RGB | Thermal | Fusion |
|---|---|---|---|
| Section 12 (14–15 Nov) | 91.6% | 87.6% | 93.3% |
| + frame-line split fix (18 Nov) | 92.2% | 89.7% | 94.2% |
| + `det_panel` and route choice (19 Nov) | 92.3% | 89.6% | 94.3% |
| + `det_thermal2` (20 Nov) | 92.3% | 88.4% | 94.3% |
| + `thermal_cls_panel3` (21 Nov) | 92.3% | 86.8% | 94.3% |
| + outline fixer (21 Nov) | 92.1% | 86.9% | 94.2% |
| + tilted boxes (22 Nov) | 92.1% | 86.7% | 94.1% |
| **+ thermal tilted boxes (22 Nov, current)** | **92.1%** | **86.7%** | **94.1%** |

- Thermal-only accuracy on DM-PV fell 89.7% → 86.7%. That is the cost of a thermal model that
  works on other cameras (UNKNOWN on foreign uploads fell by 83–95%, see 13.3).
- Fusion stays at 94%.
- The thermal tilted boxes leave these numbers unchanged: this test classifies panels located in
  the paired scenes, so it checks that classification is unaffected; the detection gain is
  measured in 13.5.
- Earlier results are kept in `ml/weights/pipeline_eval_before_*`.

**Limitations.**
- Oblique-photo accuracy is measured on held-out photos of public sets, not on real farm
  inspections. The user's uploads were checked by eye only.
- Very crowded, distant views (many tiny panels) still lose some panels; a few panels at photo
  edges are missed.
- Thermal tilted boxes are trained on one drone thermal source; close-ups fall back to upright
  boxes.
- The new tilted set has no condition labels; it improves locating panels, not classifying them.

## 14. Web application changes (20–21 Nov 2026)

**User roles and management.**
- Two roles:
  - *Inspector* (`user`): own farms, inspections and reports.
  - *Administrator* (`admin`): also manages users and reviews feedback.
- The login page has an Inspector tab and an Administrator tab. Registration is on the
  Inspector tab only. Signing in on the Administrator tab with a non-admin account is refused.
- `users.is_active` was added (migration `b7d2e4a91c05`). A disabled account cannot sign in
  (403), and its existing tokens stop working (401).
- `GET /admin/users` lists users with their farm and inspection counts.
- `PATCH /admin/users/{id}` changes the role or active flag. An admin cannot change their own
  account, and at least one active admin must remain.
- Tests: `backend/tests/test_users.py`.

**Interface redesign.**
- Dark glass design: Tailwind v4 tokens, a sun-amber and cyan palette, and the Sora and Inter
  fonts.
- An animated backdrop and a short cinematic opening.
  - The opening shows a sunrise over a panel field, a scan beam, the shield emblem and the
    SOLARGUARD wordmark.
  - It plays once per browser session and can be skipped (click, Esc, Enter or Space).
  - It is turned off for users who ask for reduced motion.
- New dashboard health gauge, tabs, and a glass panel drawer.
- The panel drawer now explains the "resolution too low" UNKNOWN.

## 15. Sharper heatmaps (22 Nov 2026)

The Grad-CAM maps came from the last EfficientNet-B0 layer, a 7 x 7 grid, so each heatmap was one
soft blob covering about a tenth of the panel. The heatmap images now use a finer map:

- **LayerCAM** on block 4 (14 x 14): every position weighted by its own positive gradient
  instead of one weight per channel, so it keeps small details.
- **Gated** by the 7 x 7 Grad-CAM (product, renormalised): the coarse map says which region
  drives the class, the fine map where exactly inside it. LayerCAM alone also lights up
  scattered edges elsewhere.
- Overlay: colour blended in proportion to the map (none below 0.1), so the panel stays visible.

Code: `classifiers.PanelClassifier._forward` (`cams_fine`), `explain.overlay`. The affected cells,
affected area and severity still use the 7 x 7 Grad-CAM, so their calibration is unchanged
(re-run on inspections 82, 78 and 72: every severity level identical).

Measured on the faulty panels of saved inspections (blur the top 5% / 15% of the map and see how
much the predicted class loses; peak = map maximum on the hottest 3% of pixels of a hotspot panel):

| Map | Thermal drop 5% / 15% | Thermal peak on hot pixels | Thermal area > 0.5 | RGB drop 5% / 15% | RGB area > 0.5 |
|---|---|---|---|---|---|
| Grad-CAM 7 x 7 (before) | 0.25 / 0.37 | 38% | 11% | 0.13 / 0.21 | 9% |
| LayerCAM 14 x 14 | 0.27 / 0.42 | 59% | 2% | 0.09 / 0.17 | 1% |
| LayerCAM 28 x 28 | 0.42 / 0.48 | 51% | 1% | 0.13 / 0.20 | 0% |
| **Gated 14 x 14 (now)** | 0.27 / 0.42 | **60%** | 2% | 0.13 / 0.19 | 1% |

The 28 x 28 map scores high on thermal deletion but is speckled (single pixels), which is harder
to read. Figure: `docs/figures/heatmaps_before_after.jpg` (crop, before, now).

**Limitations.** 110 thermal and 21 RGB faulty panels from the user's own uploads, with no
pixel-level fault masks; "hottest pixels" is a proxy for hotspot location.

**Stored inspections** were redrawn with `python -m ml.pipeline.redraw_heatmaps` (38 inspections,
3,040 images; old images in `backend/storage_backup/heatmaps_before_sharp`). Each map shows the
evidence for the class stored with the panel, computed with the current models from the saved
crop; for inspections made with an older model the map can differ from the old one. Cells,
severity and the database are unchanged.

## 16. When the tilted RGB detector is unsure of a photo (22 Nov 2026)

A close, steep rooftop photo (inspection 94: grey half-cut panels filling the frame) came out
with 18 regions, several of them long boxes over a whole row or over two panels. Stage by stage:

- det_panel (upright): 35 boxes, one per panel, median score 0.73.
- det_panel_obb (tilted): 16 boxes, median score 0.36, most spanning a row or two panels.
- combine_panels trusts tilted boxes first, so these few weak boxes pushed out the good upright
  ones; drop_group_boxes missed them (in a steep view the upright boxes inside are not much
  smaller than the tilted box).
- The array route (det_rgb + frame-line split) and the outline fixer failed too (the array
  outline cuts across the panels; the half-cut cell lines chop each panel apart).

Tried and rejected (held-out det_panel_obb test split, 843 photos, mean F1 of the four sources,
current 0.728): per-box rules, i.e. dropping tilted boxes over 2+ upright boxes of any size
(0.706-0.725), below 50-75% of the score of the upright boxes they replace (0.708-0.725), or
longer than 3.5 x their width (0.636-0.648); running the tilted model inside each upright box
(still row-long boxes on this photo); extra "thick frame" masks for the outline fixer
(2 -> 4 outlines of 35).

**Kept: an image-level check** (`detector.tilted_trusted`, `detection.panel_tilted_min_rel_conf`
= 0.6): when the tilted boxes' median score is below 0.6 x the upright boxes', the photo uses
the upright route only (upright boxes / edge-checked outlines). Held-out: 7 of 843 photos
switch, mean F1 0.728 -> 0.728 (dmpv 0.917, guangfu 0.447, panelpoly 0.746, solarseg 0.800).
User uploads: only inspection 94 switches (22 others unchanged); it now gets 35 regions, one per
panel, and no box over a row (`docs/figures/rooftop_tilted_fallback.jpg`: before, now).

**Limitation.** In such photos the boxes are upright, so they overlap neighbouring panels. Exact
outlines need tilted-detector training photos of close, steep rooftops, which the current
datasets do not have. Roboflow Universe was searched (11 panel sets with outlines looked at:
satellite / top-down views, single close-ups, or stock photos with watermarks; the one good
match, kharrats, is already R5), so these photos are labelled by hand: drafts from the app
(`ml.data_prep.prelabel_rooftop`), corrected in Roboflow or CVAT, then added with
`ml.data_prep.add_rooftop_labels` (own held-out "rooftop" test split). Steps:
`docs/Labelling_Guide.md`.

## 17. YOLO detector audit (23 Nov 2026)

All five detectors (det_rgb, det_panel, det_panel_obb, det_thermal2, det_thermal_obb) were checked.

**Consistent:**
- **Models:** each `ml/weights/<name>/best.pt` is byte-identical to its training run, with the
  task the app calls (segment / detect / obb), one class and imgsz 640 (= `pipeline.yaml`).
- **Labels:** no malformed, out-of-range, zero-size or orphan labels, and no image appears in
  two splits.
- **Thermal preprocessing:** training images have 3 equal channels (`thermal_gray` -> `gray3`),
  as in the app.

**Found and fixed:**
- **Model cache too small:** `detector._model` cached only 4 models but the app uses 5, so they
  were reloaded from disk when RGB and thermal inspections alternate. The cache now holds 8.
- **One wrong array label:** `DJI_20241113135106_0001_W_MP4-0222_jpg` (det_rgb train) shows many
  panel arrays, but its label file is empty. It is now left out by `build_det_datasets.py`
  (`MISLABELLED`). The other 10 empty labels are true no-panel images (trees, fields, roofs).
  1 of 3,387 training images, so det_rgb was not retrained for it.

**Found, reported here (test scores were too optimistic):**
- **Leaked test photos:** a 16 x 16 perceptual-hash check found 362 of det_panel's 741 test
  photos nearly identical to a train / val photo. Most are inside solarseg (its uploader splits
  repeat photos); some are the same photo published in two Roboflow sets (guangfu vs solarseg
  or kharrats). Re-scored on the 379 clean photos:

  | Detector | Test photos | mAP50 | mAP50-95 |
  |---|---|---|---|
  | det_panel | all 741 (earlier report) | 0.941 | 0.830 |
  | det_panel | near-copies only | 0.993 | 0.964 |
  | **det_panel** | **379 clean** | **0.886** | **0.710** |
  | det_panel_obb | all 843 (earlier report) | 0.597 | 0.423 |
  | **det_panel_obb** | **486 clean** | **0.783** | **0.639** |

  The clean numbers are the honest ones. det_panel_obb was not trained on solarseg, so its low
  "all" number comes from solarseg's upright labels (wrong angles), not from leakage.
- **Detectors themselves:** not affected. Duplicates in a test split inflate the score; they do
  not harm the model. For a future retrain, group near-duplicates across ALL sources before
  splitting.
- **Thermal:** 8 of 270 test images are neighbouring frames of a training flight (same site,
  different frames), which is mild. det_rgb: no overlap.
- **Licence risk:** several guangfu / solarseg photos carry a Shutterstock watermark despite the
  sets' CC BY 4.0 label. Do not show them in the report or demo.

## 18. More precise heatmaps (28 Nov 2026)

The heatmap images (section 15) now combine two changes; cells, affected area and severity still
use the 7 x 7 Grad-CAM, so they are unchanged.

- **Two layers:** the gated map uses the geometric mean of LayerCAM on blocks 3 and 4 (both
  14 x 14), so a spot must be supported by both layers; the maps are combined after a smooth
  upsampling to 112 x 112 instead of cell by cell.
- **Mirror averaging:** the map of the crop is averaged with the map of the mirrored crop (same
  class). Evidence really in the panel appears in both; one-off spots that come from where a
  pattern falls on the network's grid do not. Costs one extra forward / backward pass per batch
  (about 27-30 ms per panel on the RTX 4070, all three maps included).

Same test as section 15 (faulty panels of saved inspections; 104 RGB, 113 thermal):

| Map | Thermal drop 5% / 15% | Thermal peak on hot pixels | RGB drop 5% / 15% |
|---|---|---|---|
| Gated 14 x 14 (section 15) | 0.28 / 0.43 | 60% | 0.08 / 0.12 |
| + mirror averaging | 0.28 / 0.45 | 67% | 0.08 / 0.16 |
| Input 448 px, 28 x 28 map | 0.29 / 0.46 | 58% | 0.06 / 0.10 |
| Multi-scale 224 + 448 px, mirrored | 0.33 / 0.51 | 67% | 0.05 / 0.11 |
| Guided filter on the crop | 0.27 / 0.43 | 67% | 0.10 / 0.16 (larger blobs) |
| **Blocks 3 + 4, mirrored (now)** | **0.35 / 0.45** | **66%** | **0.08 / 0.16** |

Rejected: higher input resolution helps thermal a little but loses on RGB and costs 4 passes; the
guided filter scores well on RGB but spreads each spot into a blob, which is less precise to the
eye. The chosen map is the best for both modalities together and visibly removes stray spots.

**Stored inspections** were redrawn again (`python -m ml.pipeline.redraw_heatmaps --backup
backend/storage_backup/heatmaps_before_precise`).
