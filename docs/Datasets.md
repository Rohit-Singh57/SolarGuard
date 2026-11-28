# SOLARGUARD — Dataset Guide

Researched November 2026. **Verified** = details confirmed on the dataset's own page.
**Unverified** = found via search or a paper; open the page and confirm counts and licence before use.
Always check the licence and cite each dataset in your project report.

---

## 0. Roboflow Universe — checked labelled datasets (recommended)

Checked on 12 Nov 2026 with the Roboflow API: the image counts, the label classes and the
train/valid/test splits are real, I opened sample images to confirm whether they are drone,
thermal or RGB, and every set has a downloadable version. All are **CC BY 4.0**, so cite them in your report.

**Note on "labels":** a *classification* dataset has no boxes. Its label is the folder or class name
of each image. A *detection* dataset has a box per object. Both are labelled data.

### 0.1 Thermal

| # | Dataset | Type | Images | Classes | What it's for |
|---|---|---|---|---|---|
| T1 | [infrared photovoltaic](https://universe.roboflow.com/qqqqqq-ssxgw/infrared-photovoltaic) | Detection, **drone thermal** (grayscale) | **7,332** | SingleHotSpot, MultiHotSpot, SingleDiode, MultiDiode, SingleByPassed, MultiByPassed, StringOpenCircuit, StringReversedPolarity | Main **thermal fault** dataset: crop the boxes to get labelled classifier images |
| T2 | [EdiVision V1.0](https://universe.roboflow.com/edivision/edivision-v1-0) | Detection, **drone thermal** (colour palette) | 1,808 (+augmented) | **module**, cell, multi cell, string, substring, shade, glare, reverse polarity | **Thermal panel detector** (it has a *module* class) plus extra faults |
| T3 | [v2 – Panel Fault Classification](https://universe.roboflow.com/tva-ao9bm/v2-panel-fault-classification) | Classification, thermal module crops | 7,887 | Normal, Hot Cell, Diode, Module In Short Circuit, Substring in Short Circuit, PID | **Thermal classifier**, including plenty of *Normal* examples |
| T4 | [Drone (Tunghai University)](https://universe.roboflow.com/tunghai-university-cqfqx/drone-du48e) | Detection, thermal (FLIR) | 4,252 | hotspot, fault | Extra hotspot data. It is the most-downloaded set here (124 downloads). |

### 0.2 RGB

| # | Dataset | Type | Images | Classes | What it's for |
|---|---|---|---|---|---|
| R1 | [solar panel classification](https://universe.roboflow.com/turki-aljutaili/solar-panel-classification-ndfur) | Classification, RGB close-ups | **13,112** | Clean, Dusty, Bird-drop, Physical-Damage | Main **RGB classifier** |
| R2 | [Classify And Conditionally Detect](https://universe.roboflow.com/superfly/classify-and-conditionally-detect-single-label-classification-o34oi) | Classification, RGB | 6,222 | Clean, Dusty, Bird-drop, Electrical-damage, Physcial-Damage, Snow-Covered (+Unlabeled: drop it) | Adds **Electrical-damage** and **Snow** to R1 |
| R3 | [ESG_Project2](https://universe.roboflow.com/project-isgig/esg_project2) | Detection, **drone RGB** | 8,965 | Normal Solar Panel, Anomaly Solar Panel, Surface Contaminants, Structural Damage, Snow | Drone-view RGB panels with health labels, for both detection and classification |
| R4 | [photovoltaic (foia)](https://universe.roboflow.com/foia-lzkoo/photovoltaic-0enc4) | Instance segmentation, **drone RGB solar farm** (4056×3040) | 4,699 | photovoltaic | **RGB solar-farm detector**. The masks outline panel rows, which fits the blueprint's oriented-box detection and per-panel split. |
| R5 | [Solar panels Segmentation (kharrats)](https://universe.roboflow.com/kharrats-workspace/solar-panels-segmentation-ndfoy) v4, CC BY 4.0 | Instance segmentation, **oblique rooftop / close-up RGB** | 1,206 | panel (one tilted outline per panel; 65% of 9,960 outlines tilted) | **Tilted-box panel detector** (`det_panel_obb`, added 21 Nov 2026). Passed `check_download` and Windows Defender. Re-split 70/15/15 by near-duplicate groups. See Data_Pipeline.md section 13.4. |

### 0.3 Checked and rejected

| Dataset | Why not |
|---|---|
| Solar-Panel-Detector (ariel-drabkin) | **Satellite** images: panels are far too small to inspect |
| Thermal&RGB (zoe-mazurkiewicz) | Despite the name, the samples are RGB snow photos with only 2 classes. Not a fault set. |
| Solar panel maintenance (solarpanels-mi4yb) | Many images have **no labels** |
| erenssolars | Watermarked stock photos and duplicate class names (Dust/Dusty/Dirty) |
| Hotspot-PV (veges), MySolarForkImages | RGB and thermal mixed together, 20–41 inconsistent class names |

### 0.4 Coverage check against the 5 SOLARGUARD classes

Exact counts from the Roboflow API (12 Nov 2026). Classification sets count **images**, detection
sets count **boxes**. Rule of thumb for fine-tuning a pretrained CNN: ≥ 500 per class is good,
200–500 is workable with augmentation and class weights, and < 200 is weak.

**Thermal**

| Class | Sources (count) | Total | Verdict |
|---|---|---|---|
| normal | T3 Normal 4,128 · InfraredSolarModules No-Anomaly 10,000 | ~14,100 | ✅ Plenty (undersample) |
| soiled | InfraredSolarModules Soiling 205 · (Mendeley bird-drop thermal 410, labels unverified) | **205–615** | ⚠️ **Weak** |
| physical_damage | InfraredSolarModules Cracking 941 · PVMD Cracks 350 | ~1,290 | ✅ OK |
| hotspot | T1 ~21,000 boxes · T3 3,759 · InfraredSolarModules ~6,100 · T2 ~3,170 · T4 ~11,000 | 40,000+ | ✅ Plenty (undersample) |
| shading | InfraredSolarModules Shadowing 1,056 + Vegetation 1,639 · PVMD 300 · T2 shade 62 | ~3,050 | ✅ OK |

**RGB**

| Class | Sources (count) | Total | Verdict |
|---|---|---|---|
| normal | R1 Clean 2,780 · R2 Clean 1,486 · R3 Normal 5,895 | ~10,100 | ✅ Plenty |
| soiled | R1 Dusty 4,404 + Bird-drop 3,958 · R2 865 + 1,546 · R3 Contaminants 5,278 | ~16,000 | ✅ Plenty |
| physical_damage | R1 1,970 · R2 1,130 · R3 Structural 5,862 | ~9,000 | ✅ Plenty |
| hotspot | R2 Electrical-damage 582 | **582** | ⚠️ **Weak but usable** |
| shading | R2 Snow-Covered 1,137 · R3 Snow 5,575 | ~6,700 | ⚠️ **Snow only, with no shadows, trees or debris** |

**Detection and fusion**

| Need | Source | Verdict |
|---|---|---|
| RGB panel detector | R4 foia 25,408 panel-row masks | ✅ OK |
| Thermal panel detector | T2 *module* only 207 boxes | ⚠️ Weak, so use the **Zenodo thermal set (26,678 panels)** as the main source |
| Paired RGB + thermal | none | ❌ **Missing**: see section 4 |

**Gaps and fixes**
1. **Thermal soiled (205):** add the Mendeley bird-drop thermal set, then use heavy augmentation
   and a weighted loss. Thin dust is genuinely hard to see in thermal images, so a low score here is real physics and can be reported as such.
2. **RGB hotspot (582):** use it with class weights. Most electrical faults are invisible in RGB, so
   this class is expected to be weak for the RGB model.
3. **RGB shading is snow only:** add about 300–500 photos of panels with shadows, leaves or debris
   (phone photos of rooftop panels in late afternoon work), or add synthetic shadows as an augmentation.
   Otherwise the model learns "shading = snow".
4. **Thermal panel detector:** train it on the Zenodo set, not T2.
5. **Overlap:** R1 and R2 probably come from the same Kaggle source. Remove duplicate images
   (perceptual hashing) **before** splitting, or the test scores will be inflated.

**Point for the report:** RGB is weak on *hotspot* and thermal is weak on *soiled*, and each modality is
strong where the other is weak. That complementarity is the evidence for the fusion model.

**PVMD rejected after download (12 Nov 2026):** the same photos are stored in its Cracks,
Hotspots *and* Shadings folders under different file names (989 of 1,000 images collide across
labels in the duplicate check). Its labels contradict each other, so it is excluded from training.

**Rejected after counting:** *blackwhite solar anomalyy* is a re-upload of InfraredSolarModules
(identical class counts, missing most No-Anomaly images), so use the GitHub original. *final_correct_data* has 0 Soiling labels.

**Added in the gap-fixing pass (RGB electrical damage), all CC BY 4.0:**
[Solar Final 04/08](https://universe.roboflow.com/divya-projects/solar-final-04-08-llgjx) ·
[Solar panel New](https://universe.roboflow.com/workspace1-gkeyz/solar-panel-new) ·
[Surface defect detetction](https://universe.roboflow.com/vicky-gddwn/surface-defect-detetction) ·
[6 classes solar panel](https://universe.roboflow.com/hana-xtn2p/6-classes-solar-panel-jkmjj) ·
[Faulty Solar Pannel](https://universe.roboflow.com/exploreml/faulty-solar-pannel).
Final per-class counts are in [Data_Pipeline.md](Data_Pipeline.md).

### 0.5 Paired RGB + thermal on Roboflow
**None found.** Roboflow has no paired dataset for PV faults, so section 4 still applies.

---

## 1. Summary — what to use for each model

| Need | Primary choice | Backup / extra |
|---|---|---|
| Thermal **classification** | T3 (7,887) + crops from T1 (7,332 images) | InfraredSolarModules (20,000), PVMD (1,000) |
| Thermal **panel detection** | T2 EdiVision (*module* class) | Zenodo *Thermal PV Panel Detection* (26,678 panels) |
| RGB **classification** | R1 (13,112) + R2 (6,222) | R3 crops, Kaggle sets |
| RGB **panel detection** | R4 foia (drone solar farm) | R3 ESG_Project2 |
| **Paired RGB + thermal (fusion)** | PV30 (University of Catania): *download not located yet* | RGBIRPV (*ask authors*), own drone capture |
| Solar / non-solar **validator** | Any solar images above (positive) | Non-solar images, e.g. COCO subset (negative) |

---

## 2. Thermal datasets

### 2.1 InfraredSolarModules — ✅ Verified
- **Link:** https://github.com/RaptorMaps/InfraredSolarModules
- **Content:** 20,000 infrared module crops, 24 × 40 px, 12 classes (ICLR 2020 workshop, Raptor Maps).
- **Download:** `2020-02-14_InfraredSolarModules.zip` in the repo (`images/` + `module_metadata.json`).
- **Licence:** MIT (repository).
- **Classes and counts → SOLARGUARD class:**

| Source class | Count | → SOLARGUARD |
|---|---|---|
| No-Anomaly | 10,000 | normal |
| Cell / Cell-Multi | 1,877 / 1,288 | hotspot |
| Hot-Spot / Hot-Spot-Multi | 251 / 247 | hotspot |
| Diode / Diode-Multi | 1,499 / 175 | hotspot |
| Offline-Module | 828 | hotspot |
| Cracking | 941 | physical_damage |
| Soiling | 205 | soiled |
| Shadowing | 1,056 | shading |
| Vegetation | 1,639 | shading |

- **Notes:** Very small images (24 × 40) — upscale to 224 for the classifier. Heavily imbalanced
  (half are No-Anomaly; Soiling only 205) → undersample Normal, use weighted loss.

### 2.2 PVMD — ✅ Verified
- **Link:** https://data.mendeley.com/datasets/5ssmfpgrpc/1 (DOI 10.17632/5ssmfpgrpc.1)
- **Content:** 1,000 thermal images (self-acquired + augmented), DJI Mavic 3 Thermal, South Africa, 2024.
- **Classes:** Hotspots 350 → hotspot · Cracks 350 → physical_damage · Shadings 300 → shading.
- **Licence:** CC BY 4.0.
- **Notes:** Includes augmented copies — keep augmented versions of the same image in the same
  split to avoid test-set leakage.

### 2.3 STHS-277 (Alfaro-Mejía et al., 2019) — ⚠️ Unverified page
- **Link:** https://dx.doi.org/10.1016/j.dib.2019.104441 (Data in Brief)
- **Content:** 277 aerial thermographic images (Zenmuse XT on DJI Matrice 100); snail trails, hot spots, sound cells.
- **Use:** Full scenes → extra thermal **detection** data after you draw panel boxes; hot spots → hotspot.

### 2.4 Thermal PV Panel Detection Dataset (Zenodo) — ✅ Verified
- **Link:** https://zenodo.org/records/16420123 (DOI 10.5281/zenodo.16420123)
- **Content:** 351 thermal images, 640 × 512, DJI Mavic 3T, PV farm in Thessaloniki, Greece.
  **26,678 annotated panels** (train 235 / val 83 / test 35 images).
- **Licence:** CC BY 4.0 · Size: 15.2 MB zip.
- **Use:** **Best source for the thermal YOLO panel detector.** Annotation format not stated on the
  page — check after download and convert to YOLO-OBB if needed.

### 2.5 UAV radiometric thermal imagery, Catanzaro (Mendeley) — ✅ Verified (sample set)
- **Link:** https://data.mendeley.com/datasets/5jkd8b3zh5/1
- **Content:** Radiometric thermal images, DJI Zenmuse H20T (640 × 512), 1.8 MW rooftop plant, Italy.
  Fault types shown: hot spot, short-circuited module, open-circuited module, open-circuited sub-string.
- **Licence:** CC BY 4.0. Image count not stated.
- **Use:** **Radiometric** → real temperatures for testing the **ΔT** severity calculation.

### 2.6 Bird-dropping hotspot thermal dataset (Mendeley) — ⚠️ Unverified page
- **Link:** https://data.mendeley.com/datasets/8sxfmrpfpv (DOI 10.17632/8sxfmrpfpv.1)
- **Content:** 410 thermal images (UTi165A handheld camera) with train/val/test split.
- **Use:** Extra soiled/hotspot thermal examples.

---

## 3. RGB datasets

### 3.1 Solar Panel Images Clean and Faulty (Kaggle) — ⚠️ Unverified counts
- **Link:** https://www.kaggle.com/datasets/pythonafroz/solar-panel-images
- **Content (commonly reported):** 6 folders — Clean, Dusty, Bird-drop, Electrical-damage,
  Physical-damage, Snow-covered. Confirm counts and licence on Kaggle (login required).
- **Mapping:** Clean → normal · Dusty, Bird-drop → soiled · Physical-damage → physical_damage ·
  Electrical-damage → hotspot · Snow-covered → shading.

### 3.2 PV Panel Defect Dataset (Kaggle) — ⚠️ Unverified
- **Link:** https://www.kaggle.com/datasets/alicjalena/pv-panel-defect-dataset
- **Content (from a secondary description):** same 6 class names, about 15,000 images.
- **Note:** May overlap with 3.1 — check for duplicate images before merging (use image hashing).

### 3.3 Roboflow "solarpanel" (UAV RGB defects, boxes) — ⚠️ Licence unstated
- **Link:** https://universe.roboflow.com/solarpaneldataset/solarpanel-ggmtm
- **Content:** 1,578 images (1,104 / 312 / 162), **bounding boxes**, COCO JSON.
  Classes: Bird Drop, Clean, Dusty, Electrical, Physical.
- **Used by:** arXiv 2509.05348 (benchmark of detectors for UAV solar inspection).
- **Use:** RGB **panel detection** (merge all classes into one "panel" class) **and** RGB
  classification (crop each box and use its label).

### 3.4 Roboflow "Aerial Solar Panels" — ⚠️ Unverified licence
- **Link:** https://universe.roboflow.com/urban-w6wzv/aerial-solar-panels-zurkq
- **Content:** 53 DJI drone images, 267 polygon labels. Small, but true aerial farm views —
  useful as extra detection data / test images for the demo.

---

## 4. Paired RGB + thermal datasets (for the fusion model)

This is still the **hardest data to get**. The options, best first:

### 4.1 PV30 — University of Catania — ⚠️ Download not yet located
- **Source:** PhD thesis by S. F. Onorato:
  https://www.iris.unict.it/retrieve/71eb22fa-f998-4ef0-ab95-aec8730efe0b/Tesi-Onorato%20Salvatore%20Fabio-Rev-01.pdf
- **Described as:** publicly available, **5,000+ high-resolution RGB and thermal UAV images** from
  nine flights, pixel masks for panels and bounding boxes for thermal anomalies; designed for
  early/late RGB-thermal fusion.
- **Action:** read the thesis's dataset chapter for the download link; if absent, email the
  author / supervisor (University of Catania) and ask for academic access.

### 4.2 RGBIRPV — RFE-YOLO paper — ⚠️ Availability unknown
- **Source:** "RFE-YOLO: A Study on Photovoltaic Module Fault Detection Algorithm Based on
  Multimodal Feature Fusion" — https://pmc.ncbi.nlm.nih.gov/articles/PMC12609231/
- **Described as:** paired visible + thermal UAV images at fixed altitude; hot spots, diode short
  circuits, physical obstructions.
- **Action:** check the paper's *Data Availability Statement*; otherwise email the corresponding author.

### 4.3 Ask authors of thermal datasets for the matching RGB frames
DJI **Mavic 3T** and **Zenmuse H20T** record a wide-angle RGB photo **at the same moment** as each
thermal photo. The Zenodo detection set (2.4, Mavic 3T) and the Catanzaro set (2.5, H20T) therefore
very likely have RGB twins that were simply not published. A polite email explaining it is for an
MCA academic project often gets a positive reply.

### 4.4 Capture your own small paired set
- Borrow / rent a Mavic 3T or H20T drone (local drone-survey companies, college departments),
  or visit a nearby solar plant / rooftop installation with permission.
- Even **200–500 paired panel crops** is enough to fine-tune the fusion head on top of backbones
  pre-trained on the large single-modality datasets above. State this clearly in the report.

### 4.5 Fallback if no paired data is found
Train the RGB and thermal branches on their own datasets, then train/evaluate the fusion head on
whatever small paired set you have. Report this honestly as a limitation — do **not** pair random
RGB and thermal images of different panels; examiners will spot it and it invalidates fusion results.

---

## 5. Recommended download order

1. **InfraredSolarModules** (GitHub, no login) — thermal classifier can start immediately.
2. **Zenodo thermal detection set** — thermal YOLO detector.
3. **PVMD** (Mendeley) — more thermal classes.
4. **Kaggle RGB set(s)** — needs a free Kaggle account.
5. **Roboflow solarpanel** — needs a free Roboflow account; export as YOLO.
6. In parallel: **emails** for PV30, RGBIRPV and RGB twins of 2.4 / 2.5.

Store everything under `ml/data/raw/<dataset_name>/` (already Git-ignored), and keep each
dataset's original licence/README file next to it.

---

## 6. Class coverage check (after mapping)

| SOLARGUARD class | Thermal sources | RGB sources |
|---|---|---|
| normal | InfraredSolarModules | Kaggle Clean, Roboflow Clean |
| soiled | InfraredSolarModules Soiling (small), bird-drop thermal set | Kaggle Dusty + Bird-drop, Roboflow |
| physical_damage | InfraredSolarModules Cracking, PVMD Cracks | Kaggle Physical-damage, Roboflow Physical |
| hotspot | InfraredSolarModules (Cell/Hot-Spot/Diode/Offline), PVMD Hotspots | Kaggle Electrical-damage (few), Roboflow Electrical |
| shading | InfraredSolarModules Shadowing + Vegetation, PVMD Shadings | Kaggle Snow-covered (**no general shadow class**) |

**Gaps to plan for:** RGB *shading* is only snow-covered → add shadow/vegetation RGB images from
Roboflow or your own photos. Thermal *soiled* is small (≈205 + bird-drop set) → augment carefully.

---

## 7. Already on this laptop

`D:\SolarGaurd` contains **PVF-10** (5,579 thermal crops, 10 classes, Applied Energy 2024) and
**SolarFCD** (RGB + thermal benchmark, CC BY 4.0). They can be copied in as extra training data if needed.

---

## Sources

- InfraredSolarModules — https://github.com/RaptorMaps/InfraredSolarModules
- PVMD — https://data.mendeley.com/datasets/5ssmfpgrpc/1
- Thermal PV Panel Detection (Zenodo) — https://zenodo.org/records/16420123
- Catanzaro radiometric set — https://data.mendeley.com/datasets/5jkd8b3zh5/1
- Bird-dropping thermal set — https://data.mendeley.com/datasets/8sxfmrpfpv
- STHS-277 — https://www.pubmed.gov/31667220/
- UAV detector benchmark (Roboflow source) — https://arxiv.org/html/2509.05348v2
- Roboflow solarpanel — https://universe.roboflow.com/solarpaneldataset/solarpanel-ggmtm
- Roboflow Aerial Solar Panels — https://universe.roboflow.com/urban-w6wzv/aerial-solar-panels-zurkq
- Kaggle Solar Panel Images — https://www.kaggle.com/datasets/pythonafroz/solar-panel-images
- Kaggle PV Panel Defect — https://www.kaggle.com/datasets/alicjalena/pv-panel-defect-dataset
- PV30 thesis — https://www.iris.unict.it/retrieve/71eb22fa-f998-4ef0-ab95-aec8730efe0b/Tesi-Onorato%20Salvatore%20Fabio-Rev-01.pdf
- RFE-YOLO / RGBIRPV — https://pmc.ncbi.nlm.nih.gov/articles/PMC12609231/
- Thermal + RGB fusion with PVF-10 — https://arxiv.org/html/2512.06504
- PVF-10 paper — https://ideas.repec.org/a/eee/appene/v376y2024ipas0306261924015708.html
