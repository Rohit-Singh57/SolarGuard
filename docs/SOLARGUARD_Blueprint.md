# SOLARGUARD — Project Blueprint

**AI-based Solar Farm Health Inspection using RGB, Thermal and Fusion Deep Learning with Explainable AI**

MCA Final Year Project · Blueprint v1.0 · November 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Scope](#3-scope)
4. [Feature List](#4-feature-list)
5. [Class Definitions](#5-class-definitions)
6. [System Architecture](#6-system-architecture)
7. [Processing Pipeline (Stage by Stage)](#7-processing-pipeline-stage-by-stage)
8. [The Three Models](#8-the-three-models)
9. [UNKNOWN Detection (Open-Set Recognition)](#9-unknown-detection-open-set-recognition)
10. [Explainability — Grad-CAM](#10-explainability--grad-cam)
11. [Severity Assessment](#11-severity-assessment)
12. [Maintenance Priority List](#12-maintenance-priority-list)
13. [Colour-Coded Farm Map](#13-colour-coded-farm-map)
14. [Inspection History & Comparison](#14-inspection-history--comparison)
15. [Human Feedback Loop](#15-human-feedback-loop)
16. [Downloadable Reports](#16-downloadable-reports)
17. [Datasets & Labelling Plan](#17-datasets--labelling-plan)
18. [Training Plan & Evaluation Metrics](#18-training-plan--evaluation-metrics)
19. [Database Design](#19-database-design)
20. [REST API Design](#20-rest-api-design)
21. [Frontend Pages](#21-frontend-pages)
22. [Technology Stack](#22-technology-stack)
23. [Folder Structure](#23-folder-structure)
24. [Non-Functional Requirements](#24-non-functional-requirements)
25. [Testing Plan](#25-testing-plan)
26. [Project Timeline](#26-project-timeline)
27. [Risks & Mitigations](#27-risks--mitigations)
28. [Project Report Chapter Mapping](#28-project-report-chapter-mapping)
29. [Future Scope](#29-future-scope)

---

## 1. Project Overview

SOLARGUARD is a web application that inspects solar farms from aerial or ground images.
A user uploads an image of a solar farm (RGB, thermal, or both). The system:

1. validates the image,
2. detects every solar panel and divides each panel into numbered cells,
3. extracts deep features and predicts the health condition of each panel,
4. rejects uncertain predictions as **UNKNOWN**,
5. explains each prediction with a **Grad-CAM** heatmap,
6. computes an evidence-based **severity score**,
7. ranks panels into a **maintenance priority list**,
8. shows results on a **colour-coded farm map**,
9. stores every inspection for **history and comparison**,
10. accepts **user feedback** on wrong predictions,
11. exports a **downloadable PDF / CSV / JSON report**.

Three independent model pipelines are provided:

| Mode | Input | Purpose |
|---|---|---|
| **RGB-only** | Visible-light image | Surface faults: dust, cracks, bird droppings, shading |
| **Thermal-only** | Infrared image | Electrical faults: hotspots, bypass-diode failures |
| **Fusion (RGB + Thermal)** | Both images of the same farm | Combines both views for the most reliable diagnosis |

---

## 2. Objectives

1. Build an automatic pipeline that detects panels and cells in solar farm images.
2. Train and compare three classifiers (RGB, Thermal, Fusion) on 5 health classes.
3. Detect out-of-distribution images and label them **UNKNOWN** instead of guessing.
4. Make predictions explainable using Grad-CAM.
5. Convert predictions into actionable outputs: severity, priority and recommendations.
6. Provide a usable web application with history, feedback and downloadable reports.
7. Show experimentally that the fusion model outperforms single-modality models.

---

## 3. Scope

**In scope**

- Still images (JPG / PNG / TIFF; thermal as false-colour or radiometric JPG).
- Panel-level classification, with cell-level localisation of the fault.
- Single-user and multi-user use via login.
- Inspection history per farm.

**Out of scope (listed as future scope)**

- Live drone video streaming.
- Electroluminescence (EL) images.
- Exact power-loss estimation in kWh.
- Mobile app.

---

## 4. Feature List

### 4.1 Core features (original idea)

| # | Feature | Description |
|---|---|---|
| F1 | Image validation | Format, size, resolution, blur, and "is this a solar farm?" check |
| F2 | Pre-processing | Resize, normalise, denoise, thermal palette normalisation |
| F3 | Panel detection | Detect each panel using an oriented bounding-box detector |
| F4 | Cell segmentation & numbering | Straighten each panel and split into a cell grid, e.g. `P07-R2C5` |
| F5 | Feature extraction | CNN backbone features per panel |
| F6 | Health prediction | 5-class classification |
| F7 | UNKNOWN class | Open-set rejection of uncertain inputs |
| F8 | Grad-CAM | Heatmap explaining the prediction |
| F9 | Severity assessment | Low / Medium / High / Critical |
| F10 | Three models | RGB-only, Thermal-only, Fusion |
| F11 | Downloadable results | PDF, CSV, JSON |

### 4.2 Selected enhancements

| # | Enhancement | Summary |
|---|---|---|
| E1 | **Colour-coded farm map** | Interactive map of detected panels coloured by health; click to drill down |
| E2 | **Maintenance priority list** | Ranked list of panels with recommended action |
| E5 | **Inspection history** | Store inspections per farm; compare two inspections panel by panel |
| E7 | **Human feedback** | Users correct wrong predictions; admin exports corrections for retraining |
| E9 | **Rich downloadable report** | Professional PDF with annotated images, heatmaps, tables and recommendations |

---

## 5. Class Definitions

All three models share **the same 5 classes** (required for fusion), plus the open-set **UNKNOWN** output.

| ID | Class | Visible in RGB | Visible in Thermal | Typical cause |
|---|---|---|---|---|
| 0 | **Normal** | ✔ | ✔ | Healthy panel |
| 1 | **Soiled / Dust** | ✔ strong | ◐ weak, mild uniform heating | Dust, sand, bird droppings, pollen |
| 2 | **Physical Damage** | ✔ strong | ◐ cracked cells may heat | Cracked glass, broken frame, delamination |
| 3 | **Hotspot / Electrical Fault** | ✘ mostly invisible | ✔ strong | Defective cell, bypass diode, string fault |
| 4 | **Shading / Obstruction** | ✔ | ✔ cooler or patterned region | Trees, poles, snow, debris, leaves |
| — | **UNKNOWN** | — | — | Low-confidence or out-of-distribution input (not a trained class) |

> **Why this table matters for the viva:** some faults are only visible in one modality
> (e.g. Hotspot is nearly invisible in RGB; Dust is weak in thermal). This is exactly the
> argument for the **fusion model**, and the experiments in Section 18 should prove it.

---

## 6. System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          FRONTEND  (React + Tailwind)                    │
│  Login │ Dashboard │ New Inspection │ Results + Farm Map │ Priority List │
│  Panel Detail (Grad-CAM) │ History & Compare │ Feedback Review │ Reports │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │  REST / JSON  (JWT auth)
┌───────────────────────────────▼──────────────────────────────────────────┐
│                          BACKEND  (FastAPI)                              │
│  Auth │ Farms │ Inspections │ Results │ Feedback │ Reports │ Admin       │
│                                │                                         │
│                     Job queue (background tasks)                         │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────────────────┐
│                      ML INFERENCE ENGINE  (PyTorch)                      │
│  Validator → Pre-process → Panel Detector → Cell Splitter →              │
│  [RGB | Thermal | Fusion] Classifier → Open-set check → Grad-CAM →       │
│  Severity → Priority                                                     │
└──────────────┬────────────────────────────────────┬──────────────────────┘
               │                                    │
     ┌─────────▼─────────┐                ┌─────────▼──────────┐
     │  Database          │                │  File storage       │
     │  SQLite / Postgres │                │  uploads, crops,    │
     │  users, farms,     │                │  heatmaps, reports  │
     │  inspections, ...  │                │                     │
     └────────────────────┘                └─────────────────────┘
```

**Processing is asynchronous:** an upload creates a job, the frontend polls the job status
and shows a progress bar (Validating → Detecting → Classifying → Explaining → Done).

---

## 7. Processing Pipeline (Stage by Stage)

### Stage 1 — Image Validation

| Check | Method | Rejection message |
|---|---|---|
| File type | Extension + magic bytes (Pillow) | "Unsupported format. Use JPG, PNG or TIFF." |
| File size | ≤ 25 MB | "File too large." |
| Resolution | min 640 × 480 | "Image resolution too low." |
| Corruption | Pillow `verify()` | "File is corrupted." |
| Blur | Variance of Laplacian < threshold | "Image is too blurry." |
| Modality match | Colour statistics (thermal images are near-single-channel or use a palette) | "This looks like an RGB image, but Thermal mode was selected." |
| **Solar content** | Binary CNN classifier *solar-farm vs not* (or CLIP zero-shot as a baseline) | "No solar panels found in this image." |
| Fusion pair | Both images present; aspect ratio and capture time (EXIF) compatible | "RGB and thermal images do not appear to be a pair." |

### Stage 2 — Pre-processing

- Resize longest side to 1280 px (detector input), keep aspect ratio (letterbox).
- RGB: normalise to ImageNet mean/std; optional CLAHE for low-contrast images.
- Thermal: convert palette to single-channel intensity, min-max normalise;
  if radiometric data is available, keep the temperature matrix for ΔT computation.
- Store original + processed copies.

### Stage 3 — Panel Detection

- **Model:** YOLO11-OBB (oriented bounding boxes) — drone images show panels at an angle.
- **Output per panel:** rotated box (cx, cy, w, h, θ), confidence.
- **Post-processing:** NMS, discard boxes below 0.4 confidence or with unrealistic aspect ratio.
- **Panel numbering:** cluster box centres into rows (by y-coordinate), sort each row by x →
  IDs `P01, P02, …` plus `row` / `col` grid position (used later by the farm map and history).
- Two separate detectors are trained: one for RGB, one for thermal.

### Stage 4 — Cell Segmentation & Numbering

1. Crop each rotated box and apply a **perspective (homography) warp** to get a straight,
   rectangular panel image.
2. Split into a fixed grid — default **6 × 10** (60-cell panel); configurable 6 × 12 (72-cell).
3. Optionally refine grid lines using edge projection profiles (Sobel + peak detection).
4. Number cells as `P07-R2C5` (Panel 7, Row 2, Column 5).
5. Save crops for display in the panel detail page.

> **Design decision:** classification is done at **panel level**; the cell grid is used to
> **localise** the fault (via Grad-CAM) and to compute the **affected-area %** for severity.
> This keeps training data requirements realistic.

### Stage 5 — Feature Extraction

- Backbone: **EfficientNet-B0** (fast) or **ResNet-50** (classic, easy to explain), pretrained on ImageNet.
- Panel crop resized to 224 × 224 → backbone → global average pooling → feature vector
  (1280-d for EfficientNet-B0, 2048-d for ResNet-50).
- Feature vectors are also stored for the open-set check (Section 9).

### Stage 6 — Classification

Fully connected head: `features → Dropout(0.3) → Linear(→256) → ReLU → Linear(→5)` → softmax.

### Stage 7 — Open-set Check → UNKNOWN (Section 9)

### Stage 8 — Grad-CAM Explanation (Section 10)

### Stage 9 — Severity Scoring (Section 11)

### Stage 10 — Priority Ranking & Recommendations (Section 12)

### Stage 11 — Save results to DB, render annotated image, update farm map.

---

## 8. The Three Models

### 8.1 RGB-only model

```
RGB image → Validate → Detect panels (YOLO-RGB) → Warp + cells
          → EfficientNet-B0 (RGB) → Classifier head → Open-set → Grad-CAM → Severity
```

### 8.2 Thermal-only model

```
Thermal image → Validate → Detect panels (YOLO-Thermal) → Warp + cells
              → EfficientNet-B0 (Thermal, 3× replicated channel) → Head → Open-set
              → Grad-CAM → ΔT computation → Severity
```

**ΔT computation:** for each panel, `ΔT = T_max(hottest cell) − T_median(panel)`.
If radiometric temperatures are unavailable, use normalised intensity difference as a proxy
(stated clearly as a limitation).

### 8.3 Fusion model (RGB + Thermal)

As required, both images are processed **separately** up to feature extraction, then fused.

```
 RGB image ─► Validate ─► Detect (YOLO-RGB) ─► Warp/cells ─► RGB backbone ─► f_rgb (1280-d) ─┐
                                                                                              ├─► Fusion ─► Head ─► 5 classes
 Thermal ──► Validate ─► Detect (YOLO-Th) ──► Warp/cells ─► Thermal backbone ─► f_th (1280-d)┘
```

**Panel matching (pairing the two detections):** after detection, the panel grids from both
images are aligned by their normalised row/column positions. Optionally an image-level
homography (ORB / ECC feature alignment on edge maps) is computed first to correct the
different field of view of the two cameras. Panels without a match are classified by the
single available modality and flagged *"single-modality result"*.

**Fusion strategies (implement both, compare in report):**

| Strategy | How | Role |
|---|---|---|
| **Concatenation (baseline)** | `[f_rgb ; f_th]` → 2560-d → MLP head | Simple, reliable baseline |
| **Attention fusion (proposed)** | Learn weights `α_rgb, α_th = softmax(MLP([f_rgb; f_th]))`, fused = `α_rgb·f_rgb + α_th·f_th` | Model learns *which modality to trust per panel*; α values are shown in the UI as extra explainability |

**Grad-CAM for fusion:** computed separately on each branch → two heatmaps
("what the RGB branch saw" vs "what the thermal branch saw").

---

## 9. UNKNOWN Detection (Open-Set Recognition)

UNKNOWN is **not** trained as a class. It is produced when the model is not confident enough
or when the input is unlike anything seen during training.

**Step 1 — Calibrate.** After training, fit **temperature scaling** on the validation set so
softmax confidences reflect true accuracy (report the Expected Calibration Error before/after).

**Step 2 — Two rejection tests** (a panel is UNKNOWN if *either* fails):

| Test | Rule | Catches |
|---|---|---|
| Confidence | `max softmax < τ_conf` (e.g. 0.60) | Ambiguous panels between classes |
| Feature distance | Mahalanobis distance of the feature vector to the nearest class mean `> τ_dist` | Inputs unlike any training data (e.g. a rooftop, a car, a new fault type) |

**Step 3 — Choose thresholds** on the validation set so that 95% of genuine
known-class samples are accepted (TPR95). Evaluate with a held-out set of
"unknown" images (other objects, other fault types) and report **AUROC** and **FPR@95TPR**.

UNKNOWN panels appear **grey** on the farm map and are listed as *"Needs manual inspection"*.

---

## 10. Explainability — Grad-CAM

- Library: `pytorch-grad-cam`.
- Target layer: last convolutional block of the backbone.
- Output: heatmap overlaid on the panel crop (jet colour map, 40% opacity).
- **Cell attribution:** the heatmap is averaged per grid cell → cells with mean activation
  > 0.5 are marked as **affected cells** (e.g. `R2C5, R2C6, R3C5`).
- Shown in the UI and the PDF report as: original crop | heatmap overlay | highlighted cells.
- Grad-CAM++ can be added as a comparison in the report.

---

## 11. Severity Assessment

Severity measures **how bad the fault is**, not how sure the model is.
Confidence is shown separately and is used only to decide UNKNOWN.

### 11.1 Inputs

| Symbol | Meaning | Range |
|---|---|---|
| `w_c` | Class weight (seriousness of the fault type) | 0–1 |
| `A` | Affected area = affected cells / total cells (from Grad-CAM) | 0–1 |
| `T` | Thermal factor = `min(ΔT / 30 °C, 1)` (thermal & fusion only) | 0–1 |

**Class weights (tunable, justified in report):**

| Class | w_c |
|---|---|
| Normal | 0.0 |
| Soiled / Dust | 0.4 |
| Shading / Obstruction | 0.5 |
| Physical Damage | 0.9 |
| Hotspot / Electrical Fault | 1.0 |

### 11.2 Formula

```
RGB-only:          S = 100 × w_c × (0.4 + 0.6·A)
Thermal / Fusion:  S = 100 × w_c × (0.3 + 0.4·A + 0.3·T)
```

The constant term (0.4 / 0.3) ensures that even a small fault of a serious class
is never scored as negligible.

### 11.3 Severity levels

| Score | Level | Map colour |
|---|---|---|
| 0 (Normal) | Healthy | 🟢 Green |
| 1 – 25 | Low | 🟡 Yellow |
| 26 – 50 | Medium | 🟠 Orange |
| 51 – 75 | High | 🔴 Red |
| 76 – 100 | Critical | 🟣 Dark red / purple |
| — | UNKNOWN | ⚪ Grey |

ΔT thresholds are inspired by the thermographic classification approach of
**IEC TS 62446-3** (PV thermography standard); exact values are tuned on the dataset and
documented in the report.

---

## 12. Maintenance Priority List *(Enhancement E2)*

### 12.1 Priority score

```
Priority = Severity
         + 10  if the fault was also present in the previous inspection   (persistent)
         + 15  if severity increased since the previous inspection         (worsening)
         + 5   if ≥ 2 neighbouring panels have the same fault              (spreading / string fault)
```
Capped at 100. UNKNOWN panels are listed in a separate *"Manual inspection required"* section.

### 12.2 Recommended actions

| Class | Severity Low/Medium | Severity High/Critical | Urgency |
|---|---|---|---|
| Soiled / Dust | Schedule routine cleaning | Clean within 48 h | Low → Medium |
| Shading / Obstruction | Remove debris / trim vegetation | Remove obstruction immediately | Medium |
| Physical Damage | Visual inspection, monitor | Isolate and replace panel | High |
| Hotspot / Electrical | Check connectors & bypass diode | Disconnect string, technician visit | Critical |
| UNKNOWN | Manual inspection | Manual inspection | — |

### 12.3 UI

Sortable / filterable table: `Rank · Panel ID · Location (row, col) · Class · Severity · Priority · Trend (↑ ↓ new) · Action · Status`.
Status can be set by the user: *Open → Scheduled → Resolved* (stored in DB).

---

## 13. Colour-Coded Farm Map *(Enhancement E1)*

- Built from the detected panel boxes, drawn as an **SVG overlay** on top of the uploaded image
  (toggle: *image + overlay* / *schematic grid only*).
- Each panel polygon is filled with its severity colour (Section 11.3).
- **Hover:** tooltip with Panel ID, class, confidence, severity.
- **Click:** opens Panel Detail drawer → cell grid with affected cells highlighted,
  Grad-CAM heatmap(s), recommendation, feedback button.
- **Filters:** by class, by severity, show UNKNOWN only.
- **Legend + summary bar:** e.g. *142 panels · 118 Healthy · 12 Low · 7 Medium · 3 High · 1 Critical · 1 Unknown*.
- **Fusion mode:** tab switch between RGB view and thermal view of the same map.
- **Compare mode** (from history): panels coloured by change — *new fault / worsened / improved / unchanged*.

---

## 14. Inspection History & Comparison *(Enhancement E5)*

### 14.1 Data model idea

- A **Farm** is created once (name, location, panel layout rows × cols, panel type 60/72 cell).
- Each upload is an **Inspection** of that farm, with a date and mode (RGB / Thermal / Fusion).
- Panels are identified by their **grid position** (`row`, `col`), which stays stable across
  inspections taken from a similar viewpoint.

### 14.2 Features

- **Timeline view:** all inspections for a farm with health summary chart (stacked bar per date).
- **Compare two inspections:** side-by-side maps + change table
  (*New fault, Worsened, Improved, Resolved, Unchanged*).
- **Panel history:** for one panel, a line chart of severity over time.
- **Trend** values feed into the priority score (Section 12.1).

### 14.3 Limitation (state in report)

Grid-position matching assumes images are captured from a comparable viewpoint.
If the detected layout differs significantly, the system warns *"Layout mismatch — comparison may be inaccurate."*

---

## 15. Human Feedback Loop *(Enhancement E7)*

1. On any panel, the user clicks **"Report wrong prediction"**.
2. User selects the correct class (or *"Not a panel"*) and optionally adds a comment.
3. Feedback is stored with the panel crop, model version, predicted class and confidence.
4. **Admin → Feedback Review page:** approve / reject each correction.
5. Approved corrections can be **exported as a labelled dataset (ZIP: images + CSV)** for retraining.
6. Dashboard shows **feedback statistics**: correction rate per class, most-confused class pairs
   — useful evidence for the *"Results & Discussion"* chapter.

The predicted result is never overwritten; the corrected label is stored alongside it
(full audit trail).

---

## 16. Downloadable Reports *(Enhancement E9)*

### 16.1 PDF report structure

1. **Cover page** — SOLARGUARD logo, farm name, inspection date, mode, inspector name, report ID.
2. **Executive summary** — health score (% healthy panels), counts per class, counts per severity,
   pie + bar chart, top 5 critical panels.
3. **Farm map** — annotated image with colour-coded panels and legend.
4. **Maintenance priority table** — full ranked list with actions.
5. **Panel detail pages** (for every non-healthy panel) — original crop, Grad-CAM overlay(s),
   affected cells, class, confidence, severity, ΔT (if thermal), recommendation.
6. **Comparison section** (if a previous inspection exists) — changes since last inspection.
7. **Methodology & disclaimer** — model versions, thresholds, "AI-assisted, verify on site".

### 16.2 Other exports

| Format | Contents |
|---|---|
| **CSV** | One row per panel: ID, row, col, class, confidence, severity, priority, affected cells, action |
| **JSON** | Full machine-readable result (for integration with other systems) |
| **ZIP** | Annotated image + all heatmaps + PDF + CSV |

Generated with **ReportLab** (or WeasyPrint from an HTML template); charts rendered with Matplotlib.

---

## 17. Datasets & Labelling Plan

| Purpose | Candidate source | Notes |
|---|---|---|
| RGB panel classification | Kaggle solar panel fault image datasets (Clean, Dusty, Bird-drop, Physical/Electrical damage, Snow) | Remap to the 5 classes |
| Thermal classification | *InfraredSolarModules* (Raptor Maps, ~20k thermal module images) | Remap its anomaly classes to the 5 classes |
| Panel detection (RGB & thermal) | Roboflow Universe solar-panel detection datasets; own annotation | Annotate rotated boxes in Roboflow / CVAT |
| **Paired RGB + thermal** | Roboflow Universe, Zenodo, research datasets; drone capture (e.g. DJI Mavic 3T / M30T) | **Highest risk — secure early** |
| Solar / non-solar validator | Solar images above + random images (COCO / ImageNet subset, rooftops, fields) | Binary classifier |
| UNKNOWN evaluation | Non-panel objects + fault types excluded from training | Never used in training |

**Class remapping example:**
`Dusty, Bird-drop → Soiled` · `Physical-damage, Cracked → Physical Damage` ·
`Electrical-damage, Hot-spot, Diode, Cell → Hotspot/Electrical` · `Snow-covered, Shadowing, Vegetation → Shading/Obstruction` · `Clean, No-anomaly → Normal`.

**Split:** 70% train / 15% validation / 15% test, stratified by class.
**Class imbalance:** weighted loss or oversampling; report per-class metrics.
**Augmentation:** flips, rotation ±15°, brightness/contrast (RGB), Gaussian noise, random crop;
for thermal avoid colour jitter that would change temperature meaning.

---

## 18. Training Plan & Evaluation Metrics

| Model | Architecture | Key settings |
|---|---|---|
| Solar validator | MobileNetV3-Small, binary | 10 epochs, Adam 1e-4 |
| Panel detector (×2) | YOLO11n-OBB / YOLO11s-OBB | 100 epochs, imgsz 1024 |
| RGB classifier | EfficientNet-B0 + head | AdamW 3e-4, cosine LR, 30 epochs, early stopping |
| Thermal classifier | EfficientNet-B0 + head | same |
| Fusion (concat) | Two backbones initialised from RGB & thermal models | Freeze backbones 5 epochs, then fine-tune |
| Fusion (attention) | as above + attention module | same |

Training runs on **Google Colab / Kaggle GPU**; inference runs on CPU in the web app.

**Metrics to report**

| Component | Metrics |
|---|---|
| Validator | Accuracy, Precision, Recall |
| Detector | mAP@0.5, mAP@0.5:0.95, Precision, Recall |
| Classifiers | Accuracy, Macro-F1, per-class Precision/Recall, Confusion matrix |
| Open-set | AUROC, FPR@95TPR, ECE before/after calibration |
| System | Average processing time per image, per panel |

**Key experiment table (the heart of your Results chapter):**

| Model | Accuracy | Macro-F1 | F1 Hotspot | F1 Soiled | Inference time |
|---|---|---|---|---|---|
| RGB-only | | | | | |
| Thermal-only | | | | | |
| Fusion – Concat | | | | | |
| Fusion – Attention | | | | | |

Plus an **ablation**: fusion with RGB branch removed vs thermal branch removed.

---

## 19. Database Design

```
users            (id, name, email, password_hash, role[user|admin], created_at)

farms            (id, owner_id→users, name, location, latitude, longitude,
                  panel_type[60|72], layout_rows, layout_cols, created_at)

inspections      (id, farm_id→farms, user_id→users, mode[rgb|thermal|fusion],
                  status[queued|processing|done|failed], progress, error_msg,
                  model_version, captured_at, created_at, completed_at,
                  total_panels, healthy_count, health_score)

images           (id, inspection_id→inspections, modality[rgb|thermal],
                  original_path, processed_path, annotated_path,
                  width, height, exif_json, validation_json)

panels           (id, inspection_id→inspections, panel_code['P07'], grid_row, grid_col,
                  bbox_rgb_json, bbox_thermal_json, crop_rgb_path, crop_thermal_path,
                  predicted_class, confidence, is_unknown, probabilities_json,
                  severity_score, severity_level, delta_t, affected_area,
                  affected_cells_json, gradcam_rgb_path, gradcam_thermal_path,
                  fusion_alpha_rgb, fusion_alpha_thermal,
                  priority_score, trend[new|worse|better|same], recommendation)

maintenance_tasks(id, panel_id→panels, status[open|scheduled|resolved],
                  assigned_to, notes, updated_at)

feedback         (id, panel_id→panels, user_id→users, predicted_class,
                  corrected_class, comment, status[pending|approved|rejected],
                  reviewed_by→users, created_at, reviewed_at)

reports          (id, inspection_id→inspections, format[pdf|csv|json|zip],
                  file_path, created_at)
```

**ER summary:** User 1—N Farm 1—N Inspection 1—N Image; Inspection 1—N Panel;
Panel 1—1 MaintenanceTask; Panel 1—N Feedback; Inspection 1—N Report.

---

## 20. REST API Design

Base URL: `/api/v1` · Auth: JWT Bearer token

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/auth/register` · `/auth/login` | Account & token |
| GET | `/auth/me` | Current user |
| GET / POST | `/farms` | List / create farms |
| GET / PUT / DELETE | `/farms/{id}` | Farm details |
| POST | `/inspections` | Upload image(s) + mode + farm_id → returns `inspection_id` (job queued) |
| GET | `/inspections/{id}/status` | Progress for the progress bar |
| GET | `/inspections/{id}` | Summary + all panel results |
| GET | `/inspections/{id}/map` | Panel polygons + colours for the farm map |
| GET | `/inspections/{id}/priority` | Ranked maintenance list |
| GET | `/panels/{id}` | Panel detail (cells, heatmaps, probabilities) |
| PATCH | `/panels/{id}/task` | Update maintenance status |
| GET | `/farms/{id}/history` | All inspections + summary trend |
| GET | `/farms/{id}/compare?a={insp1}&b={insp2}` | Panel-by-panel change list |
| POST | `/panels/{id}/feedback` | Submit correction |
| GET | `/admin/feedback` · PATCH `/admin/feedback/{id}` | Review corrections |
| GET | `/admin/feedback/export` | ZIP of approved corrections |
| POST | `/inspections/{id}/reports?format=pdf` | Generate report |
| GET | `/reports/{id}/download` | Download file |
| GET | `/models/metrics` | Model info & evaluation metrics (shown on About/Models page) |

---

## 21. Frontend Pages

| Page | Contents |
|---|---|
| **Login / Register** | JWT auth |
| **Dashboard** | Farms list, recent inspections, overall health cards, open critical tasks |
| **Farm Page** | Farm info, inspection timeline, health-trend chart, "New inspection" button |
| **New Inspection** | Mode selector (RGB / Thermal / Fusion), drag-and-drop upload (1 or 2 images), live validation messages, progress bar |
| **Inspection Results** | Summary cards · **Farm Map** · class/severity charts · tabs: Map / Priority List / All Panels |
| **Panel Detail (drawer)** | Crops (RGB/thermal), cell grid with affected cells, Grad-CAM(s), probabilities bar chart, fusion α weights, severity, recommendation, *Report wrong prediction* |
| **Priority List** | Ranked, filterable table with status update |
| **Compare Inspections** | Two maps side by side + change table |
| **Reports** | Generate & download PDF / CSV / JSON / ZIP |
| **Admin – Feedback Review** | Pending corrections, approve/reject, export |
| **Models / About** | Model architectures, metrics, confusion matrices (great for demo) |

---

## 22. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11, JavaScript/TypeScript |
| Deep learning | PyTorch 2.x, torchvision, **timm** (backbones), **Ultralytics** (YOLO11-OBB) |
| Explainability | **pytorch-grad-cam** |
| Image processing | OpenCV, Pillow, NumPy, scikit-image |
| Open-set / metrics | scikit-learn |
| Backend | **FastAPI**, Uvicorn, SQLAlchemy, Alembic, Pydantic, python-jose (JWT), bcrypt (password hashing) |
| Background jobs | FastAPI BackgroundTasks (simple) → Celery + Redis (optional upgrade) |
| Database | SQLite (development) → PostgreSQL (final) |
| Reports | ReportLab, Matplotlib |
| Frontend | **React (Vite)**, Tailwind CSS, React Router, Axios, Recharts, react-dropzone |
| Labelling | Roboflow / CVAT |
| Training | Google Colab / Kaggle Notebooks (GPU) |
| Version control | Git + GitHub |
| Deployment (optional) | Docker Compose |

---

## 23. Folder Structure

```
solarguard/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── models/                 # SQLAlchemy ORM models
│   │   ├── schemas/                # Pydantic schemas
│   │   ├── api/                    # routers: auth, farms, inspections, panels,
│   │   │                           #          feedback, reports, admin
│   │   ├── services/
│   │   │   ├── inspection_service.py   # orchestrates the pipeline as a job
│   │   │   ├── severity.py
│   │   │   ├── priority.py
│   │   │   ├── history.py              # comparison & trends
│   │   │   └── report_service.py       # PDF/CSV/JSON/ZIP
│   │   └── core/security.py        # JWT, hashing
│   ├── storage/                    # uploads, crops, heatmaps, reports (git-ignored)
│   ├── tests/
│   └── requirements.txt
│
├── ml/
│   ├── pipeline/
│   │   ├── validator.py            # Stage 1
│   │   ├── preprocess.py           # Stage 2
│   │   ├── detector.py             # Stage 3  (YOLO wrapper + panel numbering)
│   │   ├── cell_splitter.py        # Stage 4  (homography + grid)
│   │   ├── registration.py         # RGB↔thermal alignment & panel matching
│   │   ├── classifiers.py          # RGB / Thermal / Fusion models
│   │   ├── openset.py              # temperature scaling + Mahalanobis
│   │   ├── explain.py              # Grad-CAM + cell attribution
│   │   ├── thermal.py              # ΔT computation
│   │   └── run_pipeline.py         # end-to-end inference
│   ├── training/
│   │   ├── train_validator.py
│   │   ├── train_detector.py
│   │   ├── train_classifier.py     # --modality rgb|thermal
│   │   ├── train_fusion.py         # --strategy concat|attention
│   │   ├── calibrate_openset.py
│   │   └── evaluate.py             # all metrics + plots for the report
│   ├── notebooks/                  # Colab notebooks
│   ├── configs/                    # YAML configs (classes, thresholds, weights)
│   ├── data/                       # raw/, processed/ (git-ignored)
│   └── weights/                    # trained .pt files (git-ignored)
│
├── frontend/
│   ├── src/
│   │   ├── pages/                  # Dashboard, Farm, NewInspection, Results,
│   │   │                           # Compare, Reports, AdminFeedback, Models
│   │   ├── components/             # FarmMap, PanelDrawer, PriorityTable,
│   │   │                           # UploadBox, ProgressBar, SeverityBadge, Charts
│   │   ├── api/                    # Axios client
│   │   └── context/                # Auth context
│   └── package.json
│
├── docs/                           # this blueprint, diagrams, report drafts
├── docker-compose.yml
└── README.md
```

---

## 24. Non-Functional Requirements

| Category | Requirement |
|---|---|
| Performance | Single image with ~100 panels processed in < 60 s on CPU |
| Usability | Progress feedback for every stage; clear validation error messages |
| Security | Hashed passwords (bcrypt), JWT expiry, users only see their own farms, upload type/size checks, sanitised file names |
| Reliability | Failed jobs marked `failed` with reason; no partial results shown as complete |
| Maintainability | All thresholds/weights in YAML config; model version stored with every result |
| Explainability | Every non-normal prediction has a Grad-CAM and a stated reason |
| Portability | Runs locally via `docker compose up` |

---

## 25. Testing Plan

| Level | What is tested | Tools |
|---|---|---|
| Unit | Validator rules, cell splitting, severity & priority formulas, panel numbering | pytest |
| ML | Model accuracy on test set ≥ target; open-set AUROC; calibration | evaluate.py |
| API | All endpoints, auth, permissions, error cases | pytest + FastAPI TestClient |
| Frontend | Upload flow, map interactions | Manual + React Testing Library |
| Integration | Upload → result → report download end to end | Manual test cases |
| User acceptance | 3–5 users try the app; collect feedback | Questionnaire |

Sample test cases for the report: invalid format, blurry image, non-solar image,
RGB uploaded in thermal mode, mismatched fusion pair, farm with 0 detected panels,
all-healthy farm, out-of-distribution panel → UNKNOWN.

---

## 26. Project Timeline

Assumes ~20 weeks; compress phases if the deadline is earlier.

| Week | Phase | Deliverable |
|---|---|---|
| 1–2 | Research & data collection | Literature survey, datasets downloaded, classes finalised |
| 3–4 | Labelling & preprocessing | Detection labels, remapped classification sets, splits |
| 5–6 | Validator + panel detector | Trained YOLO-OBB (RGB & thermal), validator model |
| 7 | Cell splitter + numbering | Working warp + grid + IDs |
| 8–9 | RGB & thermal classifiers | Trained models, metrics, Grad-CAM |
| 10–11 | Fusion model | Panel matching, concat + attention fusion, comparison table |
| 12 | Open-set + calibration + severity | UNKNOWN working, severity & priority |
| 13–14 | Backend | DB, API, background pipeline job |
| 15–16 | Frontend | All pages, farm map, priority list |
| 17 | History, compare, feedback | E5 + E7 complete |
| 18 | Reports | PDF/CSV/JSON/ZIP export |
| 19 | Testing & tuning | Test results, bug fixes |
| 20 | Documentation & demo | Project report, PPT, demo video |

---

## 27. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| No paired RGB+thermal dataset | Fusion cannot be trained | Search early; capture own data with a dual-camera drone; fall back to a small paired set with clear limitation |
| Class imbalance (few hotspot/damage samples) | Poor recall on important classes | Weighted loss, oversampling, augmentation, report macro-F1 |
| Different datasets per modality use different labels | Inconsistent classes | Fixed remapping table (Section 17) |
| Panels in drone images too small | Poor detection / cell split | Tiled inference (SAHI-style slicing) for large images |
| No radiometric temperature data | ΔT not in °C | Use normalised intensity proxy; state limitation |
| Grad-CAM noisy on small crops | Weak explanation | Use higher-resolution crops; try Grad-CAM++ |
| Slow inference on CPU | Bad demo | Use small models (YOLO11n, EfficientNet-B0); cache results |
| Scope too large for the time | Unfinished project | Build RGB pipeline end-to-end first; enhancements after core works |

---

## 28. Project Report Chapter Mapping

| Chapter | Content from this blueprint |
|---|---|
| 1. Introduction | Sections 1–3 |
| 2. Literature Review | PV fault detection, YOLO, CNNs, multimodal fusion, Grad-CAM, open-set recognition |
| 3. System Analysis & Requirements | Sections 4, 24; feasibility study |
| 4. System Design | Sections 6, 19, 20, 21, 23; DFD, ER, use-case, sequence diagrams |
| 5. Methodology | Sections 5, 7–12, 17, 18 |
| 6. Implementation | Section 22; screenshots of each page |
| 7. Testing | Section 25 |
| 8. Results & Discussion | Model comparison tables, confusion matrices, Grad-CAM examples, feedback stats |
| 9. Conclusion & Future Scope | Section 29 |

**UML diagrams to draw:** Use-case (User, Admin), DFD Level 0/1/2, ER diagram,
Class diagram (pipeline modules), Sequence diagram (upload → report), Activity diagram (pipeline).

---

## 29. Future Scope

- Live drone video inspection and automatic flight-path integration.
- GPS/geo-tagged map (Leaflet) from drone EXIF data.
- Power-loss and revenue-loss estimation per fault.
- Electroluminescence (EL) image support for micro-crack detection.
- Automatic retraining from approved feedback (active learning).
- Mobile app for on-site technicians.
- Segmentation models for pixel-accurate fault area.
