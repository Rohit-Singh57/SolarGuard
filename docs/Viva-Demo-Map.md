# SOLARGUARD – what to open in front of the panel

Open the project folder `D:\Capstone Project` in VS Code. Use Ctrl+G to jump to a line.

---

## 1. Model training code (`ml/training/`)

| What to show | File : line | What to say |
|---|---|---|
| Classifier training (EfficientNet-B0, RGB and thermal) | `ml/training/train_classifier.py` | "This trains the panel classifier." |
| – data augmentation | `train_classifier.py:41` `make_transforms` | flips, rotation, colour jitter so the model sees varied images |
| – class weights + loss | `train_classifier.py:196-200` | cross-entropy with square-root class weights and label smoothing 0.05 |
| – optimizer + LR schedule | `train_classifier.py:201-203` | AdamW, lr 3e-4, OneCycle schedule |
| – training loop | `train_classifier.py:207-241` | forward → loss → `backward()` (line 223) → keep the best epoch by validation macro-F1 → `torch.save` best.pt (line 238) |
| Detector training (YOLO11s) | `ml/training/train_detector.py:26-41` | one config per detector (RGB arrays, thermal, panel, tilted OBB) |
| – the actual train call | `train_detector.py:68-75` | `model.train(data=..., epochs=..., patience=...)` from Ultralytics |
| Fusion training (attention gate) | `ml/training/train_fusion.py:117` | loads the trained RGB + thermal classifiers, trains the gate |
| – lower LR for backbones | `train_fusion.py:187-190` | backbones lr/10, fusion layers full lr |
| – loop + early stopping | `train_fusion.py:201-235` | stops if no improvement for `patience` epochs |
| UNKNOWN check calibration | `ml/training/calibrate_openset.py:52` | fits temperature T and class centres after training |

**Where the trained models are saved:** `ml/weights/` (about 3.1 GB) – e.g. `rgb_cls_panel/best.pt`,
`thermal_cls_panel3/best.pt`, `fusion_attention_panel/best.pt`, `det_panel_obb/best.pt`.
Each folder also has `history.json` (loss / accuracy per epoch) to show the training curve.

---

## 2. Formulas and where they are in the code

| Formula | File : line | Formula in words |
|---|---|---|
| **Severity score** | `ml/pipeline/severity.py:22` | RGB: `S = 100 × w × (0.4 + 0.6·A)`  Thermal/fusion: `S = 100 × w × (0.3 + 0.4·A + 0.3·T)` |
| – the numbers (weights) | `ml/configs/pipeline.yaml:75-93` | w: normal 0, soiled 0.4, shading 0.5, damage 0.9, hotspot 1.0; level limits |
| **Priority – spreading** | `ml/pipeline/severity.py:50-61` | `+5` if ≥ 2 neighbouring panels have the same fault, capped at 100 |
| **Priority – persistent / worse** | `backend/app/services/inspection_runner.py:62-65` | `+10` if the fault was there last time, `+15` more if it got worse |
| – bonus values | `ml/configs/pipeline.yaml:94-98` | persistent 10, worsening 15, spreading 5 |
| **Temperature scaling** (calibrated confidence) | `ml/pipeline/openset.py:22` and `:39` | `p = softmax(logits / T)`; T chosen to minimise validation loss |
| **Mahalanobis distance** (UNKNOWN) | `ml/pipeline/openset.py:58-73` | `d = √((f − μ)ᵀ Σ⁻¹ (f − μ))` to the nearest class centre |
| **UNKNOWN rule** | `ml/pipeline/openset.py:75-81` | UNKNOWN if confidence < threshold **or** distance > threshold |
| **Attention fusion** | `ml/pipeline/fusion_model.py:47-58` | `α = softmax(gate([f_rgb, f_th]))`, `fused = α_rgb·f_rgb + α_th·f_th` |
| **Grad-CAM** | `ml/pipeline/classifiers.py:151` | `CAM = ReLU( Σ_k mean(grad_k) × activation_k )` |
| **Affected area A** | `ml/pipeline/explain.py:41` | share of the 6 × 10 cells whose Grad-CAM value is above the threshold |
| **Class weights** (training) | `ml/training/train_classifier.py:197-198` | `w_c = √( N / (K × n_c) )` |
| **Blur check** | `ml/pipeline/validator.py:52-57` | variance of the Laplacian; low = blurry image, rejected |
| **RGB vs thermal check** | `ml/pipeline/validator.py:26-35` | palette score: thermal images map one brightness to one colour |

---

## 3. Where the data is stored

There are **two** places:

### a) PostgreSQL database – the results (text and numbers)
- Database name **`solarguard`** on `localhost:5432` (PostgreSQL 18).
- Connection setup: `backend/app/database.py` (SQLAlchemy engine); the URL is read from `.env` via `backend/app/config.py:15`.
- Tables are defined as Python classes in `backend/app/models/`:
  `users`, `farms`, `inspections`, `images`, `panels`, `maintenance_tasks`, `feedback`, `reports`.
  Example – `backend/app/models/panel.py:11` (class, confidence, severity, affected cells…).
- Tables were created by migrations: `backend/alembic/versions/8cc391620cc9_initial_schema.py`.
- The actual database files on disk: `C:\Program Files\PostgreSQL\18\data\base\`
  (managed by PostgreSQL – show it, don't open the files).

**To show it live:** open pgAdmin → Servers → PostgreSQL 18 → Databases → `solarguard` → Schemas →
public → Tables → right-click `panels` → View/Edit Data → First 100 Rows.

### b) File storage – the images
- Folder: `backend/storage/inspections/<id>_<random>/` (set in `backend/app/config.py:20`).
  - `input/` – the uploaded RGB / thermal images (saved in `backend/app/api/inspections.py:74-80`)
  - `crops/` – one image per detected panel
  - `gradcam/` – the heatmap images
- The database stores only the **path** to each image (e.g. `crop_rgb_path` in `panels`), not the image itself.
- The browser gets the images through `/files/...` (`backend/app/main.py:29`).

**One-line answer:** "Results go into PostgreSQL tables; images go into the `backend/storage` folder,
and the table keeps the file path."
