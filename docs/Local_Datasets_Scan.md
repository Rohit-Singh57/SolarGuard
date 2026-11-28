# Scan of local datasets: `E:\v3` and `D:\Version 1` (12 Nov 2026)

Read-only scan. Nothing was copied, moved or changed. Counts are label boxes for detection
sets and images for classification sets.

## Verdict per dataset

### ⭐ High value

| Dataset (E:\v3) | What it is | Counts | Licence | Helps with |
|---|---|---|---|---|
| **DM-PV-dataset** | **Paired** drone RGB (`images_vis`) + thermal (`images_ir`) scenes, 1280×1024, YOLO defect boxes valid for both | 2,375 pairs · Single Hotspot 2,365 · Large-area Hotspot 1,514 · Diode Short Circuit 88 · **Bird Droppings 4,069** · **Weed Occlusion 2,680** · Sunlight Reflection 280 · 523 frames with no boxes | ⚠️ **None found** (GitHub Lanpangzihzn/DM-PV-dataset, paper MDPI *Remote Sensing* 18(15):2607) | **Fusion model**: the only real paired data. Also **thermal soiled** (4,069 vs 204 today) and thermal/RGB shading |
| **DJI123** (Roboflow liam-btmjc/dji123-pholl) | Drone thermal scenes | **crack 696** · **shelter 2,000** · hotspot 8,399 · diode 1,087 · PID 580 | CC BY 4.0 | **Thermal physical_damage** (937 → ~1,600) and thermal shading |
| **PV-HSD-2025** | **Radiometric** 16-bit R-JPEG thermal (real °C per pixel), 512×640, plus pretrained YOLOv8/RT-DETR weights | 4,025 images · 25,181 hot_spot boxes | Apache-2.0 | **ΔT severity**: lets the severity formula use real temperatures; also a strong thermal hotspot detector |

### ✅ Useful (smaller)

| Dataset | What it is | Counts | Licence | Helps with |
|---|---|---|---|---|
| **IR.v1i.folder** (wilson-8r32c/ir-lnd2c) | Thermal close-up classification, 224×224 | 100 each: **Soiling**, **Vegetation_Shading**, **Normal**, Hotspot, Single_Hot_Cell, Multi_Hot_Cells, Open_Circuited_Module, Disconnected_Substrings | CC BY 4.0 | +100 thermal soiled, +100 shading, +100 normal, in a new camera style |
| **PV Soiling** (figshare) | RGB Clean/Dirty crops (color + grayscale copies) | 1,366 files (≈614 colour labelled) | per figshare record | Extra RGB soiled/normal from a different source |
| **Thermal Defects** (solveview) | Drone thermal | Hotspot 11,673 · PID 4,287 | CC BY 4.0 | More hotspot (already capped at 6,000) |
| **electrical fault.v3i** | Thermal | 8 electrical fault codes, 4,187 boxes | Roboflow | More hotspot (not needed) |

### ❌ Not useful / duplicates

| Dataset | Why |
|---|---|
| Dataset of UAV-Acquired Thermal and Visible Images | 5,000 images are augmented copies of only **50** samples, and there are **no label files** |
| Solar_panel_defect.v1i (69,112 "solar_panel" boxes) | Thermal, but the boxes mark strips or substrings, not whole panels, so it is not a clean panel detector. Needs review before any use |
| Faulty_solar_panel (885), solar panel4 (1,738), Solar_Panel.v2i (14,969) | Same Kaggle-origin images already in the RGB set via Roboflow (the dedupe step would remove most) |
| Solar Panel defect detection.v2i | Mostly empty labels (591 of 1,012) |
| infraredsolarmodules | Same as the copy already downloaded |
| Thermal Anomalies.v1i | 22 fine-grained severity codes, only 1,188 images; overlaps hotspot |
| SOLARGUARD, SOLARGUARD_RGB/THERMAL_INSPECTION | Earlier project code and outputs, not datasets |

## `D:\Version 1` (earlier project)

Its `data/raw` holds copies of datasets already covered above. **By decision of 12 Nov 2026,
nothing from this earlier project (code, methods, models, results or reports) is used in SOLARGUARD.**
Only raw data from `E:\v3` is used, and it is processed with this project's own pipeline.

## How DM-PV maps to the 5 SOLARGUARD classes

| DM-PV class | SOLARGUARD class | Note |
|---|---|---|
| Single Hotspot, Large-area Hotspot, Diode Short Circuit | hotspot | Visible in thermal, mostly invisible in RGB, which is the point of fusion |
| Bird Droppings | soiled | Visible in both |
| Weed Occlusion | shading | Visible in both |
| Sunlight Reflection | (drop) | A glare artefact, not a panel fault |
| — | normal | No explicit label. The 523 empty frames are not guaranteed fault-free |
| — | physical_damage | Not present in paired data |

So paired data covers **3 of the 5 classes**. Normal paired crops would need care, e.g. panel areas
far from any box in fully annotated frames, checked by eye.

## Open issues before using DM-PV

1. **Licence.** No dataset licence was found. Email the authors for written permission for
   academic use (template can be added to Paired_Data_Requests.md). Until then, use it for
   research and evaluation only and say so in the report.
2. **Tiny boxes.** Bird droppings and hotspots are often around 20 px in a 1280 px frame. Crops need a
   fixed context window (e.g. a whole-module-sized crop), not just box + 15%.
3. **Alignment.** The RGB and thermal crops of one defect are taken from the same box in both
   images. How well they line up must be checked by this project's own visual inspection of samples.
