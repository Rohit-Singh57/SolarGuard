# Labelling rooftop photos for the tilted panel detector

**Why:** close, steep rooftop photos (panels filling the frame, seen at a sharp angle) are
missing from every public dataset checked (Data_Pipeline.md section 16, Datasets.md). The
tilted detector (`det_panel_obb`) therefore cannot outline their panels, and the app falls
back to upright boxes that overlap. About 50-80 hand-checked photos of this kind should
teach it.

The app drafts every outline first; you only correct the drafts.

## 1. Collect photos

- **Kind:** rooftop or ground-mounted panels photographed close and at an angle, such as from a
  ladder, a neighbouring roof or a low drone. Vary the roofs, panel types (black half-cut,
  blue polycrystalline), light and angle. Top-down drone views are not needed (already covered).
- **Rights:** use only photos you took, or photos you have written permission to use. No stock
  photos and no photos with watermarks or company logos. Note where each photo came from.
- **How many:** 50-80. More is better; 20 already gives a first measurable result.
- Put them in `ml/data/raw/own_rooftop/photos/`. It already holds 11 of your own uploads (close
  or angled views). Remove any you do not want to use. #68 was left out (company watermark).

## 2. Make the drafts

```powershell
.venv\Scripts\python -m ml.data_prep.prelabel_rooftop
```

This writes `ml/data/raw/own_rooftop/drafts/`:

| Item | What it is |
|---|---|
| `images/` | The photos turned upright. **Upload these**, not the originals, so the drafts line up. |
| `labels/` and `data.yaml` | Drafts as YOLOv8 segmentation |
| `coco.json` | The same drafts as COCO |
| `preview/contact_sheet.jpg` | Every photo with its drafts drawn |

## 3. Correct the drafts in a labelling tool

Both tools below are free. Use one project with a single class, `panel`, of type
instance segmentation (polygons).

**Roboflow** (app.roboflow.com):
1. Create an Instance Segmentation project.
2. Upload the whole `drafts` folder (`images`, `labels`, `data.yaml`). Roboflow reads the drafts
   as polygons.
3. Correct every image, then generate a version with **no augmentation** and **no resize**.
4. Export it as **YOLOv8** (segmentation).

**CVAT** (app.cvat.ai or a local install):
1. Create a task with label `panel` and add the images from `drafts/images`.
2. Choose Actions, then Upload annotations, format **COCO 1.0**, file `drafts/coco.json`.
3. After correcting, export the task as **Ultralytics YOLO Segmentation 1.0**, with images.

**Rules for each outline:**
- **One polygon per panel**, four corners on the outer edge of the panel's frame. Follow the
  perspective: the corners do not have to form a rectangle.
- **Never one outline over a row or two panels.** Split it.
- **Panels cut by the photo border:** outline the visible part, with corners on the border.
- **Skip** panels hidden by more than about two thirds, or smaller than about 20 pixels.
- **Delete** drafts on things that are not panels: windows, skylights, roof tiles.
- **Add** panels the draft missed.
- Exact pixel precision is not needed, but stay on the frame edge, not on the cell area or
  the gap.

## 4. Add them to training and retrain

1. Unzip the export anywhere under `ml/data/raw/own_rooftop/labelled/`.
2. Run:

```powershell
.venv\Scripts\python -m ml.data_prep.add_rooftop_labels
```

```powershell
.venv\Scripts\python -m ml.training.train_detector --modality panel_obb
```

```powershell
.venv\Scripts\python -m ml.training.compare_panel_detectors
```

**What these do:**
- **`add_rooftop_labels`:** splits by photo: 30% test (never trained on), 15% val and 55% train.
  Train photos are written three times, because there are few of them. The files are named
  `rooftop_*`. It rebuilds the training lists; without new labels the rebuilt lists equal the
  current ones exactly (checked). Re-run it whenever more photos are labelled; earlier
  `rooftop_*` files are replaced.
- **`train_detector`:** takes about 1-2 hours on this machine.
- **`compare_panel_detectors`:** now also reports a **rooftop** row (F1 on the held-out rooftop
  photos).

**When to switch:** the new detector replaces `det_panel_obb/best.pt` only if two things hold:
- The rooftop row improves clearly.
- The other sources (dmpv, guangfu, panelpoly, solarseg) do not get worse.

Keep the old weights as `det_panel_obb_before_rooftop` so the change can be undone. With the
tilted model better on such photos, `detection.panel_tilted_min_rel_conf` (0.6) can then be
re-checked.
