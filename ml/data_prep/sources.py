"""Registry of every dataset used to build the SOLARGUARD training sets.

See docs/Datasets.md for licences, counts and why each source was chosen.
Roboflow versions were picked to be un-augmented where one exists; for augmented
versions the merge step keeps one image per original (Roboflow ".rf." stem).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ml" / "data" / "raw"
PROCESSED = ROOT / "ml" / "data" / "processed"

# --- Roboflow Universe (all CC BY 4.0) ------------------------------------------------
# kind: "cls" = folder-per-class export, "det" = YOLO boxes, "seg" = YOLO polygons
ROBOFLOW = [
    # Thermal
    dict(key="rf_infrared_pv", workspace="qqqqqq-ssxgw", project="infrared-photovoltaic",
         version=1, fmt="yolov8", kind="det", modality="thermal", role="classification"),
    dict(key="rf_edivision", workspace="edivision", project="edivision-v1-0",
         version=3, fmt="yolov8", kind="det", modality="thermal", role="classification"),
    dict(key="rf_tva_cls", workspace="tva-ao9bm", project="v2-panel-fault-classification",
         version=2, fmt="folder", kind="cls", modality="thermal", role="classification"),
    dict(key="rf_tunghai", workspace="tunghai-university-cqfqx", project="drone-du48e",
         version=7, fmt="yolov8", kind="det", modality="thermal", role="classification"),
    # RGB
    dict(key="rf_turki_cls", workspace="turki-aljutaili", project="solar-panel-classification-ndfur",
         version=2, fmt="folder", kind="cls", modality="rgb", role="classification"),
    # "*_generated*" folders are rotated/grayscale copies of the same photos, spread across
    # train/valid/test by the uploader -> would leak into the test set, so they are excluded.
    dict(key="rf_superfly_cls", workspace="superfly",
         project="classify-and-conditionally-detect-single-label-classification-o34oi",
         version=2, fmt="folder", kind="cls", modality="rgb", role="classification",
         exclude=r"generated|^new$"),
    dict(key="rf_hana_cls", workspace="hana-xtn2p", project="6-classes-solar-panel-jkmjj",
         version=1, fmt="folder", kind="cls", modality="rgb", role="classification"),
    dict(key="rf_exploreml", workspace="exploreml", project="faulty-solar-pannel",
         version=3, fmt="yolov8", kind="det", modality="rgb", role="classification"),
    # Added to strengthen RGB "hotspot" (visible electrical damage / burn marks)
    dict(key="rf_divya", workspace="divya-projects", project="solar-final-04-08-llgjx",
         version=5, fmt="yolov8", kind="det", modality="rgb", role="classification"),
    dict(key="rf_solar_new", workspace="workspace1-gkeyz", project="solar-panel-new",
         version=1, fmt="yolov8", kind="det", modality="rgb", role="classification"),
    dict(key="rf_vicky", workspace="vicky-gddwn", project="surface-defect-detetction",
         version=8, fmt="yolov8", kind="det", modality="rgb", role="classification"),
    dict(key="rf_esg", workspace="project-isgig", project="esg_project2",
         version=2, fmt="yolov8", kind="det", modality="rgb", role="classification"),
    dict(key="rf_foia_panels", workspace="foia-lzkoo", project="photovoltaic-0enc4",
         version=13, fmt="yolov8", kind="seg", modality="rgb", role="detection"),
    # Added 18 Nov 2026: single panels from many viewpoints (ground, rooftop, close-up), so the
    # RGB detector works beyond top-down drone views. Checked by eye before use (build_det_datasets).
    dict(key="rf_solarseg", workspace="solar-qn4xn", project="solarseg-cz0zc",
         version=1, fmt="yolov8", kind="seg", modality="rgb", role="detection"),
    dict(key="rf_guangfu", workspace="11111-80zcy", project="guangfu-eg5m7",
         version=1, fmt="yolov8", kind="det", modality="rgb", role="detection"),
    # Added 19 Nov 2026: thermal photos with EVERY panel labelled (drone and close-up, colour
    # palettes), for a thermal panel detector that works beyond the 250 Zenodo drone images.
    dict(key="rf_th_panel", workspace="yoo-hwaseung-ohjz1", project="panel-fyllb",
         version=2, fmt="yolov8", kind="seg", modality="thermal", role="detection"),
    dict(key="rf_th_closeup", workspace="neelakshtayal-gmail-com", project="thermal-panel-detection",
         version=1, fmt="yolov8", kind="det", modality="thermal", role="detection"),
    dict(key="rf_ubmk", workspace="samir-xyali", project="ubmksolar2026",
         version=2, fmt="yolov8", kind="seg", modality="rgb", role="detection"),
    # Added 21 Nov 2026: oblique rooftop / close-up photos with a TILTED four-corner outline per
    # panel (checked by eye on Universe), for the tilted-box panel detector (build_panel_obb.py).
    dict(key="rf_panel_poly", workspace="kharrats-workspace", project="solar-panels-segmentation-ndfoy",
         version=4, fmt="yolov8", kind="seg", modality="rgb", role="detection"),
]

# --- Other sources (already downloaded by hand / curl) ---------------------------------
LOCAL = {
    "infrared_solar_modules": RAW / "infrared_solar_modules" / "InfraredSolarModules",
    "pvmd": RAW / "pvmd" / "PVMD dataset",
    "zenodo_thermal_detection": RAW / "zenodo_thermal_detection"
    / "Thermal PV Panel Detection Dataset for UAV Inspection",
    # Copied from the user's E:\v3 collection on 12 Nov 2026 (see docs/Local_Datasets_Scan.md)
    "dm_pv": RAW / "local" / "dm_pv",  # paired RGB + thermal scenes (licence not stated)
    "dji123": RAW / "local" / "dji123",  # thermal YOLO, Roboflow liam-btmjc/dji123-pholl, CC BY 4.0
    "ir_v1i": RAW / "local" / "ir_v1i",  # thermal folders, Roboflow wilson-8r32c/ir-lnd2c, CC BY 4.0
    "pv_hsd_2025": RAW / "local" / "pv_hsd_2025",  # radiometric thermal R-JPEG, Apache-2.0
}


def rf_dir(entry: dict) -> Path:
    return RAW / "roboflow" / entry["key"]
