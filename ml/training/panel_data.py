"""Dataset of pipeline panel crops for the single-modality classifiers (kept in its own module so
DataLoader worker processes can import it on Windows)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


class PanelCrops(torch.utils.data.Dataset):
    """Panel crops cut by the pipeline's own panel finder (ml/data/processed/panel_cls), one
    modality. DM-PV hotspots cannot be seen in an RGB photo, so they are left out for RGB
    (the same rule as for the DM-PV windows in rgb_cls)."""

    def __init__(self, split: str, modality: str, classes: list[str], transform, cap: int | None = None):
        rng, self.transform, self.samples = np.random.default_rng(0), transform, []
        for ci, c in enumerate(classes):
            if modality == "rgb" and c == "hotspot":
                continue
            files = sorted((ROOT / "ml" / "data" / "processed" / "panel_cls" / split / c).glob(f"*_{modality}.jpg"))
            if cap and len(files) > cap:
                files = [files[i] for i in sorted(rng.choice(len(files), cap, replace=False))]
            self.samples += [(f, ci) for f in files]
        self.targets = [y for _, y in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), y


class FolderCrops(torch.utils.data.Dataset):
    """Extra crops in <root>/<split>/<class>/*.jpg (only some classes need to be present),
    e.g. ml/data/processed/thermal_extra_cls (build_thermal_extra.py)."""

    def __init__(self, root: Path, split: str, classes: list[str], transform):
        self.transform, self.samples = transform, []
        for ci, c in enumerate(classes):
            folder = Path(root) / split / c
            if folder.is_dir():
                self.samples += [(f, ci) for f in sorted(folder.glob("*.jpg"))]
        self.targets = [y for _, y in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(path).convert("RGB")), y
