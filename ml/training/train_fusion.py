"""Train the RGB + thermal fusion classifier (missing-modality training).

Training samples per epoch:
    paired   every DM-PV pair (hotspot, soiled, shading, derived normal); with probability
             --drop one of the two images is hidden, so the model also works with one modality
    rgb      --singles images drawn from rgb_cls/train      (thermal marked missing)
    thermal  --singles images drawn from thermal_cls/train  (RGB marked missing)
The single-modality samples are how the model learns physical_damage, which has no paired data.

The best epoch is chosen on validation macro-F1 over paired val + a fixed sample of both
single-modality val sets. Test data is not touched here (see evaluate_fusion.py).

Outputs in ml/weights/fusion_<fusion>/: best.pt, history.json

Run from the project root:
    .venv\\Scripts\\python -m ml.training.train_fusion --fusion attention
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.pipeline.fusion_model import FusionNet

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml" / "data" / "processed"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASSES = ["hotspot", "normal", "physical_damage", "shading", "soiled"]   # same order as the single models
EXT = {".jpg", ".jpeg", ".png"}


def list_pairs(split: str, root: str = "fusion_cls") -> list[tuple[Path, Path, int]]:
    out = []
    for ci, c in enumerate(CLASSES):
        for r in sorted((DATA / root / split / c).glob("*_rgb.jpg")):
            out.append((r, r.with_name(r.name.replace("_rgb.jpg", "_thermal.jpg")), ci))
    return out


def list_single(modality: str, split: str) -> list[tuple[Path, int]]:
    return [(p, ci) for ci, c in enumerate(CLASSES)
            for p in sorted((DATA / f"{modality}_cls" / split / c).iterdir()) if p.suffix.lower() in EXT]


class FusionData(Dataset):
    """Items: (rgb path | None, thermal path | None, label). The same flip / rotation / crop is
    applied to both images of a pair so they stay aligned."""

    def __init__(self, items, size: int, train: bool, drop: float = 0.0):
        self.items, self.size, self.train, self.drop = items, size, train, drop
        self.jit_rgb = transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)
        self.jit_th = transforms.ColorJitter(brightness=0.2, contrast=0.2)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rp, tp, y = self.items[i]
        if self.train and rp is not None and tp is not None and random.random() < self.drop:
            if random.random() < 0.5:
                rp = None
            else:
                tp = None
        big = int(self.size * 1.1) if self.train else self.size
        if self.train:
            flip_h, flip_v = random.random() < 0.5, random.random() < 0.5
            angle = random.uniform(-10, 10)
            ox, oy = random.randint(0, big - self.size), random.randint(0, big - self.size)
        out = []
        for path, jit in ((rp, self.jit_rgb), (tp, self.jit_th)):
            if path is None:
                out.append(torch.zeros(3, self.size, self.size))
                continue
            im = TF.resize(Image.open(path).convert("RGB"), [big, big])
            if self.train:
                im = TF.hflip(im) if flip_h else im
                im = TF.vflip(im) if flip_v else im
                im = TF.crop(TF.rotate(im, angle), oy, ox, self.size, self.size)
                im = jit(im)
            out.append(TF.normalize(TF.to_tensor(im), MEAN, STD))
        return out[0], out[1], rp is not None, tp is not None, y


def to_dev(batch, device):
    r, t, hr, ht, y = batch
    return (r.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last),
            t.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last),
            hr.to(device), ht.to(device), y.to(device))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        r, t, hr, ht, y = to_dev(batch, device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits, _ = model(r, t, hr, ht)
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float((y == p).mean()), float(f1_score(y, p, average="macro", labels=list(range(len(CLASSES)))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion", choices=["attention", "concat"], default="attention")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3, help="fusion layers; backbones use lr/10")
    ap.add_argument("--singles", type=int, default=4000, help="single-modality images per modality per epoch")
    ap.add_argument("--drop", type=float, default=0.3, help="chance of hiding one image of a pair")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs", nargs="+", default=["fusion_cls"],
                    help="paired sets under ml/data/processed (fusion_cls = defect windows, panel_cls = pipeline panel crops)")
    ap.add_argument("--init", help="start from this fusion checkpoint instead of the single-modality classifiers")
    ap.add_argument("--name", help="output folder name under ml/weights (default fusion_<fusion>)")
    ap.add_argument("--val-cap", type=int, default=1500, help="max validation pairs per class and paired set")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "ml" / "weights" / ((args.name or f"fusion_{args.fusion}") + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    pairs = [x for root in args.pairs for x in list_pairs("train", root)]
    singles = {m: list_single(m, "train") for m in ("rgb", "thermal")}
    val_items = []
    for root in args.pairs:       # cap per class so a set that is mostly "normal" does not slow every epoch
        v = list_pairs("val", root)
        for ci in range(len(CLASSES)):
            c = [x for x in v if x[2] == ci]
            val_items += rng.sample(c, args.val_cap) if len(c) > args.val_cap else c
    for m in ("rgb", "thermal"):
        v = list_single(m, "val")
        rng.shuffle(v)
        val_items += [((p, None, y) if m == "rgb" else (None, p, y)) for p, y in v[:1000]]
    if args.smoke:
        pairs, val_items, args.singles, args.epochs = rng.sample(pairs, 200), rng.sample(val_items, 200), 100, 1

    def epoch_items():
        items = list(pairs)
        items += [(p, None, y) for p, y in rng.sample(singles["rgb"], args.singles)]
        items += [(None, p, y) for p, y in rng.sample(singles["thermal"], args.singles)]
        return items

    steps = (len(pairs) + 2 * args.singles) // args.batch_size
    val_loader = DataLoader(FusionData(val_items, args.img_size, False), batch_size=64, num_workers=args.workers)
    print(f"device={device} | fusion={args.fusion} | pairs={len(pairs)} | singles/epoch=2x{args.singles} | "
          f"val={len(val_items)}", flush=True)

    model = FusionNet(len(CLASSES), fusion=args.fusion)
    states = {}
    for m in ("rgb", "thermal"):
        ck = torch.load(ROOT / "ml" / "weights" / f"{m}_cls" / "best.pt", map_location="cpu", weights_only=True)
        assert ck["classes"] == CLASSES
        states[m] = ck["state_dict"]
    model.load_branches(states["rgb"], states["thermal"])
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        assert ck["classes"] == CLASSES and ck["fusion"] == args.fusion
        model.load_state_dict(ck["state_dict"])
    model = model.to(device).to(memory_format=torch.channels_last)

    backbone = list(model.rgb.parameters()) + list(model.thermal.parameters())
    ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr / 10}, {"params": heads, "lr": args.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 10, args.lr], epochs=args.epochs,
                                                steps_per_epoch=steps, pct_start=0.15)
    # Square-root inverse-frequency class weights over the average epoch composition.
    n = np.bincount([y for *_, y in pairs], minlength=len(CLASSES)).astype(np.float64)
    for m in ("rgb", "thermal"):
        n += np.bincount([y for _, y in singles[m]], minlength=len(CLASSES)) * args.singles / len(singles[m])
    w = np.sqrt(n.sum() / (len(CLASSES) * n))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=device),
                                    label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_f1, best_epoch, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(FusionData(epoch_items(), args.img_size, True, args.drop), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for batch in loader:
            r, t, hr, ht, y = to_dev(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits, _ = model(r, t, hr, ht)
                loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        acc, f1 = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen, "val_acc": acc,
               "val_macro_f1": f1, "minutes": (time.time() - t0) / 60}
        history.append(row)
        flag = ""
        if f1 > best_f1:
            best_f1, best_epoch, flag = f1, epoch, "  <- best"
            torch.save({"state_dict": model.state_dict(), "fusion": args.fusion, "classes": CLASSES,
                        "img_size": args.img_size, "mean": MEAN, "std": STD, "epoch": epoch,
                        "val_macro_f1": f1, "pairs": args.pairs}, out_dir / "best.pt")
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
              f"val acc {acc:.3f} macroF1 {f1:.3f}  [{row['minutes']:.1f} min]{flag}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if epoch - best_epoch >= args.patience:
            print(f"early stop: no validation improvement for {args.patience} epochs")
            break
    print(f"best epoch {best_epoch}  val macro-F1 {best_f1:.4f}  saved -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
