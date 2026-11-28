"""Train a 5-class SOLARGUARD classifier (RGB or thermal) and evaluate it on the test split.

Data  : ml/data/processed/<modality>_cls/{train,val,test}/<class>/*.jpg
Model : ImageNet-pretrained backbone from timm (default EfficientNet-B0), fully fine-tuned
Loss  : cross-entropy with square-root class weights (helps the small classes) + label smoothing
Select: best validation macro-F1 (early stopping); the test split is used once, at the end

Outputs in ml/weights/<modality>_cls/:
    best.pt                 weights + class names + preprocessing info
    history.json            per-epoch loss / accuracy / macro-F1
    test_metrics.json       accuracy, macro-F1, per-class precision/recall/F1, confusion matrix
    confusion_matrix.png

Run from the project root:
    .venv\\Scripts\\python -m ml.training.train_classifier --modality rgb
    .venv\\Scripts\\python -m ml.training.train_classifier --modality thermal
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from ml.training.panel_data import FolderCrops, PanelCrops

ROOT = Path(__file__).resolve().parents[2]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_transforms(modality: str, size: int):
    # Thermal crops are grayscale (loaded as 3 equal channels); only brightness/contrast vary.
    jitter = (transforms.ColorJitter(0.2, 0.2, 0.2, 0.02) if modality == "rgb"
              else transforms.ColorJitter(brightness=0.2, contrast=0.2))
    train = transforms.Compose([
        transforms.Resize((int(size * 1.1), int(size * 1.1))),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        jitter,
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evalt = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evalt


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last), y.to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out = model(x)
        if criterion is not None:
            loss_sum += criterion(out.float(), y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(out.argmax(1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"loss": loss_sum / max(n, 1), "acc": float((y == p).mean()),
            "macro_f1": float(f1_score(y, p, average="macro"))}, y, p


def save_confusion_png(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["rgb", "thermal"], required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the code works")
    ap.add_argument("--outliers", action="store_true",
                    help="outlier exposure: also train on non-panel crops (ml/data/processed/outliers), "
                         "pushing the model to give them no confident class")
    ap.add_argument("--oe-weight", type=float, default=0.5)
    ap.add_argument("--oe-batch", type=int, default=16)
    ap.add_argument("--panels", action="store_true",
                    help="also train / validate on pipeline panel crops (ml/data/processed/panel_cls)")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="also train / validate on crops in these folders (<split>/<class>/*.jpg); "
                         "their test splits are scored separately")
    ap.add_argument("--init", help="start from this classifier checkpoint instead of ImageNet weights")
    ap.add_argument("--name", help="output folder under ml/weights (default <modality>_cls)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "ml" / "data" / "processed" / f"{args.modality}_cls"
    out_dir = ROOT / "ml" / "weights" / ((args.name or f"{args.modality}_cls") + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    t_train, t_eval = make_transforms(args.modality, args.img_size)
    ds = {"train": datasets.ImageFolder(data_dir / "train", t_train),
          "val": datasets.ImageFolder(data_dir / "val", t_eval),
          "test": datasets.ImageFolder(data_dir / "test", t_eval)}
    classes = ds["train"].classes
    assert ds["val"].classes == classes and ds["test"].classes == classes, "class folders differ between splits"
    counts = Counter(ds["train"].targets)
    if args.panels:   # the test split stays as it is, so test numbers remain comparable with earlier runs
        extra = {"train": PanelCrops("train", args.modality, classes, t_train),
                 "val": PanelCrops("val", args.modality, classes, t_eval, cap=1500)}
        counts.update(extra["train"].targets)
        print(f"panel crops: +{len(extra['train'])} train, +{len(extra['val'])} val")
        for k, v in extra.items():
            ds[k] = torch.utils.data.ConcatDataset([ds[k], v])
    extra_tests = {}
    for folder in args.extra:
        root = ROOT / folder
        more = {"train": FolderCrops(root, "train", classes, t_train), "val": FolderCrops(root, "val", classes, t_eval)}
        extra_tests[folder] = FolderCrops(root, "test", classes, t_eval)
        counts.update(more["train"].targets)
        print(f"extra crops ({folder}): +{len(more['train'])} train, +{len(more['val'])} val, {len(extra_tests[folder])} test")
        for k, v in more.items():
            ds[k] = torch.utils.data.ConcatDataset([ds[k], v])
    if args.smoke:
        rng = np.random.default_rng(0)
        ds = {k: Subset(v, rng.choice(len(v), size=min(len(v), 512 if k == "train" else 256), replace=False).tolist())
              for k, v in ds.items()}
        args.epochs = 1
    loaders = {k: DataLoader(v, batch_size=args.batch_size, shuffle=(k == "train"), num_workers=args.workers,
                             pin_memory=True, persistent_workers=args.workers > 0 and k != "test",
                             drop_last=(k == "train"))
               for k, v in ds.items()}
    print(f"device={device} | classes={classes} | train counts={[counts[i] for i in range(len(classes))]}")

    oe_iter = None
    if args.outliers:
        oe_ds = datasets.ImageFolder(ROOT / "ml" / "data" / "processed" / "outliers" / args.modality / "train", t_train)
        oe_loader = DataLoader(oe_ds, batch_size=args.oe_batch, shuffle=True, num_workers=2, pin_memory=True,
                               persistent_workers=True, drop_last=True)

        def _cycle():
            while True:
                yield from oe_loader

        oe_iter = _cycle()
        print(f"outlier exposure: {len(oe_ds)} outlier images, weight {args.oe_weight}")

    model = timm.create_model(args.arch, pretrained=True, num_classes=len(classes), drop_rate=0.3)
    # timm initialises the new 5-class head with large weights (starting loss ~4.5 instead of
    # ~1.6); a small init gives a stable start for fine-tuning.
    head = model.get_classifier()
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        assert ck["classes"] == classes and ck["arch"] == args.arch
        model.load_state_dict(ck["state_dict"])
    model = model.to(device).to(memory_format=torch.channels_last)

    # Square-root inverse-frequency weights: lift small classes without over-correcting.
    n = np.array([counts[i] for i in range(len(classes))], dtype=np.float64)
    w = np.sqrt(n.sum() / (len(classes) * n))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=device),
                                    label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(loaders["train"]), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_f1, best_epoch, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last), y.to(device)
            opt.zero_grad(set_to_none=True)
            if oe_iter is not None:
                xo, _ = next(oe_iter)
                x = torch.cat([x, xo.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)])
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out[:len(y)].float(), y)
                if oe_iter is not None:
                    # Cross-entropy to the uniform distribution: "no class is more likely".
                    loss = loss + args.oe_weight * -out[len(y):].float().log_softmax(1).mean()
                out = out[:len(y)]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        val, _, _ = evaluate(model, loaders["val"], device, criterion)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "minutes": (time.time() - t0) / 60}
        history.append(row)
        flag = ""
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, flag = val["macro_f1"], epoch, "  <- best"
            torch.save({"state_dict": model.state_dict(), "arch": args.arch, "classes": classes,
                        "modality": args.modality, "img_size": args.img_size, "mean": MEAN, "std": STD,
                        "epoch": epoch, "val_macro_f1": best_f1, "panels": args.panels}, out_dir / "best.pt")
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
              f"val loss {val['loss']:.3f} acc {val['acc']:.3f} macroF1 {val['macro_f1']:.3f}  "
              f"[{row['minutes']:.1f} min]{flag}", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if epoch - best_epoch >= args.patience:
            print(f"early stop: no validation improvement for {args.patience} epochs")
            break

    # Final test evaluation with the best checkpoint (test split is not used before this point).
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test, y, p = evaluate(model, loaders["test"], device)
    cm = confusion_matrix(y, p, labels=list(range(len(classes))))
    report = classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
    metrics = {"modality": args.modality, "arch": args.arch, "best_epoch": best_epoch,
               "val_macro_f1": best_f1, "test_accuracy": test["acc"], "test_macro_f1": test["macro_f1"],
               "per_class": {c: {k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                             for c in classes},
               "confusion_matrix": {"labels": classes, "rows_true_cols_pred": cm.tolist()},
               "train_minutes": round((time.time() - t0) / 60, 1), "smoke": args.smoke,
               "outlier_exposure": args.outliers, "panel_crops": args.panels, "init": args.init}
    metrics["extra_test"] = {}
    for folder, et in extra_tests.items():
        if not len(et):
            continue
        _, ey, ep = evaluate(model, DataLoader(et, batch_size=args.batch_size, num_workers=0), device)
        present = sorted(set(ey.tolist()))
        metrics["extra_test"][folder] = {
            "n": int(len(ey)), "accuracy": round(float((ey == ep).mean()), 4),
            "macro_f1": round(float(f1_score(ey, ep, average="macro", labels=present)), 4),
            "recall": {classes[c]: round(float((ep[ey == c] == c).mean()), 4) for c in present},
            "predicted_as": {classes[c]: {classes[k]: int(((ey == c) & (ep == k)).sum()) for k in range(len(classes))
                                          if ((ey == c) & (ep == k)).any()} for c in present}}
        print(f"extra test {folder}:", json.dumps(metrics["extra_test"][folder]))
    metrics["extra"] = args.extra
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_confusion_png(cm, classes, out_dir / "confusion_matrix.png",
                       f"{args.modality.upper()} classifier - test set")
    print(f"\nTEST  accuracy {test['acc']:.4f}  macro-F1 {test['macro_f1']:.4f}  (best epoch {best_epoch})")
    for c in classes:
        r = report[c]
        print(f"  {c:16s} precision {r['precision']:.3f}  recall {r['recall']:.3f}  f1 {r['f1-score']:.3f}  n={int(r['support'])}")
    print(f"saved -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
