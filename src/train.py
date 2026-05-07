import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import IrisCSVDataset
from metrics import compute_pad_metrics, find_best_threshold
from model import create_model
from transforms import get_train_transforms, get_eval_transforms


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(csv_path, image_size, batch_size, workers, train=False, use_sampler=False):
    transform = get_train_transforms(image_size) if train else get_eval_transforms(image_size)
    ds = IrisCSVDataset(csv_path, transform=transform)

    sampler = None
    shuffle = train

    if train and use_sampler:
        labels = ds.df["label"].astype(int).values
        class_counts = np.bincount(labels, minlength=2)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).view(-1, 1)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def predict_scores(model, loader, criterion, device):
    model.eval()
    losses = []
    y_true, y_score = [], []

    for batch in tqdm(loader, desc="Eval", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).view(-1, 1)
        logits = model(images)
        loss = criterion(logits, labels)

        scores = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        y_score.extend(scores.tolist())
        y_true.extend(labels.detach().cpu().numpy().reshape(-1).astype(int).tolist())
        losses.append(float(loss.item()))

    return y_true, y_score, float(np.mean(losses)) if losses else 0.0


def compute_pos_weight(train_csv: str):
    df = pd.read_csv(train_csv)
    labels = df["label"].astype(int).values
    pos = np.sum(labels == 1)
    neg = np.sum(labels == 0)
    if pos == 0:
        return 1.0
    return float(neg / pos)


def main():
    parser = argparse.ArgumentParser(description="Train Iris PAD model")
    parser.add_argument("--train-csv", type=str, default="data/metadata/train.csv")
    parser.add_argument("--val-csv", type=str, default="data/metadata/val.csv")
    parser.add_argument("--model", type=str, default="efficientnet_b0",
                        choices=["simple_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="models")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--threshold-metric", type=str, default="acer", choices=["acer", "f1", "apcer"])
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    outputs_dir = Path(args.outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print("Device:", device)

    train_loader = make_loader(args.train_csv, args.image_size, args.batch_size, args.workers, train=True, use_sampler=args.weighted_sampler)
    val_loader = make_loader(args.val_csv, args.image_size, args.batch_size, args.workers, train=False)

    model = create_model(args.model, pretrained=args.pretrained, num_outputs=1).to(device)

    if args.no_class_weight:
        criterion = nn.BCEWithLogitsLoss()
        pos_weight_value = None
    else:
        pos_weight_value = compute_pos_weight(args.train_csv)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    best_acer = float("inf")
    best_f1 = -1.0
    best_metric = None
    history = []

    print("Model:", args.model)
    print("Pretrained:", args.pretrained)
    print("pos_weight:", pos_weight_value)

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        y_true, y_score, val_loss = predict_scores(model, val_loader, criterion, device)

        val_m_default = compute_pad_metrics(y_true, y_score, threshold=0.5)
        val_m_best = find_best_threshold(y_true, y_score, metric=args.threshold_metric)
        scheduler.step(val_m_best["acer"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy_t05": val_m_default["accuracy"],
            "val_f1_t05": val_m_default["f1_live"],
            "val_apcer_t05": val_m_default["apcer"],
            "val_bpcer_t05": val_m_default["bpcer"],
            "val_acer_t05": val_m_default["acer"],
            "best_threshold": val_m_best["threshold"],
            "val_accuracy_best_t": val_m_best["accuracy"],
            "val_f1_best_t": val_m_best["f1_live"],
            "val_apcer_best_t": val_m_best["apcer"],
            "val_bpcer_best_t": val_m_best["bpcer"],
            "val_acer_best_t": val_m_best["acer"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - start,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(outputs_dir / "history.csv", index=False)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"t=0.5 ACER={val_m_default['acer']:.4f} F1={val_m_default['f1_live']:.4f} | "
            f"best_t={val_m_best['threshold']:.2f} ACER={val_m_best['acer']:.4f} F1={val_m_best['f1_live']:.4f}"
        )

        # chọn model tốt nhất theo ACER, nếu hòa thì theo F1
        improved = (val_m_best["acer"] < best_acer) or (
            abs(val_m_best["acer"] - best_acer) < 1e-12 and val_m_best["f1_live"] > best_f1
        )
        if improved:
            best_acer = val_m_best["acer"]
            best_f1 = val_m_best["f1_live"]
            best_metric = val_m_best
            ckpt = {
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "image_size": args.image_size,
                "pretrained": args.pretrained,
                "threshold": val_m_best["threshold"],
                "best_val_metrics": val_m_best,
                "epoch": epoch,
                "label_convention": "1=real/live, 0=fake/attack",
            }
            torch.save(ckpt, out_dir / "best_model.pth")
            print("  -> Saved best_model.pth")

        torch.save({
            "model_name": args.model,
            "state_dict": model.state_dict(),
            "image_size": args.image_size,
            "pretrained": args.pretrained,
            "threshold": best_metric["threshold"] if best_metric else 0.5,
            "epoch": epoch,
            "label_convention": "1=real/live, 0=fake/attack",
        }, out_dir / "last_model.pth")

    with open(outputs_dir / "best_val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_metric, f, indent=2, ensure_ascii=False)

    print("\nTraining done.")
    print("Best validation metrics:")
    print(json.dumps(best_metric, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
