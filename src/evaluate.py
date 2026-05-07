import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import IrisCSVDataset
from metrics import compute_pad_metrics, metrics_by_attack_type
from model import create_model
from transforms import get_eval_transforms


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    rows = []

    for batch in tqdm(loader, desc="Predict"):
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        scores = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)

        labels = batch["label"].numpy().astype(int).reshape(-1)
        for i in range(len(scores)):
            rows.append({
                "path": batch["path"][i],
                "filename": batch["filename"][i],
                "true_label": int(labels[i]),
                "live_score": float(scores[i]),
                "attack_type": batch["attack_type"][i],
                "class_name": batch["class_name"][i],
                "subject_id": batch["subject_id"][i],
                "eye_side": batch["eye_side"][i],
            })

    return pd.DataFrame(rows)


def save_confusion_matrix(y_true, y_pred, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["fake", "real"],
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_roc_curve(y_true, y_score, out_path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Iris PAD model")
    parser.add_argument("--model-path", type=str, default="models/best_model.pth")
    parser.add_argument("--csv", type=str, default="data/metadata/test.csv")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold. Default: threshold saved in checkpoint")
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    ckpt = torch.load(args.model_path, map_location=device)

    model_name = ckpt.get("model_name", "efficientnet_b0")
    image_size = int(ckpt.get("image_size", 224))
    threshold = float(args.threshold) if args.threshold is not None else float(ckpt.get("threshold", 0.5))

    model = create_model(model_name, pretrained=False, num_outputs=1)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

    ds = IrisCSVDataset(args.csv, transform=get_eval_transforms(image_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=torch.cuda.is_available())

    pred_df = collect_predictions(model, loader, device)
    pred_df["pred_label"] = (pred_df["live_score"] >= threshold).astype(int)
    pred_df["pred_class"] = pred_df["pred_label"].map({0: "fake", 1: "real"})
    pred_df["correct"] = pred_df["pred_label"] == pred_df["true_label"]

    metrics = compute_pad_metrics(pred_df["true_label"].values, pred_df["live_score"].values, threshold=threshold)
    metrics["model_name"] = model_name
    metrics["image_size"] = image_size
    metrics["num_samples"] = int(len(pred_df))
    metrics["by_attack_type"] = metrics_by_attack_type(pred_df, threshold=threshold)

    pred_path = out_dir / "predictions.csv"
    metrics_path = out_dir / "metrics.json"
    pred_df.to_csv(pred_path, index=False)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # lỗi bảo mật: fake -> real
    false_accepts = pred_df[(pred_df["true_label"] == 0) & (pred_df["pred_label"] == 1)].copy()
    false_rejects = pred_df[(pred_df["true_label"] == 1) & (pred_df["pred_label"] == 0)].copy()
    false_accepts.to_csv(out_dir / "false_accepts.csv", index=False)
    false_rejects.to_csv(out_dir / "false_rejects.csv", index=False)

    save_confusion_matrix(pred_df["true_label"].values, pred_df["pred_label"].values, out_dir / "confusion_matrix.png")
    save_roc_curve(pred_df["true_label"].values, pred_df["live_score"].values, out_dir / "roc_curve.png")

    print("===== TEST METRICS =====")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nSaved:")
    print(pred_path)
    print(metrics_path)
    print(out_dir / "confusion_matrix.png")
    print(out_dir / "roc_curve.png")


if __name__ == "__main__":
    main()
