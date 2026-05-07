import argparse
from pathlib import Path

import torch
from PIL import Image

from model import create_model
from transforms import get_eval_transforms


@torch.no_grad()
def predict_image(image_path: str, model_path: str, threshold: float = None, no_cuda: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    ckpt = torch.load(model_path, map_location=device)

    model_name = ckpt.get("model_name", "efficientnet_b0")
    image_size = int(ckpt.get("image_size", 224))
    saved_threshold = float(ckpt.get("threshold", 0.5))
    threshold = saved_threshold if threshold is None else float(threshold)

    model = create_model(model_name, pretrained=False, num_outputs=1)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    transform = get_eval_transforms(image_size)
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        x = transform(img).unsqueeze(0).to(device)

    logit = model(x)
    score = float(torch.sigmoid(logit).cpu().numpy().reshape(-1)[0])
    pred_label = 1 if score >= threshold else 0
    pred_class = "real/live" if pred_label == 1 else "fake/attack"

    return {
        "image": str(image_path),
        "model": model_name,
        "image_size": image_size,
        "threshold": threshold,
        "live_score": score,
        "pred_label": pred_label,
        "prediction": pred_class,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict one iris image")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model-path", type=str, default="models/best_model.pth")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    result = predict_image(args.image, args.model_path, threshold=args.threshold, no_cuda=args.no_cuda)
    print("===== PREDICTION =====")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
