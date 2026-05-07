import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def make_montage(df: pd.DataFrame, out_path: Path, title: str, max_images: int = 32, thumb_size=(160, 120)):
    if len(df) == 0:
        print(f"[INFO] No images for {title}")
        return

    df = df.head(max_images).copy()
    cols = 4
    rows = (len(df) + cols - 1) // cols
    w, h = thumb_size
    title_h = 30
    label_h = 45

    canvas = Image.new("RGB", (cols * w, title_h + rows * (h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")

    for idx, (_, row) in enumerate(df.iterrows()):
        r = idx // cols
        c = idx % cols
        x = c * w
        y = title_h + r * (h + label_h)
        try:
            img = Image.open(row["path"]).convert("RGB")
            img.thumbnail((w, h))
            pad = Image.new("RGB", (w, h), "white")
            px = (w - img.width) // 2
            py = (h - img.height) // 2
            pad.paste(img, (px, py))
            canvas.paste(pad, (x, y))
        except Exception as e:
            draw.rectangle([x, y, x + w - 1, y + h - 1], outline="red")
            draw.text((x + 5, y + 5), "Cannot open", fill="red")

        text = f"score={row.get('live_score', 0):.3f}\n{row.get('attack_type', '')}\n{row.get('filename', '')[:22]}"
        draw.text((x + 4, y + h + 2), text, fill="black")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print("Saved:", out_path)


def main():
    parser = argparse.ArgumentParser(description="Create montage of false accepts and false rejects")
    parser.add_argument("--pred", type=str, default="outputs/predictions.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/errors")
    parser.add_argument("--max-images", type=int, default=32)
    args = parser.parse_args()

    pred_df = pd.read_csv(args.pred)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    false_accepts = pred_df[(pred_df["true_label"] == 0) & (pred_df["pred_label"] == 1)].sort_values("live_score", ascending=False)
    false_rejects = pred_df[(pred_df["true_label"] == 1) & (pred_df["pred_label"] == 0)].sort_values("live_score", ascending=True)

    false_accepts.to_csv(out_dir / "false_accepts_sorted.csv", index=False)
    false_rejects.to_csv(out_dir / "false_rejects_sorted.csv", index=False)

    make_montage(false_accepts, out_dir / "false_accepts_montage.png", "False Accepts: fake predicted as real", args.max_images)
    make_montage(false_rejects, out_dir / "false_rejects_montage.png", "False Rejects: real predicted as fake", args.max_images)

    print("False accepts:", len(false_accepts))
    print("False rejects:", len(false_rejects))


if __name__ == "__main__":
    main()
