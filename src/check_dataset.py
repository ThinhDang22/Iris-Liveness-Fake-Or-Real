import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def check_paths(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["exists"] = df["path"].apply(lambda p: Path(p).exists())
    missing = df[~df["exists"]]
    if len(missing) > 0:
        print("[WARNING] Missing files:", len(missing))
        print(missing[["path", "split", "label", "attack_type"]].head(20))
    else:
        print("[OK] All image paths exist.")
    return df


def check_images(df: pd.DataFrame, sample_images: int):
    sample = df[df["exists"]].sample(min(sample_images, int(df["exists"].sum())), random_state=42)
    rows = []
    bad = []

    for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Checking sample images"):
        path = Path(row["path"])
        try:
            with Image.open(path) as img:
                rows.append({
                    "path": str(path),
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format,
                })
        except Exception as e:
            bad.append((str(path), repr(e)))

    if bad:
        print("\n[WARNING] Bad/corrupted images:")
        for p, err in bad[:20]:
            print(p, err)
    else:
        print("[OK] No corrupted images found in sampled files.")

    if rows:
        info = pd.DataFrame(rows)
        print("\nImage size summary:")
        print(info.groupby(["width", "height", "mode"]).size().sort_values(ascending=False).head(20))


def main():
    parser = argparse.ArgumentParser(description="Check metadata and image readability")
    parser.add_argument("--metadata", type=str, default="data/metadata/metadata_all.csv")
    parser.add_argument("--sample-images", type=int, default=200)
    args = parser.parse_args()

    df = pd.read_csv(args.metadata)

    print("===== METADATA SUMMARY =====")
    print("Rows:", len(df))
    print("\nBy split:")
    print(df["split"].value_counts())
    print("\nBy label:")
    print(df["label"].value_counts())
    print("\nBy split/class/attack_type:")
    print(df.groupby(["split", "class_name", "attack_type"]).size())
    print("\nColumns:")
    print(list(df.columns))

    df = check_paths(df)
    check_images(df, args.sample_images)


if __name__ == "__main__":
    main()
