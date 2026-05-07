import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def main():
    parser = argparse.ArgumentParser(description="Split trainval into train/val while keeping test unchanged")
    parser.add_argument("--metadata", type=str, default="data/metadata/metadata_all.csv")
    parser.add_argument("--out-dir", type=str, default="data/metadata")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.metadata)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainval_df = df[df["split"] == "trainval"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    if len(trainval_df) == 0:
        raise RuntimeError("Không có dòng split=trainval. Hãy chạy prepare_metadata.py trước.")
    if len(test_df) == 0:
        print("[WARNING] Không có split=test. Vẫn tạo train/val, nhưng bạn sẽ chưa có test.csv đúng chuẩn.")

    groups = trainval_df["subject_id"].fillna(trainval_df["filename"]).astype(str)

    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_size, random_state=args.seed)
    train_idx, val_idx = next(gss.split(trainval_df, y=trainval_df["label"], groups=groups))

    train_df = trainval_df.iloc[train_idx].copy()
    val_df = trainval_df.iloc[val_idx].copy()
    train_df["split"] = "train"
    val_df["split"] = "val"

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    print("===== SPLIT SUMMARY =====")
    print("Train:", len(train_df))
    print("Val:", len(val_df))
    print("Test:", len(test_df))

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n{name.upper()} class count:")
        if len(part):
            print(part.groupby(["class_name", "attack_type"]).size())
            print("Unique subjects:", part["subject_id"].nunique(dropna=True))
        else:
            print("empty")

    # Check subject overlap between train and val
    train_subjects = set(train_df["subject_id"].dropna().astype(str))
    val_subjects = set(val_df["subject_id"].dropna().astype(str))
    overlap = train_subjects & val_subjects
    print("\nTrain/Val subject overlap:", len(overlap))
    if overlap:
        print("Example overlap:", list(sorted(overlap))[:10])


if __name__ == "__main__":
    main()
