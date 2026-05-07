import argparse
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

IMAGE_EXTS = ["*.JPG", "*.jpg", "*.JPEG", "*.jpeg", "*.PNG", "*.png", "*.BMP", "*.bmp", "*.tif", "*.tiff"]

# rel_folder, split, label, attack_type
FOLDER_SPECS = [
    ("Clarkson Training/Live_Final", "trainval", 1, "live"),
    ("Clarkson Training/Print", "trainval", 0, "print"),
    ("Clarkson Training/Patterrned_Final", "trainval", 0, "patterned_contact_lens"),
    ("Clarkson Training/Patterned_Final", "trainval", 0, "patterned_contact_lens"),

    ("Clarkson-Training/Live_Final", "trainval", 1, "live"),
    ("Clarkson-Training/Print", "trainval", 0, "print"),
    ("Clarkson-Training/Patterrned_Final", "trainval", 0, "patterned_contact_lens"),
    ("Clarkson-Training/Patterned_Final", "trainval", 0, "patterned_contact_lens"),

    ("LivDet-2017-ClarksonTesting/LiveTesting", "test", 1, "live"),
    ("LivDet-2017-ClarksonTesting/PrintTest", "test", 0, "print"),
    ("LivDet-2017-ClarksonTesting/PatternTesting", "test", 0, "patterned_contact_lens"),

    ("ClarksonTesting/LiveTesting", "test", 1, "live"),
    ("ClarksonTesting/PrintTest", "test", 0, "print"),
    ("ClarksonTesting/PatternTesting", "test", 0, "patterned_contact_lens"),
]


def parse_filename(path: Path) -> Dict[str, object]:
    """
    Parse mềm tên file Clarkson LivDet-Iris 2017.
    Không ép cứng vì một số tên file có thể có biến thể như D_1, U_1, live viết thường, v.v.
    """
    stem = path.stem.strip()
    parts = [p.strip() for p in stem.split("_") if p.strip()]

    info = {
        "subject_id": None,
        "sensor": None,
        "iris_index": None,
        "eye_side": None,
        "pattern_id": None,
        "capture_condition": None,
        "repeat_id": None,
        "raw_stem": stem,
    }

    if len(parts) >= 1:
        info["subject_id"] = parts[0]
    if len(parts) >= 2:
        info["sensor"] = parts[1].upper()

    upper_parts = [p.upper() for p in parts]
    for i, p in enumerate(upper_parts):
        if re.fullmatch(r"I\d+", p):
            info["iris_index"] = p
        elif re.fullmatch(r"P\d+", p):
            info["pattern_id"] = p
        elif p in {"L", "R"}:
            info["eye_side"] = p
        elif re.fullmatch(r"[DU]\d+", p):
            info["capture_condition"] = p
        elif p in {"D", "U"} and i + 1 < len(upper_parts) and upper_parts[i + 1].isdigit():
            info["capture_condition"] = p + upper_parts[i + 1]
        elif p.isdigit():
            info["repeat_id"] = p

    return info


def collect_images_from_folder(folder: Path) -> List[Path]:
    paths: List[Path] = []
    for ext in IMAGE_EXTS:
        paths.extend(folder.glob(ext))
    return sorted(set(paths))


def build_metadata(data_root: Path) -> pd.DataFrame:
    rows = []
    seen_paths = set()

    for rel_folder, split, label, attack_type in FOLDER_SPECS:
        folder = data_root / rel_folder
        if not folder.exists():
            continue

        image_paths = collect_images_from_folder(folder)
        print(f"[FOUND] {rel_folder}: {len(image_paths)} images")

        for img_path in image_paths:
            resolved = str(img_path.resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            row = {
                "path": str(img_path),
                "filename": img_path.name,
                "split": split,
                "label": int(label),
                "class_name": "real" if label == 1 else "fake",
                "attack_type": attack_type,
                "source_folder": rel_folder,
            }
            row.update(parse_filename(img_path))
            rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(
            "Không tìm thấy ảnh nào. Hãy kiểm tra lại data-root và cấu trúc folder dataset. "
            "Ví dụ: data/raw/LivDet2017/Clarkson Training/Live_Final"
        )

    return df.sort_values(["split", "attack_type", "filename"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Create metadata CSV for LivDet-Iris 2017 Clarkson dataset")
    parser.add_argument("--data-root", type=str, default="data/raw/LivDet2017")
    parser.add_argument("--out-dir", type=str, default="data/metadata")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_metadata(data_root)
    out_path = out_dir / "metadata_all.csv"
    df.to_csv(out_path, index=False)

    print("\n===== DATASET SUMMARY =====")
    print("Total images:", len(df))
    print("\nBy split:")
    print(df["split"].value_counts())
    print("\nBy split / class / attack_type:")
    print(df.groupby(["split", "class_name", "attack_type"]).size())
    print("\nUnique subjects by split:")
    print(df.groupby("split")["subject_id"].nunique(dropna=True))
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
