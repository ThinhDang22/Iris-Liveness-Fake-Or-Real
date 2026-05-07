from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


class IrisCSVDataset(Dataset):
    def __init__(self, csv_path: str, transform: Optional[object] = None):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        if "path" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError("CSV phải có ít nhất 2 cột: path, label")
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row["path"])

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)

        label = torch.tensor(float(row["label"]), dtype=torch.float32)

        return {
            "image": img,
            "label": label,
            "path": str(img_path),
            "filename": str(row.get("filename", img_path.name)),
            "attack_type": str(row.get("attack_type", "unknown")),
            "class_name": str(row.get("class_name", "unknown")),
            "subject_id": str(row.get("subject_id", "")),
            "eye_side": str(row.get("eye_side", "")),
        }
