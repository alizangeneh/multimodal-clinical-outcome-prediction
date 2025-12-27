from pathlib import Path
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset

from src.data.transforms import get_image_transforms


class ImageDataset(Dataset):
    def __init__(self, split_csv: str, transform=None):
        self.df = pd.read_csv(split_csv)
        self.transform = transform or get_image_transforms()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = Path(row["image_path"])
        label = torch.tensor(row["label"], dtype=torch.float32)

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": label,
            "patient_id": row.get("patient_id", None),
        }
