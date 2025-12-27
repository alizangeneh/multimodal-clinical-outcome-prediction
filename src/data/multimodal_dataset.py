from pathlib import Path
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset

from src.data.transforms import get_image_transforms


class MultimodalDataset(Dataset):
    def __init__(
        self,
        split_csv: str,
        tabular_csv: str,
        target_column: str = "label",
        transform=None,
    ):
        self.split_df = pd.read_csv(split_csv)
        self.tabular_df = pd.read_csv(tabular_csv)
        self.transform = transform or get_image_transforms()

        self.tabular_df = self.tabular_df.fillna(
            self.tabular_df.mean(numeric_only=True)
        )

        self.tabular_df.set_index("sample_id", inplace=True)

    def __len__(self):
        return len(self.split_df)

    def __getitem__(self, idx):
        row = self.split_df.iloc[idx]
        sample_id = row["sample_id"]

        image = Image.open(Path(row["image_path"])).convert("RGB")
        if self.transform:
            image = self.transform(image)

        tabular_features = torch.tensor(
            self.tabular_df.loc[sample_id].drop("label").values,
            dtype=torch.float32,
        )

        label = torch.tensor(row["label"], dtype=torch.float32)

        return {
            "image": image,
            "tabular": tabular_features,
            "label": label,
            "patient_id": row.get("patient_id", None),
        }
