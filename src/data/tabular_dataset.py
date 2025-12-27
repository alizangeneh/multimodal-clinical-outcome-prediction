import pandas as pd
import torch
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    def __init__(self, csv_path: str, target_column: str = "label"):
        self.df = pd.read_csv(csv_path)
        self.target_column = target_column

        self.features = self.df.drop(columns=[target_column])
        self.labels = self.df[target_column]

        self.features = self.features.fillna(self.features.mean())

        self.features = torch.tensor(
            self.features.values, dtype=torch.float32
        )
        self.labels = torch.tensor(
            self.labels.values, dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "tabular": self.features[idx],
            "label": self.labels[idx],
        }
