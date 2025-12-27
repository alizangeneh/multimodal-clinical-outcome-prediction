import os
import pytest
import torch

from src.data.image_dataset import ImageDataset
from src.data.tabular_dataset import TabularDataset
from src.data.multimodal_dataset import MultimodalDataset


def test_image_dataset_loading():
    dataset = ImageDataset("data/splits/train.csv")

    assert len(dataset) > 0

    sample = dataset[0]

    assert "image" in sample
    assert "label" in sample

    assert isinstance(sample["image"], torch.Tensor)
    assert sample["image"].ndim == 3  # C, H, W
    assert sample["label"].ndim == 0 or sample["label"].ndim == 1


def test_tabular_dataset_loading():
    csv_path = "data/processed/tabular_features.csv"

    if not os.path.exists(csv_path):
        pytest.skip("Tabular feature file not found")

    dataset = TabularDataset(csv_path)

    assert len(dataset) > 0

    sample = dataset[0]

    assert "tabular" in sample
    assert "label" in sample

    assert isinstance(sample["tabular"], torch.Tensor)
    assert sample["tabular"].ndim == 1


def test_multimodal_dataset_loading():
    tabular_csv = "data/processed/tabular_features.csv"

    if not os.path.exists(tabular_csv):
        pytest.skip("Tabular feature file not found")

    dataset = MultimodalDataset(
        "data/splits/train.csv",
        tabular_csv,
    )

    assert len(dataset) > 0

    sample = dataset[0]

    assert "image" in sample
    assert "tabular" in sample
    assert "label" in sample

    assert isinstance(sample["image"], torch.Tensor)
    assert isinstance(sample["tabular"], torch.Tensor)
