import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.metrics import compute_metrics


class DummyModel(torch.nn.Module):
    def forward(self, image=None, tabular=None):
        if image is not None:
            batch_size = image.shape[0]
        else:
            batch_size = tabular.shape[0]

        return torch.zeros(batch_size)


def test_compute_metrics_image():
    images = torch.randn(10, 3, 224, 224)
    labels = torch.randint(0, 2, (10,), dtype=torch.float32)

    dataset = TensorDataset(images, labels)

    loader = DataLoader(
        [{"image": images[i], "label": labels[i]} for i in range(10)],
        batch_size=2,
    )

    model = DummyModel()

    metrics = compute_metrics(
        model=model,
        dataloader=loader,
        modality="image",
        device="cpu",
    )

    assert "roc_auc" in metrics
    assert "f1" in metrics
    assert "accuracy" in metrics
    assert "loss" in metrics


def test_compute_metrics_tabular():
    features = torch.randn(10, 5)
    labels = torch.randint(0, 2, (10,), dtype=torch.float32)

    loader = DataLoader(
        [{"tabular": features[i], "label": labels[i]} for i in range(10)],
        batch_size=2,
    )

    model = DummyModel()

    metrics = compute_metrics(
        model=model,
        dataloader=loader,
        modality="tabular",
        device="cpu",
    )

    assert "roc_auc" in metrics
    assert "f1" in metrics
    assert "accuracy" in metrics
    assert "loss" in metrics
