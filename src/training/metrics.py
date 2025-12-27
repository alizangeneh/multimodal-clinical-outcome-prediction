import torch
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
)


def compute_metrics(model, dataloader, modality, device):
    model.eval()

    all_labels = []
    all_outputs = []
    losses = []

    criterion = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in dataloader:
            if modality == "image":
                outputs = model(batch["image"].to(device))
            elif modality == "tabular":
                outputs = model(batch["tabular"].to(device))
            else:
                outputs = model(
                    image=batch["image"].to(device),
                    tabular=batch["tabular"].to(device),
                )

            labels = batch["label"].to(device)

            loss = criterion(outputs, labels)
            losses.append(loss.item())

            all_outputs.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_outputs = np.concatenate(all_outputs)
    all_labels = np.concatenate(all_labels)

    probs = 1 / (1 + np.exp(-all_outputs))
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "loss": np.mean(losses),
        "roc_auc": roc_auc_score(all_labels, probs),
        "f1": f1_score(all_labels, preds),
        "accuracy": accuracy_score(all_labels, preds),
    }

    return metrics
