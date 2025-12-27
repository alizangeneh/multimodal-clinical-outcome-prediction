import numpy as np
import torch


def compute_feature_importance(model, dataloader, device):
    model.eval()
    importances = []

    with torch.no_grad():
        for batch in dataloader:
            features = batch["tabular"].to(device)
            features.requires_grad = True

            outputs = model(tabular=features)
            outputs = outputs.mean()
            outputs.backward()

            grads = features.grad.abs().mean(dim=0).cpu().numpy()
            importances.append(grads)

    importances = np.mean(importances, axis=0)
    importances /= importances.sum() + 1e-8

    return importances


def rank_features(importances, feature_names):
    indices = np.argsort(importances)[::-1]

    ranked = [
        (feature_names[i], float(importances[i]))
        for i in indices
    ]

    return ranked
