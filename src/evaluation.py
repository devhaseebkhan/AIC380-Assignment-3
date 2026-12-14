"""Classification metrics and probability prediction."""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def calculate_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= threshold).astype(int)

    try:
        auc = roc_auc_score(y_true, probabilities)
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "unsuitable_precision": precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "unsuitable_recall": recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "unsuitable_f1": f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        "suitable_precision": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "suitable_recall": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "suitable_f1": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist()
    }


def predict_probabilities(model, data_loader, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    targets, probabilities = [], []

    with torch.no_grad():
        for features, labels in data_loader:
            logits = model(features.to(device))
            probabilities.extend(
                torch.sigmoid(logits).cpu().numpy()
            )
            targets.extend(labels.numpy())

    return np.asarray(targets), np.asarray(probabilities)
