"""Load the saved feature matrix, grouped splits and preprocessing objects."""
from pathlib import Path
import numpy as np
import joblib
import torch
from torch.utils.data import TensorDataset, DataLoader


def load_assignment_data(project_dir, batch_size=256):
    root = Path(project_dir)

    matrix = np.load(root / "datasets/feature_matrix_v1.npz",
                     allow_pickle=True)
    split = np.load(root / "splits/grouped_split_v1.npz",
                    allow_pickle=True)
    scaled = np.load(root / "preprocessing/scaled_datasets_v1.npz",
                     allow_pickle=True)

    scaler = joblib.load(root / "preprocessing/standard_scaler.pkl")

    X = matrix["X"].astype(np.float32)
    y = matrix["y"].astype(np.float32)

    # Use the saved grouped split indices.
    train_idx = split["train_idx"].astype(int)
    val_idx = split["val_idx"].astype(int)
    test_idx = split["test_idx"].astype(int)

    # Use the saved, train-fitted preprocessing transformation.
    X_scaled = scaler.transform(X).astype(np.float32)

    def make_loader(indices, shuffle=False):
        dataset = TensorDataset(
            torch.tensor(X_scaled[indices], dtype=torch.float32),
            torch.tensor(y[indices], dtype=torch.float32)
        )
        return DataLoader(dataset, batch_size=batch_size,
                          shuffle=shuffle)

    return {
        "X": X,
        "y": y,
        "X_scaled": X_scaled,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_loader": make_loader(train_idx, True),
        "val_loader": make_loader(val_idx),
        "test_loader": make_loader(test_idx),
        "scaler": scaler
    }
