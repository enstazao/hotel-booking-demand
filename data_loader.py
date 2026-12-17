"""Load the hotel bookings CSV and wrap it in a PyTorch DataLoader."""

from typing import Any

import pandas as pd
from torch.utils.data import DataLoader, Dataset


class HotelBookingDataset(Dataset):
    def __init__(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.X = X.reset_index(drop=True)
        self.y = y.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[dict[str, Any], Any]:
        # Keep raw feature values as a dictionary (no preprocessing yet).
        features = self.X.iloc[idx].to_dict()
        label = self.y.iloc[idx]
        return features, label


def split_only_collate(batch: list[tuple[dict[str, Any], Any]]) -> tuple[list[dict[str, Any]], list[Any]]:
    # Return a list of feature dicts and a list of labels to preserve raw mixed data types.
    feature_batch = [item[0] for item in batch]
    label_batch = [item[1] for item in batch]
    return feature_batch, label_batch


def load_hotel_bookings(
    path: str = "hotel_bookings.csv",
    target_column: str = "reservation_status",
    batch_size: int = 128,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, HotelBookingDataset, DataLoader]:
    """Read the CSV, split it into predictors and target, and build the dataset and loader."""
    df = pd.read_csv(path)

    # Split into predictors and target without preprocessing.
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    dataset = HotelBookingDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=split_only_collate)
    return df, X, y, dataset, loader
