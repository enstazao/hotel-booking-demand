"""Load the hotel bookings CSV and wrap it in a PyTorch DataLoader."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# these columns give the target away
LEAKING_COLUMNS = [
    "is_canceled",  # 1 for Canceled and No-Show
    "reservation_status_date",  # date of the last status change
    "assigned_room_type",  # can change at check-in, so a change hints at an arrival
    "country",  # often only known correctly after check-in
]


@dataclass(frozen=True)
class BookingSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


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


def split_only_collate(
    batch: list[tuple[dict[str, Any], Any]],
) -> tuple[list[dict[str, Any]], list[Any]]:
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
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=split_only_collate
    )
    return df, X, y, dataset, loader


def split_bookings(X: pd.DataFrame, y: pd.Series, seed: int) -> BookingSplit:
    """Split into about 70% train, 15% val and 15% test, without the leaking columns.

    Many bookings are identical, mostly rooms that a group booked together.
    Identical bookings always go to the same train/val/test split. Otherwise a model could
    remember a test booking from training.

    Stratified, so every part has a similar share of each class.
    The same seed always gives the same split. Use one seed for all methods.
    """
    X = X.drop(columns=LEAKING_COLUMNS)

    # bookings with identical features get the same group id
    group_ids = X.groupby(list(X.columns), dropna=False).ngroup()
    group_status = y.groupby(group_ids).first()

    # split the groups, not the bookings
    train_groups, rest_groups = train_test_split(
        group_status, test_size=0.3, stratify=group_status, random_state=seed
    )
    val_groups, test_groups = train_test_split(
        rest_groups, test_size=0.5, stratify=rest_groups, random_state=seed
    )

    in_train = group_ids.isin(train_groups.index)
    in_val = group_ids.isin(val_groups.index)
    in_test = group_ids.isin(test_groups.index)
    return BookingSplit(
        X_train=X[in_train],
        y_train=y[in_train],
        X_val=X[in_val],
        y_val=y[in_val],
        X_test=X[in_test],
        y_test=y[in_test],
    )
