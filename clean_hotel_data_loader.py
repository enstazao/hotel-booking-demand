"""Simple loader for cleaned_hotel_bookings.csv."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# Class to index mapping
CLASS_TO_IDX = {"Check-Out": 0, "Canceled": 1, "No-Show": 2}
# Categorical columns
CATEGORICAL = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "country_group",
]

# Load the cleaned data
def load_cleaned_xy(path="cleaned_hotel_bookings.csv"):
    df = pd.read_csv(path)
    y = df["reservation_status"].map(CLASS_TO_IDX)
    X = df.drop(columns=["reservation_status"])
    return X, y

# Stratified split
def stratified_split(y, seed=42):
    # Random number generator
    rng = np.random.default_rng(seed)
    # Initialize lists for train, validation, and test indices
    train_idx, val_idx, test_idx = [], [], []
    # Loop through each class
    for class_id in [0, 1, 2]:
        # Get indices for the current class
        idx = np.flatnonzero(y.to_numpy() == class_id)
        # Shuffle the indices
        rng.shuffle(idx)
        # Calculate the number of test, validation, and train indices
        n_test = int(round(0.15 * len(idx)))
        n_val = int(round(0.15 * len(idx)))
        # Add the indices to the lists
        test_idx.extend(idx[:n_test])
        val_idx.extend(idx[n_test:n_test + n_val])
        # Add the indices to the train list
        train_idx.extend(idx[n_test + n_val:])
    # Return the indices
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)

# Encode and scale the data
def encode_and_scale(X_train, X_other_list):
    # Fit one-hot columns and scaling on the training rows only.
    # Encode the categorical columns
    train_enc = pd.get_dummies(X_train, columns=CATEGORICAL).astype(np.float32)
    # Initialize the encoded list
    encoded = [train_enc]
    # Loop through the other lists
    for X_other in X_other_list:
        other_enc = pd.get_dummies(X_other, columns=CATEGORICAL).astype(np.float32)
        encoded.append(other_enc.reindex(columns=train_enc.columns, fill_value=0.0))

    numeric_cols = [c for c in X_train.columns if c not in CATEGORICAL]
    mean = train_enc[numeric_cols].mean()
    std = train_enc[numeric_cols].std(ddof=0).replace(0, 1)

    tensors = []
    for frame in encoded:
        scaled = frame.copy()
        scaled[numeric_cols] = (scaled[numeric_cols] - mean) / std
        tensors.append(torch.tensor(scaled.to_numpy(), dtype=torch.float32))
    return tensors, list(train_enc.columns)

# Make the loader
def make_loader(X, y, batch_size=128, shuffle=False):
    dataset = TensorDataset(X, torch.tensor(y.to_numpy(), dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

# Load the hotel data
def load_hotel_data(path="cleaned_hotel_bookings.csv", batch_size=128, seed=42):
    X, y = load_cleaned_xy(path)
    train_idx, val_idx, test_idx = stratified_split(y, seed=seed)
    (X_train, X_val, X_test), feature_names = encode_and_scale(
        X.iloc[train_idx], [X.iloc[val_idx], X.iloc[test_idx]]
    )
    return {
        "train_loader": make_loader(X_train, y.iloc[train_idx], batch_size, shuffle=True),
        "val_loader": make_loader(X_val, y.iloc[val_idx], batch_size, shuffle=False),
        "test_loader": make_loader(X_test, y.iloc[test_idx], batch_size, shuffle=False),
        "n_features": len(feature_names),
    }
