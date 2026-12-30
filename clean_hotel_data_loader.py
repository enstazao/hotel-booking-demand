"""Simple loader for cleaned_hotel_bookings.csv."""

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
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
    "agent",
]
# Agents with fewer training bookings are grouped as "Other"
MIN_AGENT_BOOKINGS = 50

# Load the cleaned data
def load_cleaned_xy(path="cleaned_hotel_bookings.csv"):
    df = pd.read_csv(path, dtype={"agent": str})
    y = df["reservation_status"].map(CLASS_TO_IDX)
    X = df.drop(columns=["reservation_status"])
    return X, y

# Stratified split that keeps identical bookings together
def stratified_split(X, y, seed=42):
    # Random number generator
    rng = np.random.default_rng(seed)
    # Bookings with the same features get the same group number
    groups = X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()
    labels = y.to_numpy()
    # Each group gets its rarest class (No-Show is 2, the highest number)
    group_class = pd.Series(labels).groupby(groups).max().to_numpy()
    # Number of bookings of that class in each group
    group_count = np.bincount(groups, weights=labels == group_class[groups])
    # Initialize lists for validation and test groups
    val_groups, test_groups = [], []
    # Loop through each class
    for class_id in [0, 1, 2]:
        # Get the groups of the current class
        ids = np.flatnonzero(group_class == class_id)
        # Shuffle the groups
        rng.shuffle(ids)
        # Position of each group within its class, from 0 to 1
        counts = group_count[ids]
        position = (np.cumsum(counts) - counts / 2) / counts.sum()
        # First 15% go to test, the next 15% to validation, the rest to train
        test_groups.extend(ids[position <= 0.15])
        val_groups.extend(ids[(position > 0.15) & (position <= 0.30)])
    in_test = np.isin(groups, test_groups)
    in_val = np.isin(groups, val_groups)
    # Return the indices
    return np.flatnonzero(~in_test & ~in_val), np.flatnonzero(in_val), np.flatnonzero(in_test)

# Folds for cross-validation, the same for every method
def cross_validation_folds(X, y, n_folds=5, seed=42):
    # Leave out the test bookings of stratified_split. Use the same seed for both
    train_idx, val_idx, _ = stratified_split(X, y, seed=seed)
    rows = np.sort(np.concatenate([train_idx, val_idx]))
    # Bookings with the same features get the same group number and stay in one fold
    groups = X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = splitter.split(rows, y.to_numpy()[rows], groups[rows])
    # Return the row positions in X as one (train, validation) pair per fold
    return [(rows[train], rows[val]) for train, val in folds]

# Group rare agents
def group_rare_agents(X_train, X_other_list):
    # Count the agents on the training rows only
    counts = X_train["agent"].value_counts()
    common = counts[counts >= MIN_AGENT_BOOKINGS].index
    grouped = []
    for frame in [X_train] + list(X_other_list):
        agent = frame["agent"].where(frame["agent"].isin(common), "Other")
        grouped.append(frame.assign(agent=agent))
    return grouped[0], grouped[1:]

# Encode and scale the data
def encode_and_scale(X_train, X_other_list):
    X_train, X_other_list = group_rare_agents(X_train, X_other_list)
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
    train_idx, val_idx, test_idx = stratified_split(X, y, seed=seed)
    (X_train, X_val, X_test), feature_names = encode_and_scale(
        X.iloc[train_idx], [X.iloc[val_idx], X.iloc[test_idx]]
    )
    return {
        "train_loader": make_loader(X_train, y.iloc[train_idx], batch_size, shuffle=True),
        "val_loader": make_loader(X_val, y.iloc[val_idx], batch_size, shuffle=False),
        "test_loader": make_loader(X_test, y.iloc[test_idx], batch_size, shuffle=False),
        "n_features": len(feature_names),
    }
