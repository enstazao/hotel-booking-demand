"""Cross-validation of the transformer."""

import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from transformer import (
    CATEGORICAL_COLUMNS,
    GPT,
    NUMERICAL_COLUMNS,
    ModelConfig,
    NumericalScaler,
    TableTokenizer,
    TrainConfig,
    encode_bookings,
    predict,
    train,
)


@dataclass(frozen=True)
class FoldResult:
    best_epoch: int
    val_loss: float
    accuracy: float
    macro_f1: float  # mean F1 of the classes, each class counts the same
    train_seconds: float
    predict_seconds: float  # for all validation bookings


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_config: ModelConfig,
    train_config: TrainConfig,
    learning_rate: float,
    weight_decay: float,
    min_count: int,
    seed: int,
    device: str,
) -> pd.DataFrame:
    """Train a new model on every fold and return one row of scores per fold.

    Early stopping uses the validation part of the fold, so the scores are slightly optimistic.
    """
    results: list[FoldResult] = []
    for number, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        # the vocabulary and the scaling come from the training part of the fold
        tokenizer = TableTokenizer(X_train, CATEGORICAL_COLUMNS, min_count=min_count)
        scaler = NumericalScaler(X_train, NUMERICAL_COLUMNS)
        train_data = encode_bookings(X_train, y_train, tokenizer, scaler, device)
        val_data = encode_bookings(X_val, y_val, tokenizer, scaler, device)

        torch.manual_seed(seed)
        model = GPT(replace(model_config, vocab_size=len(tokenizer.vocab))).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

        start = time.perf_counter()
        history = train(
            model, optimizer, train_data, val_data, train_config, verbose=False
        )
        train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = predict(model, val_data)
        predict_seconds = time.perf_counter() - start

        best = min(history, key=lambda result: result.val_loss)
        result = FoldResult(
            best_epoch=best.epoch,
            val_loss=best.val_loss,
            accuracy=accuracy_score(y_val, predictions),
            macro_f1=f1_score(y_val, predictions, average="macro", zero_division=0),
            train_seconds=train_seconds,
            predict_seconds=predict_seconds,
        )
        results.append(result)
        print(
            f"Fold {number}: val loss {result.val_loss:.4f}, "
            f"accuracy {result.accuracy:.3f}, macro F1 {result.macro_f1:.3f}, "
            f"best epoch {result.best_epoch}, {result.train_seconds:.0f} s"
        )

    index = pd.RangeIndex(1, len(results) + 1, name="fold")
    return pd.DataFrame([asdict(result) for result in results], index=index)
