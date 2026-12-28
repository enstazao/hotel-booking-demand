"""Scores and plots for comparing the predictions of a model with the true classes."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from transformer import EpochResult


def print_scores(y_true: pd.Series, predictions: list[str], classes: list[str]) -> None:
    """Print precision, recall and F1 for each class."""
    # zero_division=0: a class that is never predicted gets a precision of 0
    report = classification_report(
        y_true, predictions, labels=classes, digits=3, zero_division=0
    )
    print(report)


def plot_learning_curves(history: list[EpochResult]) -> None:
    """Plot the training and validation loss of every epoch."""
    epochs = [result.epoch for result in history]
    _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [r.train_loss for r in history], marker="o", label="Training")
    ax.plot(epochs, [r.val_loss for r in history], marker="o", label="Validation")
    ax.set(title="Learning curves", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.legend()
    plt.show()


def plot_confusion_matrix(
    y_true: pd.Series, predictions: list[str], classes: list[str]
) -> None:
    """Plot the share of each true class that was predicted as each class."""
    _, ax = plt.subplots(figsize=(6, 4))
    # each row sums to 1, so the diagonal shows the recall of each class
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=classes,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Confusion matrix")
    plt.show()
