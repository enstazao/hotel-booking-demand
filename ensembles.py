"""Tree ensembles for the hotel booking data: decision tree, bagging, random forest, boosting.

The notebook calls these helpers, so its cells stay short.
All models use the same cleaned data and the same train/val/test split as the neural nets
(stratified_split in clean_hotel_data_loader.py), so the final comparison is fair.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from clean_hotel_data_loader import (
    CATEGORICAL,
    cross_validation_folds,
    group_rare_agents,
    load_cleaned_xy,
    stratified_split,
)

# list position = class index, same order as CLASS_TO_IDX in the loader
CLASSES = ["Check-Out", "Canceled", "No-Show"]
# macro-F1 gives No-Show (1% of bookings) the same weight as the big classes
SCORING = "f1_macro"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def encode_for_trees(X_train, X_other_list):
    """Turn the categorical columns into integer codes, fitted on the training rows only.

    Trees split on thresholds, so they need no one-hot encoding and no scaling.
    A category that never appears in training gets -1. HistGradientBoosting treats
    negative codes as missing values.
    """
    X_train, X_other_list = group_rare_agents(X_train, X_other_list)
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        dtype=np.float64,
    )
    encoder.fit(X_train[CATEGORICAL].astype(str))

    def encode(frame):
        frame = frame.copy()
        frame[CATEGORICAL] = encoder.transform(frame[CATEGORICAL].astype(str))
        return frame.astype(np.float64)

    return encode(X_train), [encode(frame) for frame in X_other_list]


def load_tree_data(path="cleaned_hotel_bookings.csv", seed=42):
    """Load the cleaned data, split it exactly like the neural nets, and encode it for trees.

    Returns a dict with X_train, X_val, X_test (encoded DataFrames), y_train, y_val, y_test
    (class indices 0, 1, 2), and the raw X, y with the shared CV folds, for cv_folds_scores.
    """
    X, y = load_cleaned_xy(path)
    train_idx, val_idx, test_idx = stratified_split(X, y, seed=seed)
    X_train, (X_val, X_test) = encode_for_trees(
        X.iloc[train_idx], [X.iloc[val_idx], X.iloc[test_idx]]
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y.iloc[train_idx].to_numpy(),
        "y_val": y.iloc[val_idx].to_numpy(),
        "y_test": y.iloc[test_idx].to_numpy(),
        # raw data and the 5 folds that every method uses (test rows left out)
        "X_raw": X,
        "y_raw": y,
        "folds": cross_validation_folds(X, y, seed=seed),
    }


def categorical_mask(X):
    """True for every categorical column, as HistGradientBoosting expects."""
    return np.array([col in CATEGORICAL for col in X.columns])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_tree(seed=0, X=None, **params):
    """A single CART tree: the base learner of bagging and random forests."""
    defaults = {"class_weight": "balanced", "random_state": seed}
    return DecisionTreeClassifier(**{**defaults, **params})


def make_bagging(seed=0, X=None, n_estimators=200, **params):
    """Bagging: full trees on bootstrap samples, then averaged (soft voting).

    The same as a random forest with max_features = all features.
    """
    defaults = {"oob_score": True, "n_jobs": -1, "random_state": seed}
    return BaggingClassifier(
        estimator=make_tree(seed=seed),
        n_estimators=n_estimators,
        **{**defaults, **params},
    )


def make_random_forest(seed=0, X=None, n_estimators=300, **params):
    """Random forest: bagging plus a random subset of features at every split."""
    defaults = {
        "max_features": "sqrt",  # m = sqrt(p) decorrelates the trees
        "class_weight": "balanced",
        "oob_score": True,
        "n_jobs": -1,
        "random_state": seed,
    }
    return RandomForestClassifier(n_estimators=n_estimators, **{**defaults, **params})


def make_boosting(seed=0, X=None, **params):
    """Gradient boosting with histogram-binned features and native categorical splits.

    learning_rate = shrinkage lambda, max_iter = number of trees M,
    max_leaf_nodes = tree size (d splits = max_leaf_nodes - 1),
    l2_regularization = L2 penalty on the leaf values in the loss (explicit),
    early_stopping = stop adding trees when the validation loss stops improving (implicit).
    X (the encoded training data) tells it which columns are categorical.
    """
    defaults = {
        "loss": "log_loss",  # cross-entropy over a softmax, one tree per class per round
        "learning_rate": 0.1,
        "max_iter": 1000,
        "max_leaf_nodes": 31,
        "l2_regularization": 0.0,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 20,
        "scoring": "loss",
        "class_weight": "balanced",
        "categorical_features": categorical_mask(X),
        "random_state": seed,
    }
    return HistGradientBoostingClassifier(**{**defaults, **params})


# ---------------------------------------------------------------------------
# Cross-validation and tuning
# ---------------------------------------------------------------------------

def cv_folds_scores(make_model, X, y, folds, seed=0):
    """Train a new model on every shared fold and return one row of scores per fold.

    X, y are the raw cleaned data and folds come from cross_validation_folds, the same
    5 folds the transformer uses. The encoding is fitted again on each fold's training
    part, so nothing leaks from the fold's validation part.
    make_model(seed=..., X=...) must return an unfitted model.
    """
    rows = []
    for number, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train, (X_val,) = encode_for_trees(X.iloc[train_idx], [X.iloc[val_idx]])
        y_train, y_val = y.iloc[train_idx].to_numpy(), y.iloc[val_idx].to_numpy()
        model = make_model(seed=seed, X=X_train)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        train_f1 = f1_score(y_train, model.predict(X_train), average="macro")
        rows.append({"fold": number, "fit_time_s": fit_time, "train_f1": train_f1,
                     **evaluate(model, X_val, y_val)})
    return pd.DataFrame(rows).set_index("fold")


def cv_grid(make_model, grid, X, y, folds, seed=0):
    """Cross-validate every setting in grid (a list of dicts) on the shared folds.

    Returns one row per setting with mean and std of validation macro-F1 and the
    mean training macro-F1, so overfitting shows as a gap.
    """
    rows = []
    for params in grid:
        scores = cv_folds_scores(
            lambda seed, X: make_model(seed=seed, X=X, **params), X, y, folds, seed
        )
        result = {
            "val_f1_mean": scores["macro_f1"].mean(),
            "val_f1_std": scores["macro_f1"].std(),
            "train_f1_mean": scores["train_f1"].mean(),
            "fit_time_s": scores["fit_time_s"].mean(),
        }
        rows.append({**params, **result})
        print(params, f"val macro-F1 {result['val_f1_mean']:.3f} ± {result['val_f1_std']:.3f}")
    return pd.DataFrame(rows).sort_values("val_f1_mean", ascending=False)


# ---------------------------------------------------------------------------
# Final evaluation over several seeds
# ---------------------------------------------------------------------------

def evaluate(model, X, y):
    """Scores of a fitted model on one data set, plus the time to predict it."""
    start = time.perf_counter()
    pred = model.predict(X)
    predict_time = time.perf_counter() - start
    recalls = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        **{f"recall_{name}": r for name, r in zip(CLASSES, recalls)},
        "predict_time_s": predict_time,
    }


def seed_runs(make_model, X_train, y_train, X_eval, y_eval, seeds=(0, 1, 2, 3, 4)):
    """Train one model per seed and score it on X_eval.

    The split stays fixed; the seed changes the bootstrap samples, feature subsets
    and the early-stopping set. The spread over seeds gives the error bars.
    """
    rows = []
    for seed in seeds:
        model = make_model(seed=seed, X=X_train)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        rows.append({"seed": seed, "fit_time_s": fit_time, **evaluate(model, X_eval, y_eval)})
    return pd.DataFrame(rows)


def summarize(runs_by_model):
    """Mean ± std per model, from a dict {model name: seed_runs table}."""
    table = {
        name: runs.drop(columns="seed").agg(["mean", "std"]).T
        for name, runs in runs_by_model.items()
    }
    return pd.concat(table, axis=1).round(4)


# ---------------------------------------------------------------------------
# Curves for overfitting and regularization
# ---------------------------------------------------------------------------

def depth_curve(X_train, y_train, X_val, y_val, depths=range(1, 31), seed=0, **params):
    """Train and validation macro-F1 of a single tree for each max_depth."""
    rows = []
    for depth in depths:
        tree = make_tree(seed=seed, max_depth=depth, **params).fit(X_train, y_train)
        rows.append({
            "max_depth": depth,
            "train_f1": f1_score(y_train, tree.predict(X_train), average="macro"),
            "val_f1": f1_score(y_val, tree.predict(X_val), average="macro"),
        })
    return pd.DataFrame(rows)


def oob_curve(make_model, X_train, y_train, n_trees=(25, 50, 100, 200, 300, 500), seed=0):
    """Out-of-bag error as trees are added, for bagging or a random forest.

    warm_start keeps the trees already grown, so each step only adds new ones.
    """
    model = make_model(seed=seed, X=X_train, n_estimators=n_trees[0], warm_start=True)
    rows = []
    for n in n_trees:
        model.set_params(n_estimators=n)
        model.fit(X_train, y_train)
        rows.append({"n_estimators": n, "oob_error": 1 - model.oob_score_})
    return pd.DataFrame(rows)


def boosting_history(model):
    """Training and validation loss after every boosting round of a fitted model.

    Needs early_stopping=True and scoring="loss". sklearn stores the negative loss.
    """
    return pd.DataFrame({
        "round": np.arange(len(model.train_score_)),
        "train_loss": -model.train_score_,
        "val_loss": -model.validation_score_,
    })


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_train_val(table, x, train_col, val_col, ylabel, title, best="max"):
    """Train and validation curves on one axis, with the best validation point marked."""
    _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table[x], table[train_col], marker="o", label="Training")
    ax.plot(table[x], table[val_col], marker="o", label="Validation")
    best_row = table.loc[table[val_col].idxmax() if best == "max" else table[val_col].idxmin()]
    ax.axvline(best_row[x], color="grey", linestyle="--", linewidth=1)
    ax.set(title=title, xlabel=x, ylabel=ylabel)
    ax.legend()
    plt.show()


def plot_error_bars(runs_by_model, metric="macro_f1", title="Test macro-F1 over 5 seeds"):
    """One bar per model: mean over seeds, with the standard deviation as error bar."""
    names = list(runs_by_model)
    means = [runs_by_model[n][metric].mean() for n in names]
    stds = [runs_by_model[n][metric].std() for n in names]
    _, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, means, yerr=stds, capsize=6, color="#4C78A8")
    ax.set(title=title, ylabel=metric)
    ax.set_ylim(min(means) - 3 * max(stds) - 0.02, max(means) + 3 * max(stds) + 0.02)
    plt.show()


def plot_feature_importance(model, X_val, y_val, top=15, seed=0):
    """Permutation importance on the validation set: drop in macro-F1 when a column is shuffled.

    Unlike the impurity-based importance (MDI), it is not biased towards columns
    with many distinct values.
    """
    result = permutation_importance(
        model, X_val, y_val, scoring=SCORING, n_repeats=5, random_state=seed, n_jobs=-1
    )
    order = np.argsort(result.importances_mean)[-top:]
    _, ax = plt.subplots(figsize=(6, 5))
    ax.barh(X_val.columns[order], result.importances_mean[order],
            xerr=result.importances_std[order], color="#4C78A8")
    ax.set(title="Permutation importance (validation)", xlabel="Drop in macro-F1")
    plt.show()


def plot_calibration(model, X, y, n_bins=10):
    """Reliability diagram per class: predicted probability vs observed share.

    A calibrated model lies on the diagonal. Class weights usually push the
    predicted probabilities of the rare class up, so No-Show may lie below it.
    """
    proba = model.predict_proba(X)
    _, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Perfect")
    for k, name in enumerate(CLASSES):
        observed, predicted = calibration_curve(y == k, proba[:, k], n_bins=n_bins, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=name)
    ax.set(title="Calibration", xlabel="Predicted probability", ylabel="Observed share")
    ax.legend()
    plt.show()
