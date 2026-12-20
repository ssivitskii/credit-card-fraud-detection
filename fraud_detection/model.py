"""Training, evaluation and scoring of the fraud detection models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import FEATURES, TARGET, load_data, time_split

DEFAULT_MODEL_PATH = Path("models/fraud_model.joblib")
RANDOM_STATE = 42
N_BOOTSTRAP = 1000
BASELINE = "logistic_regression"


def build_models() -> dict[str, BaseEstimator]:
    log_amount = ColumnTransformer(
        [("log_amount", FunctionTransformer(np.log1p), ["Amount"])], remainder="passthrough"
    )
    return {
        BASELINE: make_pipeline(
            log_amount, StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ),
        # Early stopping is off: its random 10% split holds only a few dozen frauds and stops
        # after ~10 iterations. Without regularization the leaves blow up on this imbalance.
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            l2_regularization=1.0,
            min_samples_leaf=50,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }


def best_f1_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Probability threshold with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def bootstrap_ap(
    y: np.ndarray, proba: np.ndarray, baseline: np.ndarray | None = None, seed: int = RANDOM_STATE
) -> np.ndarray:
    """Bootstrap the average precision of `proba`, or its gain over `baseline` on the same rows."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        value = average_precision_score(y[idx], proba[idx])
        if baseline is not None:
            value -= average_precision_score(y[idx], baseline[idx])
        values.append(value)
    return np.array(values)


@dataclass
class TrainResult:
    model_name: str
    model: BaseEstimator
    threshold: float
    split_sizes: dict[str, tuple[int, int]]  # split -> (rows, frauds)
    val_ap: dict[str, float]
    val_gain_ci: tuple[float, float]  # 95% CI of boosting AP minus baseline AP on validation
    test_ap: float
    test_ap_ci: tuple[float, float]
    test_roc_auc: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_confusion: np.ndarray


def train(df: pd.DataFrame | None = None) -> TrainResult:
    """Fit on the oldest 60% of transactions, choose the model and threshold on the next 20%,
    and report metrics once on the newest 20%."""
    df = load_data() if df is None else df
    train_df, val_df, test_df = time_split(df)
    X_train, y_train = train_df[list(FEATURES)], train_df[TARGET].to_numpy()
    X_val, y_val = val_df[list(FEATURES)], val_df[TARGET].to_numpy()
    X_test, y_test = test_df[list(FEATURES)], test_df[TARGET].to_numpy()

    models = build_models()
    val_proba = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_proba[name] = model.predict_proba(X_val)[:, 1]
    val_ap = {name: average_precision_score(y_val, p) for name, p in val_proba.items()}

    # The more complex model replaces the baseline only if its validation gain is clearly above noise.
    challenger = next(name for name in models if name != BASELINE)
    gain = bootstrap_ap(y_val, val_proba[challenger], baseline=val_proba[BASELINE])
    gain_ci = tuple(np.percentile(gain, [2.5, 97.5]))
    chosen = challenger if gain_ci[0] > 0 else BASELINE

    model = models[chosen]
    threshold = best_f1_threshold(y_val, val_proba[chosen])
    test_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (test_proba >= threshold).astype(int)

    return TrainResult(
        model_name=chosen,
        model=model,
        threshold=threshold,
        split_sizes={
            name: (len(part), int(part[TARGET].sum()))
            for name, part in (("train", train_df), ("validation", val_df), ("test", test_df))
        },
        val_ap=val_ap,
        val_gain_ci=gain_ci,
        test_ap=average_precision_score(y_test, test_proba),
        test_ap_ci=tuple(np.percentile(bootstrap_ap(y_test, test_proba), [2.5, 97.5])),
        test_roc_auc=roc_auc_score(y_test, test_proba),
        test_precision=precision_score(y_test, y_pred, zero_division=0),
        test_recall=recall_score(y_test, y_pred),
        test_f1=f1_score(y_test, y_pred),
        test_confusion=confusion_matrix(y_test, y_pred, labels=[0, 1]),
    )


def save(result: TrainResult, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": result.model_name, "model": result.model, "threshold": result.threshold}, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m fraud_detection train` first.")
    return joblib.load(path)


def score(bundle: dict, transactions: pd.DataFrame) -> pd.DataFrame:
    """Return the fraud probability and the flag at the saved threshold for each transaction."""
    missing = [name for name in FEATURES if name not in transactions.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = transactions[list(FEATURES)]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature columns must contain only finite numbers")
    if (X["Amount"] < 0).any():
        raise ValueError("Amount must be non-negative")

    proba = bundle["model"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {"fraud_probability": proba, "is_fraud": (proba >= bundle["threshold"]).astype(int)},
        index=transactions.index,
    )
