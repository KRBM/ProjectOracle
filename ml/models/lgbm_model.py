"""
LightGBM trainer with early stopping and optional Optuna hyperparameter search.
"""

from __future__ import annotations
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split


BASE_PARAMS = dict(
    objective        = "binary",
    metric           = ["binary_logloss", "auc"],
    n_estimators     = 2000,
    learning_rate    = 0.02,
    num_leaves       = 63,
    max_depth        = -1,
    min_child_samples= 100,
    feature_fraction = 0.7,
    bagging_fraction = 0.8,
    bagging_freq     = 5,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    verbose          = -1,
    n_jobs           = -1,
)


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str] | None = None,
    val_fraction: float = 0.1,
    params: dict | None = None,
) -> lgb.LGBMClassifier:
    p = {**BASE_PARAMS, **(params or {})}

    # Use the last val_fraction of the training set as a validation split
    # (temporal split, not random, to avoid leakage within the fold)
    split = int(len(X_train) * (1 - val_fraction))
    X_tr, X_val = X_train[:split], X_train[split:]
    y_tr, y_val = y_train[:split], y_train[split:]

    # Balance classes in training only
    pos = y_tr.sum()
    neg = len(y_tr) - pos
    scale = neg / pos if pos > 0 else 1.0
    p["scale_pos_weight"] = scale

    model = lgb.LGBMClassifier(**p)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
        feature_name=feature_names or "auto",
    )
    return model


def predict_proba(model: lgb.LGBMClassifier, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
