"""
Training entry point used by the UI, the CLI and the auto-bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import config
from model.dataset import build_training_matrix
from pipeline.artifacts import ModelBundle, active_model_path, save_bundle, utc_now
from pipeline.schema import DataError

MIN_ROWS = 40
MIN_PER_CLASS = 5


@dataclass
class TrainReport:
    auc: float
    auc_pr: float
    precision_at_10: float
    n_rows: int
    n_train: int
    n_test: int
    positive_rate: float
    n_contacts: int
    coverage: float
    model_type: str
    model_path: str
    trained_at: str
    test_size: float
    feature_names: list = field(default_factory=list)
    feature_importance: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def make_model(model_type: str, random_state: int, scale_pos_weight: float):
    """Instantiate the requested estimator."""
    try:
        if model_type == "xgboost":
            from xgboost import XGBClassifier
            params = dict(config.XGBOOST_PARAMS)
            return XGBClassifier(**params, random_state=random_state,
                                 scale_pos_weight=scale_pos_weight)
        if model_type == "lightgbm":
            from lightgbm import LGBMClassifier
            params = dict(config.LIGHTGBM_PARAMS)
            return LGBMClassifier(**params, random_state=random_state,
                                  scale_pos_weight=scale_pos_weight)
    except ImportError as exc:
        raise DataError(
            f"The '{model_type}' library is not installed: {exc}",
            "Run: pip install -r requirements.txt",
        ) from exc
    raise DataError(f"Unknown algorithm '{model_type}'. Use 'xgboost' or 'lightgbm'.")


def train(
    bookings_source,
    contacts_source,
    model_type: str | None = None,
    model_path: str | Path | None = None,
    test_size: float | None = None,
    random_state: int | None = None,
    persist: bool = True,
) -> tuple[ModelBundle, TrainReport]:
    """Train, evaluate on a holdout split, and (optionally) persist the model."""
    model_type = model_type or config.MODEL_TYPE
    test_size = float(test_size if test_size is not None else config.TEST_SIZE)
    random_state = int(random_state if random_state is not None else config.RANDOM_STATE)

    data = build_training_matrix(contacts_source, bookings_source)
    X, y = data.X, data.y

    if len(X) < MIN_ROWS:
        raise DataError(
            f"Only {len(X):,} booking rows link to the contact file — at least {MIN_ROWS} are needed.",
            "Upload the complete contact database that covers the booking records, "
            "or train on the bundled sample data (page ② → 'Use bundled sample data').",
            [f"Contacts in the file: {data.info['n_contacts']:,}",
             f"Booking rows: {data.info['n_rows']:,}"],
        )

    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives < MIN_PER_CLASS or negatives < MIN_PER_CLASS:
        raise DataError(
            f"The training data has {positives} positive and {negatives} negative rows.",
            f"At least {MIN_PER_CLASS} of each class are required. Upload more booking "
            "history so the model can learn both outcomes.",
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError as exc:  # too few samples per class for stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        data.warnings.append(f"Stratified split unavailable ({exc}); used a random split.")

    train_rate = float(y_train.mean()) if len(y_train) else 0.0
    scale_pos_weight = (1.0 - train_rate) / train_rate if train_rate > 0 else 1.0

    model = make_model(model_type, random_state, scale_pos_weight)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    try:
        auc = float(roc_auc_score(y_test, probabilities))
        auc_pr = float(average_precision_score(y_test, probabilities))
    except ValueError:
        auc = float("nan")
        auc_pr = float("nan")

    k = max(1, int(len(y_test) * 0.10))
    top_index = np.argsort(probabilities)[::-1][:k]
    precision_at_10 = float(np.asarray(y_test)[top_index].mean())

    importance = {}
    if hasattr(model, "feature_importances_"):
        importance = {name: float(value) for name, value in
                      zip(X.columns, model.feature_importances_)}

    bundle = ModelBundle(
        model=model,
        feature_names=list(X.columns),
        model_type=model_type,
        history=data.history,
        global_rate=data.global_rate,
        trained_at=utc_now(),
        metrics={"auc": round(auc, 4), "auc_pr": round(auc_pr, 4),
                 "precision_at_10": round(precision_at_10, 4)},
        n_rows=int(len(X)),
    )

    target = str(active_model_path())
    if persist:
        target = str(save_bundle(bundle, model_path))

    report = TrainReport(
        auc=auc, auc_pr=auc_pr, precision_at_10=precision_at_10,
        n_rows=len(X), n_train=len(X_train), n_test=len(X_test),
        positive_rate=float(y.mean()), n_contacts=data.info["n_contacts"],
        coverage=data.info["coverage"], model_type=model_type,
        model_path=target, trained_at=bundle.trained_at, test_size=test_size,
        feature_names=list(X.columns), feature_importance=importance,
        warnings=data.warnings,
    )
    return bundle, report
