"""
Per-contact explanations of the score.

Exact TreeSHAP contributions are obtained directly from the boosting library
(``pred_contribs`` for XGBoost, ``pred_contrib`` for LightGBM), so the app
does not depend on the heavier ``shap`` package. If neither is available it
falls back to an importance-weighted deviation, clearly labelled as
approximate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.feature_engineer import build_features

FEATURE_LABELS = {
    "days_since_last_booking": "recency of last booking",
    "booking_count_12m": "booking velocity (12 months)",
    "price_distance_norm": "price-tier alignment",
    "topic_affinity": "topic affinity",
    "format_affinity": "format familiarity",
    "hist_booked_rate": "historical conversion rate",
    "hist_n_bookings": "relationship depth",
    "industry_match": "target-segment match",
    "location_match": "geographic match",
}


def contributions(model, features: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Return (contribution_matrix, method_label) with one value per feature."""
    columns = list(features.columns)

    try:
        import xgboost as xgb
        booster = model.get_booster()
        matrix = booster.predict(xgb.DMatrix(features, feature_names=columns),
                                 pred_contribs=True)
        return np.asarray(matrix)[:, :-1], "TreeSHAP"
    except Exception:
        pass

    try:
        matrix = model.predict(features, pred_contrib=True)
        matrix = np.asarray(matrix)
        if matrix.ndim == 3:
            matrix = matrix[:, 0, :]
        return matrix[:, :-1], "TreeSHAP"
    except Exception:
        pass

    try:
        import shap  # optional dependency
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(features)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, -1]
        return values, "TreeSHAP"
    except Exception:
        pass

    importance = np.asarray(getattr(model, "feature_importances_", np.ones(len(columns))),
                            dtype=float)
    centred = features.sub(features.mean()).to_numpy()
    scale = np.abs(centred).max(axis=0)
    scale[scale == 0] = 1.0
    return (centred / scale) * importance, "approximate"


def explain_batch(scored: pd.DataFrame, event: dict, bundle, n: int = 10) -> list[dict]:
    """Explain the top ``n`` rows of an already scored table."""
    if scored.empty:
        return []

    top = scored.head(n).copy()
    features = build_features(top, event, history=bundle.history,
                              global_rate=bundle.global_rate)
    names = list(bundle.feature_names)
    for name in names:
        if name not in features.columns:
            features[name] = 0.0
    features = features[names]

    matrix, method = contributions(bundle.model, features)

    results = []
    for position, (_, row) in enumerate(top.iterrows()):
        values = dict(zip(names, matrix[position].tolist()))
        ranked = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:3]
        parts = [
            f"{FEATURE_LABELS.get(name, name.replace('_', ' '))} "
            f"{'↑' if value > 0 else '↓'} ({value:+.2f})"
            for name, value in ranked
        ]
        results.append({
            "contact_id": row.get("contact_id", ""),
            "name": row.get("name", ""),
            "email": row.get("email", ""),
            "score": float(row.get("score", 0.0)),
            "abc_tier": row.get("abc_tier", "—"),
            "explanation": "Score driven by: " + "; ".join(parts) + ".",
            "contributions": values,
            "method": method,
        })
    return results
