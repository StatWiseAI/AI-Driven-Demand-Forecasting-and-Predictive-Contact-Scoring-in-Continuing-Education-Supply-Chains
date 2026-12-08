"""
Holdout evaluation: ML model vs. the SCM-inspired baselines (RFM, recency).

The evaluation retrains a fresh model on a stratified split, so the reported
AUC/lift numbers are honest for the data you upload — they are not the scores
of a model that already saw those rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import config
from model.dataset import build_training_matrix
from model.trainer import make_model
from pipeline.data_loader import load_contacts
from pipeline.scorer import score_contacts
from pipeline.schema import DataError

MIN_ROWS = 40


def evaluate(contacts_source, bookings_source, event: dict,
             model_type: str | None = None, test_size: float | None = None,
             random_state: int | None = None) -> dict:
    model_type = model_type or config.MODEL_TYPE
    test_size = float(test_size if test_size is not None else config.TEST_SIZE)
    random_state = int(random_state if random_state is not None else config.RANDOM_STATE)

    data = build_training_matrix(contacts_source, bookings_source)
    X, y, merged = data.X, data.y, data.merged.reset_index(drop=True)
    if len(X) < MIN_ROWS:
        raise DataError(
            f"Only {len(X):,} booking rows are available for evaluation — at least {MIN_ROWS} are needed.",
            "Upload the full contact database that covers the booking records, or use the "
            "bundled sample data.",
        )
    if y.nunique() < 2:
        raise DataError("The booking data contains only one outcome class.",
                        "At least a few attended and a few not-attended records are required.")

    try:
        X_tr, X_te, y_tr, y_te, m_tr, m_te = train_test_split(
            X, y, merged, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te, m_tr, m_te = train_test_split(
            X, y, merged, test_size=test_size, random_state=random_state
        )

    train_rate = float(y_tr.mean())
    model = make_model(model_type, random_state,
                       (1 - train_rate) / train_rate if train_rate > 0 else 1.0)
    model.fit(X_tr, y_tr)
    scores = model.predict_proba(X_te)[:, 1]

    if y_te.nunique() < 2:
        raise DataError(
            "The holdout split contains only one outcome class, so AUC cannot be computed.",
            "Increase the test size or upload more booking history.",
        )

    auc = float(roc_auc_score(y_te, scores))
    auc_pr = float(average_precision_score(y_te, scores))

    rfm = _rfm(m_te)
    recency = _recency(m_te)
    baseline_auc = float(roc_auc_score(y_te, rfm)) if len(np.unique(rfm)) > 1 else float("nan")

    return {
        "auc": auc,
        "auc_pr": auc_pr,
        "auc_rfm": baseline_auc,
        "auc_recency": float(roc_auc_score(y_te, recency)) if len(np.unique(recency)) > 1 else float("nan"),
        "n": int(len(y)),
        "n_test": int(len(y_te)),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "test_positives": int(y_te.sum()),
        "lift_fig": _lift_figure(y_te, scores, rfm, recency),
        "roc_fig": _roc_figure(y_te, scores),
        "precision_at_k": _precision_table(y_te, scores, rfm, recency),
        "roi_table": _roi_table(y_te, scores),
        "abc_dist": _abc_from_contacts(contacts_source, event) or _abc_from_scores(scores),
        "model_type": model_type,
        "warnings": data.warnings,
    }


# ── Baselines ────────────────────────────────────────────────────────────
def _rfm(df: pd.DataFrame) -> np.ndarray:
    now = pd.Timestamp.now()
    dates = pd.to_datetime(df.get("last_booking_date"), errors="coerce")
    recency = 1 - (now - dates).dt.days.fillna(config.RECENCY_MAX_DAYS) \
        .clip(upper=config.RECENCY_MAX_DAYS) / config.RECENCY_MAX_DAYS
    frequency = pd.to_numeric(df.get("booking_count_12m", 0), errors="coerce").fillna(0)
    monetary = pd.to_numeric(df.get("avg_booking_price", 0), errors="coerce").fillna(0)
    f_norm = frequency / frequency.max() if frequency.max() > 0 else frequency
    m_norm = monetary / monetary.max() if monetary.max() > 0 else monetary
    score = 0.4 * recency.to_numpy() + 0.4 * f_norm.to_numpy() + 0.2 * m_norm.to_numpy()
    return np.nan_to_num(score, nan=0.0)


def _recency(df: pd.DataFrame) -> np.ndarray:
    """Recency-only rule: the more recent the last booking, the higher the score."""
    now = pd.Timestamp.now()
    dates = pd.to_datetime(df.get("last_booking_date"), errors="coerce")
    days = (now - dates).dt.days.fillna(config.RECENCY_MAX_DAYS) \
        .clip(upper=config.RECENCY_MAX_DAYS)
    return (1 - days / config.RECENCY_MAX_DAYS).to_numpy()


# ── Figures & tables ─────────────────────────────────────────────────────
def _lift_figure(y: pd.Series, ml: np.ndarray, rfm: np.ndarray,
                 recency: np.ndarray) -> go.Figure:
    figure = go.Figure()
    total = float(np.sum(y)) or 1.0
    share = np.arange(1, len(y) + 1) / len(y) * 100
    y_arr = np.asarray(y)

    for values, label, colour, dash in [
        (ml, "ML model", "#1f5fa9", "solid"),
        (rfm, "RFM heuristic", "#e07b39", "dot"),
        (recency, "Recency rule", "#4c9a68", "dash"),
    ]:
        cumulative = y_arr[np.argsort(values)[::-1]].cumsum() / total * 100
        figure.add_trace(go.Scatter(x=share, y=cumulative, name=label,
                                    line=dict(color=colour, width=2.2, dash=dash)))
    figure.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random",
                                line=dict(color="#94a3b8", width=1, dash="longdash")))
    figure.update_layout(
        title="Cumulative gain — share of all bookers reached",
        xaxis_title="% of contacts contacted (ranked by score)",
        yaxis_title="% of actual bookers reached",
        height=420, legend=dict(x=0.04, y=0.96, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=60, r=20, t=55, b=50),
    )
    return figure


def _roc_figure(y: pd.Series, scores: np.ndarray) -> go.Figure:
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ML model (AUC {auc:.3f})",
                                line=dict(color="#1f5fa9", width=2.4)))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random",
                                line=dict(color="#94a3b8", width=1, dash="dash")))
    figure.update_layout(title="ROC curve (holdout)", xaxis_title="False positive rate",
                         yaxis_title="True positive rate", height=380,
                         margin=dict(l=60, r=20, t=55, b=45),
                         legend=dict(x=0.6, y=0.1))
    return figure


def _precision_table(y: pd.Series, ml: np.ndarray, rfm: np.ndarray,
                     recency: np.ndarray) -> pd.DataFrame:
    n = len(y)
    base = float(np.mean(y))
    rows = []
    for fraction in config.EVAL_K_FRACTIONS:
        k = max(1, int(n * fraction))

        def precision(values: np.ndarray) -> float:
            return float(np.asarray(y)[np.argsort(values)[::-1][:k]].mean())

        rows.append({
            "Top K": f"{int(fraction * 100)} % ({k:,} contacts)",
            "Random": f"{base:.1%}",
            "Recency": f"{precision(recency):.1%}",
            "RFM": f"{precision(rfm):.1%}",
            "ML model": f"{precision(ml):.1%}",
            "Lift vs random": f"{precision(ml) / base:.1f}×" if base > 0 else "—",
        })
    return pd.DataFrame(rows)


def _roi_table(y: pd.Series, scores: np.ndarray) -> pd.DataFrame:
    n = len(y)
    base = float(np.mean(y))
    cost_per = config.COST_PER_CONTACT_EUR
    rows = []
    for fraction in config.EVAL_K_FRACTIONS:
        k = int(n * fraction)
        if k <= 0:
            continue
        precision = float(np.asarray(y)[np.argsort(scores)[::-1][:k]].mean())
        cost = k * cost_per
        bookings = k * precision
        cpb_model = cost / bookings if bookings > 0 else float("inf")
        cpb_random = cost_per / base if base > 0 else float("inf")
        rows.append({
            "Contacts": f"{k:,}",
            "Expected bookings": f"{bookings:.0f}",
            "Outreach cost": f"€{cost:,.0f}",
            "Cost / booking (model)": "—" if np.isinf(cpb_model) else f"€{cpb_model:,.0f}",
            "Cost / booking (random)": "—" if np.isinf(cpb_random) else f"€{cpb_random:,.0f}",
            "Saving vs random": "—" if np.isinf(cpb_model) or np.isinf(cpb_random)
                                else f"{(1 - cpb_model / cpb_random) * 100:.0f} %",
        })
    return pd.DataFrame(rows)


def _abc_from_contacts(contacts_source, event: dict) -> dict | None:
    """Deployed model's ABC split over the uploaded contact base (if trainable)."""
    try:
        contacts = load_contacts(contacts_source)
        scored = score_contacts(contacts, event)
        return _abc_from_scores(scored["score"].to_numpy())
    except Exception:
        return None


def _abc_from_scores(scores: np.ndarray) -> dict:
    ordered = np.sort(np.asarray(scores, dtype=float))[::-1]
    n = len(ordered)
    a = int(n * config.ABC_THRESHOLDS["A"])
    b = int(n * config.ABC_THRESHOLDS["B"])
    def block(start: int, end: int) -> dict:
        block_scores = ordered[start:end]
        return {"count": int(end - start),
                "avg_score": float(block_scores.mean()) if len(block_scores) else 0.0}
    return {"A (top 20 %)": block(0, a),
            "B (next 30 %)": block(a, b),
            "C (bottom 50 %)": block(b, n)}
