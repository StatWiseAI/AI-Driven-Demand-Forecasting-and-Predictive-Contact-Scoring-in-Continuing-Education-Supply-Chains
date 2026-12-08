"""
Feature engineering.

One function builds the feature matrix for both training and scoring, so the
two can never drift apart. The only difference is that training passes
leave-one-out overrides for the history features (see ``model/dataset.py``).

Every feature is a supply-chain concept expressed on contact data:

===================  =========================================================
feature              SCM analogy
===================  =========================================================
days_since_last      demand-signal recency
booking_count_12m    demand velocity
price_distance_norm  price-tier alignment
topic_affinity       product-family affinity
format_affinity      channel/format familiarity
hist_booked_rate     historical fill rate
hist_n_bookings      depth of the supplier relationship
industry_match       target-segment fit
location_match       geographic distribution fit
===================  =========================================================
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import DEFAULT_FORMAT_AFFINITY, FEATURES, RECENCY_MAX_DAYS

DEFAULT_GLOBAL_RATE = 0.1
_STOPWORDS = {"and", "the", "for", "with", "from", "und", "der", "die", "das",
              "für", "mit", "ein", "eine", "of", "in", "on", "at", "to"}


def active_feature_names() -> list[str]:
    """Names of the enabled features, in a stable order."""
    return [name for name, enabled in FEATURES.items() if enabled]


# ── Small helpers ────────────────────────────────────────────────────────
def _series(df: pd.DataFrame, column: str) -> pd.Series | None:
    return df[column] if column in df.columns else None


def _event_text(df: pd.DataFrame, column: str, default: str) -> pd.Series:
    """Per-row event text (training) or one constant value (scoring)."""
    series = _series(df, column)
    if series is None:
        return pd.Series(str(default or "").lower(), index=df.index)
    return series.astype(str).fillna("").str.strip().str.lower()


def _event_numeric(df: pd.DataFrame, column: str, default: float) -> pd.Series:
    series = _series(df, column)
    if series is None:
        return pd.Series(float(default or 0.0), index=df.index)
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _hist_column(df: pd.DataFrame, history: pd.DataFrame | None, column: str) -> pd.Series | None:
    """Look each contact up in the stored history."""
    if history is None or column not in getattr(history, "columns", []):
        return None
    if "id_key" not in df.columns:
        return None
    return df["id_key"].map(history[column])


def _keyword_match(df: pd.DataFrame, topics: pd.Series) -> np.ndarray:
    """Fallback affinity for contacts with no history: keyword overlap."""
    text = pd.Series([""] * len(df), index=df.index, dtype=object)
    for column in ("job_title", "industry"):
        series = _series(df, column)
        if series is not None:
            text = text + " " + series.astype(str).str.lower()

    text_values = [str(value) for value in text.to_numpy(dtype=object)]
    topics_arr = topics.to_numpy(dtype=object)
    out = np.zeros(len(df), dtype=float)
    for topic in pd.unique(topics):
        tokens = [t for t in re.split(r"[^a-z0-9]+", str(topic).lower())
                  if len(t) >= 3 and t not in _STOPWORDS]
        if not tokens:
            continue
        hits = np.array([any(token in value for token in tokens)
                         for value in text_values], dtype=bool)
        out[(topics_arr == topic) & hits] = 1.0
    return out


# ── Main entry point ─────────────────────────────────────────────────────
def build_features(
    df: pd.DataFrame,
    event: dict | None = None,
    history: pd.DataFrame | None = None,
    global_rate: float = DEFAULT_GLOBAL_RATE,
    overrides: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """
    Build the model feature matrix for ``df``.

    Args:
        df: contacts in the canonical schema. May also contain per-row event
            columns (``event_topic``, ``event_format``, ``event_price``,
            ``event_location``) as produced by the training join.
        event: event description used when ``df`` has no per-row event data.
        history: per-contact history table stored in the model artefact.
        global_rate: fallback conversion rate for contacts with no history.
        overrides: pre-computed columns (leave-one-out values during training).
    """
    event = dict(event or {})
    index = df.index
    features = pd.DataFrame(index=index)
    today = pd.Timestamp.now().normalize()

    # ① Recency ───────────────────────────────────────────────────────────
    dates = pd.to_datetime(_series(df, "last_booking_date"), errors="coerce") \
        if "last_booking_date" in df.columns else pd.Series(pd.NaT, index=index)
    hist_last = _hist_column(df, history, "last_booking")
    if hist_last is not None:
        dates = dates.fillna(pd.to_datetime(hist_last, errors="coerce"))
    days = (today - dates).dt.days
    features["days_since_last_booking"] = (
        pd.to_numeric(days, errors="coerce")
        .clip(lower=0, upper=RECENCY_MAX_DAYS * 1.5)
        .fillna(RECENCY_MAX_DAYS)
    )

    # ② Frequency ─────────────────────────────────────────────────────────
    counts = pd.to_numeric(_series(df, "booking_count_12m"), errors="coerce") \
        if "booking_count_12m" in df.columns else pd.Series(np.nan, index=index)
    hist_n = _hist_column(df, history, "n_bookings")
    if hist_n is not None:
        counts = counts.fillna(pd.to_numeric(hist_n, errors="coerce"))
    features["booking_count_12m"] = counts.fillna(0.0).clip(lower=0)

    # ③ Event context ─────────────────────────────────────────────────────
    ev_topic = _event_text(df, "event_topic", event.get("topic", ""))
    ev_format = _event_text(df, "event_format", event.get("format", ""))
    ev_location = _event_text(df, "event_location", event.get("location", "") or "")
    ev_price = _event_numeric(df, "event_price", float(event.get("price") or 0.0))

    # ④ Price alignment ───────────────────────────────────────────────────
    avg_price = pd.to_numeric(_series(df, "avg_booking_price"), errors="coerce") \
        if "avg_booking_price" in df.columns else pd.Series(np.nan, index=index)
    hist_price = _hist_column(df, history, "mean_price")
    if hist_price is not None:
        avg_price = avg_price.fillna(pd.to_numeric(hist_price, errors="coerce"))
    avg_price = avg_price.fillna(0.0)
    denominator = ev_price.where(ev_price > 0, 1.0)
    features["price_distance_norm"] = ((avg_price - ev_price).abs() / denominator).clip(upper=3.0)

    # ⑤ Topic affinity ────────────────────────────────────────────────────
    keyword_affinity = _keyword_match(df, ev_topic)
    if history is not None and "topics" in getattr(history, "columns", []) and "id_key" in df.columns:
        n_hist = pd.to_numeric(df["id_key"].map(history["n_bookings"]), errors="coerce").fillna(0.0)
        topic_dicts = df["id_key"].map(history["topics"])
        topic_counts = pd.Series(
            [float((d or {}).get(t, 0)) if isinstance(d, dict) else 0.0
             for d, t in zip(topic_dicts, ev_topic)],
            index=index,
        )
        affinity = (topic_counts / n_hist.where(n_hist > 0)).fillna(pd.Series(keyword_affinity, index=index))
    else:
        affinity = pd.Series(keyword_affinity, index=index)
    features["topic_affinity"] = affinity.clip(0, 1)

    # ⑥ Format affinity ───────────────────────────────────────────────────
    if history is not None and "formats" in getattr(history, "columns", []) and "id_key" in df.columns:
        n_hist = pd.to_numeric(df["id_key"].map(history["n_bookings"]), errors="coerce").fillna(0.0)
        format_dicts = df["id_key"].map(history["formats"])
        format_counts = pd.Series(
            [float((d or {}).get(f, 0)) if isinstance(d, dict) else 0.0
             for d, f in zip(format_dicts, ev_format)],
            index=index,
        )
        format_affinity = (format_counts / n_hist.where(n_hist > 0)).fillna(DEFAULT_FORMAT_AFFINITY)
    else:
        format_affinity = pd.Series(DEFAULT_FORMAT_AFFINITY, index=index)
    features["format_affinity"] = format_affinity.clip(0, 1)

    # ⑦ Historical conversion ─────────────────────────────────────────────
    hist_rate = _hist_column(df, history, "booked_rate")
    if hist_rate is not None:
        features["hist_booked_rate"] = pd.to_numeric(hist_rate, errors="coerce").fillna(global_rate)
    else:
        features["hist_booked_rate"] = float(global_rate)

    hist_bookings = _hist_column(df, history, "n_bookings")
    if hist_bookings is not None:
        features["hist_n_bookings"] = pd.to_numeric(hist_bookings, errors="coerce").fillna(
            features["booking_count_12m"]
        )
    else:
        features["hist_n_bookings"] = features["booking_count_12m"]

    # ⑧ Segment match ─────────────────────────────────────────────────────
    audience = [str(a).strip().lower() for a in (event.get("audience") or []) if str(a).strip()]
    industry = _series(df, "industry")
    if audience and industry is not None:
        values = industry.astype(str).str.lower().str.strip()

        def _matches(value: str) -> int:
            return int(any((a in value) or (value in a) for a in audience if value and a))

        features["industry_match"] = values.map(_matches).astype(float)
    else:
        features["industry_match"] = 0.0

    # ⑨ Geography ─────────────────────────────────────────────────────────
    contact_location = _series(df, "location")
    if contact_location is not None:
        values = contact_location.astype(str).str.lower().str.strip()
        features["location_match"] = (
            (values == ev_location) & (values != "") & (ev_location != "")
        ).astype(float)
    else:
        features["location_match"] = 0.0

    # ⑩ Caller-supplied columns (leave-one-out values during training) ────
    for name, values in (overrides or {}).items():
        array = np.asarray(values, dtype=float)
        if name in features.columns and array.shape[0] == len(features):
            features[name] = array

    features = features.reindex(columns=active_feature_names())
    return features.astype(float).fillna(0.0)
