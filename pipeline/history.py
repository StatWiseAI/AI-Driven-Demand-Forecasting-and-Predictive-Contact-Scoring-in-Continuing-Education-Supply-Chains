"""
Per-contact booking history.

The history table is built once at training time, stored inside the model
artefact, and reused at scoring time. This is what lets a *new* event be
scored with features the contacts file alone cannot provide (topic and format
affinity, historical conversion rate).
"""

from __future__ import annotations

import pandas as pd


def build_history(bookings: pd.DataFrame) -> pd.DataFrame:
    """Aggregate booking rows per contact (index = normalised contact id)."""
    if bookings.empty:
        raise ValueError("Cannot build a history from an empty booking table.")

    df = bookings.copy()
    if "event_date" in df.columns:
        df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")

    grouped = df.groupby("id_key", sort=False)
    history = pd.DataFrame({
        "n_bookings": grouped.size().astype(float),
        "n_booked": grouped["booked"].sum().astype(float),
        "mean_price": grouped["event_price"].mean().astype(float),
    })
    history["last_booking"] = (
        grouped["event_date"].max() if "event_date" in df.columns else pd.NaT
    )
    history["topics"] = grouped["event_topic"].apply(_counts)
    history["formats"] = grouped["event_format"].apply(_counts)
    history["booked_rate"] = (history["n_booked"] / history["n_bookings"]).clip(0, 1)
    return history.sort_index()


def _counts(series: pd.Series) -> dict:
    counts = series.astype(str).str.strip().str.lower().value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def last_booking_series(history: pd.DataFrame | None) -> pd.Series | None:
    """Return the history's last-booking dates, or None if unavailable."""
    if history is None or "last_booking" not in getattr(history, "columns", []):
        return None
    return pd.to_datetime(history["last_booking"], errors="coerce")
