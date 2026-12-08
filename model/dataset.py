"""
Builds the training matrix shared by the trainer and the evaluator.

Training rows are booking rows (one per contact-event pair). History features
are computed **leave-one-out** so a row never sees its own outcome — this is
what keeps the AUC honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DEFAULT_FORMAT_AFFINITY
from pipeline.data_loader import load_bookings, load_contacts, validate_join
from pipeline.feature_engineer import build_features
from pipeline.history import build_history
from pipeline.schema import DataError


@dataclass
class TrainingData:
    X: pd.DataFrame
    y: pd.Series
    merged: pd.DataFrame
    history: pd.DataFrame
    global_rate: float
    warnings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def build_training_matrix(contacts_source, bookings_source) -> TrainingData:
    """Join contacts and bookings and return (X, y) at booking-row level."""
    contacts = load_contacts(contacts_source)
    bookings = load_bookings(bookings_source)

    contact_report = contacts.attrs.get("report", {})
    booking_report = bookings.attrs.get("report", {})
    warnings = list(contact_report.get("warnings", [])) + list(booking_report.get("warnings", []))

    join = validate_join(contacts, bookings)
    if not join["matched_contacts"]:
        raise join["error"]

    if join["coverage"] < 0.5:
        missing_sample = ", ".join(map(str, join["unmatched_contacts_sample"])) or "—"
        raise DataError(
            f"Only {join['matched_rows']:,} of {join['booking_rows']:,} booking rows "
            f"({join['coverage']:.0%}) could be linked to the contacts file.",
            "Training on such a partial join would produce a model that only knows a "
            "small slice of your bookers.",
            [f"Contacts matched: {join['matched_contacts']:,} "
             f"of {join['booking_rows'] and bookings['id_key'].nunique():,} booking contacts",
             f"Booking IDs missing from the contacts file, e.g.: {missing_sample}",
             "Upload the complete contact database that covers the booking history."],
        )

    if join["coverage"] < 0.999:
        warnings.append(
            f"{join['booking_rows'] - join['matched_rows']:,} of {join['booking_rows']:,} "
            f"booking rows ({1 - join['coverage']:.0%}) reference contacts that are not in the "
            "contacts file. They are excluded from training. Upload the full contact database "
            "for a model that covers all bookers."
        )

    # Rename the contacts' own ID so the merge keeps a single 'contact_id'.
    contacts_for_merge = contacts.rename(columns={"contact_id": "contact_id_contact"})
    merged = bookings.merge(contacts_for_merge, on="id_key", how="inner", suffixes=("", "_c"))

    if merged.empty:
        raise DataError(
            "After joining the two files no rows remain.",
            "Check that the contact IDs in both files refer to the same people.",
        )

    history = build_history(bookings)
    global_rate = float(bookings["booked"].mean())

    # ── Leave-one-out history features ───────────────────────────────────
    n_total = merged["id_key"].map(history["n_bookings"]).astype(float).fillna(0.0)
    n_booked = merged["id_key"].map(history["n_booked"]).astype(float).fillna(0.0)
    n_loo = (n_total - 1.0).clip(lower=0.0)
    booked_loo = (n_booked - merged["booked"].astype(float)).clip(lower=0.0)

    rate_loo = (booked_loo / n_loo.where(n_loo > 0)).fillna(global_rate)

    topic = merged["event_topic"].astype(str).str.strip().str.lower()
    topic_dicts = merged["id_key"].map(history["topics"])
    topic_counts = np.array([
        float((d or {}).get(t, 0)) if isinstance(d, dict) else 0.0
        for d, t in zip(topic_dicts, topic)
    ])
    topic_affinity = np.divide(
        np.clip(topic_counts - 1.0, 0.0, None),
        n_loo.to_numpy(),
        out=np.zeros(len(merged)),
        where=n_loo.to_numpy() > 0,
    )

    event_format = merged["event_format"].astype(str).str.strip().str.lower()
    format_dicts = merged["id_key"].map(history["formats"])
    format_counts = np.array([
        float((d or {}).get(f, 0)) if isinstance(d, dict) else 0.0
        for d, f in zip(format_dicts, event_format)
    ])
    format_affinity = np.divide(
        np.clip(format_counts - 1.0, 0.0, None),
        n_loo.to_numpy(),
        out=np.full(len(merged), DEFAULT_FORMAT_AFFINITY),
        where=n_loo.to_numpy() > 0,
    )

    overrides = {
        "hist_booked_rate": rate_loo.to_numpy(),
        "hist_n_bookings": n_loo.to_numpy(),
        "topic_affinity": np.clip(topic_affinity, 0, 1),
        "format_affinity": np.clip(format_affinity, 0, 1),
    }

    X = build_features(
        merged,
        event={"audience": []},
        history=history,
        global_rate=global_rate,
        overrides=overrides,
    )
    y = merged["booked"].astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)

    info = {
        "n_rows": int(len(merged)),
        "n_contacts": int(merged["id_key"].nunique()),
        "coverage": float(join["coverage"]),
        "positive_rate": float(y.mean()) if len(y) else 0.0,
        "history_contacts": int(len(history)),
    }
    return TrainingData(X=X, y=y, merged=merged, history=history,
                        global_rate=global_rate, warnings=warnings, info=info)
