"""Train the scoring model from historical booking data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from pipeline import artifacts
from pipeline.data_loader import load_bookings, load_contacts, validate_join
from pipeline.schema import DataError

st.set_page_config(page_title="Train model", page_icon="🧠", layout="wide")
st.title("🧠 Train the scoring model")
st.markdown(
    "The model learns from historical booking rows — one row per contact and event, "
    "with `booked = 1` when the contact attended. Training takes a few seconds."
)

# ── Data source ──────────────────────────────────────────────────────────
source = st.radio(
    "Training data",
    ["Bundled sample data", "Upload my own files"],
    horizontal=True,
)

contacts_df = bookings_df = None

if source == "Bundled sample data":
    with st.spinner("Loading sample data…"):
        contacts_df = load_contacts(config.SAMPLE_CONTACTS_PATH)
        bookings_df = load_bookings(config.SAMPLE_BOOKINGS_PATH)
    st.caption(
        f"{len(contacts_df):,} contacts · {len(bookings_df):,} booking rows · "
        f"{bookings_df['booked'].mean():.1%} conversion"
    )
else:
    col_left, col_right = st.columns(2)
    with col_left:
        contacts_file = st.file_uploader("Contacts (CSV or Excel)",
                                         type=["csv", "xlsx", "xls"], key="tc")
    with col_right:
        bookings_file = st.file_uploader("Historical bookings (CSV or Excel)",
                                         type=["csv", "xlsx", "xls"], key="tb")

    if contacts_file is not None and bookings_file is not None:
        try:
            from app.ui import read_upload
            contacts_df = load_contacts(read_upload(contacts_file))
            bookings_df = load_bookings(read_upload(bookings_file))
        except DataError as exc:
            st.error(exc.as_text())
            contacts_df = bookings_df = None
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the files: {exc}")
            contacts_df = bookings_df = None

# ── Join diagnostics before training ─────────────────────────────────────
if contacts_df is not None and bookings_df is not None:
    dialogs = st.columns(4)
    dialogs[0].metric("Contacts", f"{len(contacts_df):,}")
    dialogs[1].metric("Booking rows", f"{len(bookings_df):,}")
    dialogs[2].metric("Conversion", f"{bookings_df['booked'].mean():.1%}")

    try:
        join = validate_join(contacts_df, bookings_df)
        dialogs[3].metric("Rows linked", f"{join['coverage']:.0%}")
        if join["coverage"] < 0.999:
            st.warning(
                f"{join['booking_rows'] - join['matched_rows']:,} booking rows point to "
                "contacts that are not in the contacts file. They will be excluded from "
                "training — upload the full contact database for complete coverage."
            )
        with st.expander("Column mapping and data notes"):
            st.write("**Contacts** — " + " · ".join(
                contacts_df.attrs.get("report", {}).get("mapping", [])))
            st.write("**Bookings** — " + " · ".join(
                bookings_df.attrs.get("report", {}).get("mapping", [])))
            for note in (contacts_df.attrs.get("report", {}).get("warnings", [])
                         + bookings_df.attrs.get("report", {}).get("warnings", [])):
                st.markdown(f"- ⚠️ {note}")
    except DataError as exc:
        st.error(exc.as_text())
        contacts_df = bookings_df = None

st.divider()

# ── Settings ─────────────────────────────────────────────────────────────
settings = st.columns(3)
with settings[0]:
    model_type = st.selectbox("Algorithm", ["xgboost", "lightgbm"],
                              help="Both are gradient-boosted trees; XGBoost is the default.")
with settings[1]:
    test_size = st.slider("Holdout fraction", 0.10, 0.40, float(config.TEST_SIZE), 0.05,
                          help="Share of booking rows held back to measure AUC.")
with settings[2]:
    st.metric("Features", str(sum(config.FEATURES.values())),
              help="Recency, velocity, price alignment, topic/format affinity, "
                   "historical conversion, relationship depth, segment and geography.")

can_train = contacts_df is not None and bookings_df is not None
if not can_train:
    st.info("Choose a data source to enable training.")

if st.button("Train model", type="primary", disabled=not can_train):
    progress = st.progress(0, text="Preparing data…")
    try:
        from model.trainer import train

        progress.progress(30, text="Building features…")
        bundle, report = train(
            bookings_source=bookings_df,
            contacts_source=contacts_df,
            model_type=model_type,
            model_path=artifacts.active_model_path(),
            test_size=test_size,
        )
        progress.progress(100, text="Done")
        st.session_state["train_report"] = report
        st.session_state.pop("scored", None)   # invalidate old scores
        st.session_state.pop("explanations", None)
        st.success(f"Model trained — holdout AUC **{report.auc:.3f}**.")
    except DataError as exc:
        progress.empty()
        st.error(exc.as_text())
    except Exception as exc:  # noqa: BLE001
        progress.empty()
        st.error(f"Training failed: {exc}")

report = st.session_state.get("train_report")
if report is not None:
    st.divider()
    st.subheader("Holdout results")
    cards = st.columns(5)
    cards[0].metric("AUC-ROC", f"{report.auc:.3f}")
    cards[1].metric("Precision @ top 10 %", f"{report.precision_at_10:.1%}")
    cards[2].metric("Training rows", f"{report.n_train:,}")
    cards[3].metric("Test rows", f"{report.n_test:,}")
    cards[4].metric("Conversion rate", f"{report.positive_rate:.1%}")

    st.caption(
        f"Trained on {report.n_rows:,} booking rows from {report.n_contacts:,} contacts "
        f"· {report.model_type} · saved to `{report.model_path}`."
    )

    if report.feature_importance:
        ordered = dict(sorted(report.feature_importance.items(), key=lambda pair: pair[1]))
        figure = go.Figure(go.Bar(
            x=list(ordered.values()), y=[k.replace("_", " ") for k in ordered],
            orientation="h", marker_color="#1f5fa9",
        ))
        figure.update_layout(title="Feature importance", xaxis_title="Importance",
                             height=340, margin=dict(l=20, r=20, t=55, b=35))
        st.plotly_chart(figure, width="stretch")

    for note in report.warnings:
        st.warning(note)

    st.info(
        "The model is active immediately — page ① will use it. Re-training replaces the "
        "previous artefact."
    )

# ── Guidance ─────────────────────────────────────────────────────────────
with st.expander("How to read the AUC — and what is realistic"):
    st.dataframe(
        pd.DataFrame({
            "AUC": ["0.50 – 0.60", "0.60 – 0.70", "0.70 – 0.80", "0.80 – 0.90", "0.90 +"],
            "Meaning": [
                "No better than random — check the data, not the code",
                "Weak signal — better than random, limited use",
                "Good — a real improvement over an RFM baseline",
                "Strong — deployable for campaign prioritisation",
                "Suspicious — verify there is no target leakage",
            ],
        }),
        width="stretch", hide_index=True,
    )
    st.caption(
        "AUC around 0.5 on the bundled sample data is expected: it is synthetic and its "
        "outcomes carry almost no relation to contact attributes. Real booking exports "
        "usually land between 0.65 and 0.80."
    )

with st.expander("Why the ID columns matter"):
    st.markdown(
        """
Training joins the two files on the contact ID. The app compares IDs through a
normalised key, so `C001`, `C0001` and `c-1` all match. It cannot guess that
`C001` and `K-77` are the same person — if the join report shows few linked rows,
export both files from the same CRM field.
"""
    )
