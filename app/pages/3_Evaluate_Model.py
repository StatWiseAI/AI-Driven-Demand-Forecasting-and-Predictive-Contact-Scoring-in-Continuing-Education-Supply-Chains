"""Holdout evaluation: model vs. RFM and recency baselines."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

import config
from agent.llm_client import KNOWN_TOPICS
from pipeline import artifacts
from pipeline.data_loader import load_bookings, load_contacts
from pipeline.schema import DataError

st.set_page_config(page_title="Evaluate model", page_icon="📈", layout="wide")
st.title("📈 Evaluate the model")
st.markdown(
    "Retrains on a holdout split and compares the model with the two SCM-inspired "
    "baselines used in the thesis: an RFM heuristic and a recency-only rule."
)

# ── Data source ──────────────────────────────────────────────────────────
source = st.radio("Data", ["Bundled sample data", "Upload my own files"], horizontal=True)

contacts_df = bookings_df = None
if source == "Bundled sample data":
    contacts_df = load_contacts(config.SAMPLE_CONTACTS_PATH)
    bookings_df = load_bookings(config.SAMPLE_BOOKINGS_PATH)
else:
    left, right = st.columns(2)
    with left:
        contacts_file = st.file_uploader("Contacts", type=["csv", "xlsx"], key="ec")
    with right:
        bookings_file = st.file_uploader("Historical bookings", type=["csv", "xlsx"], key="eb")
    if contacts_file is not None and bookings_file is not None:
        try:
            from app.ui import read_upload
            contacts_df = load_contacts(read_upload(contacts_file))
            bookings_df = load_bookings(read_upload(bookings_file))
        except DataError as exc:
            st.error(exc.as_text())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the files: {exc}")

st.divider()

# ── Reference event ──────────────────────────────────────────────────────
st.subheader("Reference event")
st.caption(
    "Scores are computed for this event. It only shifts the event-dependent features "
    "(price alignment, topic and format affinity, geography) — the model itself is fixed."
)
topics = sorted(set(KNOWN_TOPICS) | (
    set(bookings_df["event_topic"].dropna().astype(str)) if bookings_df is not None else set()))
row1 = st.columns(3)
with row1[0]:
    topic = st.selectbox("Topic", topics, index=topics.index("HR Management")
                         if "HR Management" in topics else 0)
    event_format = st.selectbox("Format", ["Seminar", "Congress", "E-Learning",
                                           "Workshop", "Other"])
with row1[1]:
    price = st.number_input("Price (€)", min_value=0, value=890, step=50)
    location = st.text_input("City", value="Frankfurt")
with row1[2]:
    audience = st.text_input("Target audience", value="HR Manager, Team Lead")
    online = st.checkbox("Online event")

event = {
    "topic": topic,
    "format": event_format,
    "price": float(price),
    "location": "" if online else location,
    "audience": [a.strip() for a in audience.split(",") if a.strip()],
    "online": online,
}

st.divider()

if not artifacts.model_exists():
    st.info("No trained model yet — evaluation trains its own holdout model, so you can "
            "run it directly. Page ② still creates the artefact used for scoring.")

if st.button("Run evaluation", type="primary",
             disabled=contacts_df is None or bookings_df is None):
    with st.spinner("Training and evaluating on a holdout split…"):
        try:
            from model.evaluator import evaluate
            result = evaluate(contacts_df, bookings_df, event)
            st.session_state["eval"] = result
        except DataError as exc:
            st.error(exc.as_text())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")

result = st.session_state.get("eval")
if result is not None:
    st.success(
        f"Holdout AUC **{result['auc']:.3f}** on {result['n_test']:,} booking rows "
        f"({result['test_positives']} attended). Random baseline = 0.500."
    )

    cards = st.columns(4)
    cards[0].metric("Model AUC", f"{result['auc']:.3f}")
    cards[1].metric("PR-AUC", f"{result['auc_pr']:.3f}",
                    help="Average precision — more informative than AUC when bookings "
                         "are rare.")
    cards[2].metric("RFM baseline AUC", f"{result['auc_rfm']:.3f}")
    cards[3].metric("Recency-rule AUC", f"{result['auc_recency']:.3f}")

    st.divider()
    st.subheader("Lift curve")
    st.plotly_chart(result["lift_fig"], width="stretch")
    st.caption(
        "The steeper the model line, the fewer contacts you need to reach the same share "
        "of bookers. A line on the diagonal means the ranking is no better than random."
    )

    st.subheader("Precision @ K")
    st.dataframe(result["precision_at_k"], width="stretch", hide_index=True)
    st.caption(
        "Precision @ K is the fill rate of the campaign: of the K highest-ranked contacts, "
        "how many actually book. 'Lift vs random' is the multiplier over contacting at random."
    )

    st.subheader(f"Cost per booking (€{config.COST_PER_CONTACT_EUR:.0f} per contact)")
    st.dataframe(result["roi_table"], width="stretch", hide_index=True)

    st.subheader("ROC curve")
    st.plotly_chart(result["roc_fig"], width="stretch")

    st.subheader("ABC segmentation of the contact base")
    tiers = st.columns(3)
    for column, (tier, values) in zip(tiers, result["abc_dist"].items()):
        column.metric(tier, f"{values['count']:,} contacts",
                      f"avg score {values['avg_score']:.3f}")
    st.caption(
        "A-tier contacts (top 20 % of scores) are the priority segment; C-tier contacts "
        "should be excluded from the campaign to reduce wasted outreach cost."
    )

    for note in result["warnings"]:
        st.warning(note)
