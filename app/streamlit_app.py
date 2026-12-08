"""Home page — overview, model status and quick start."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

import config
from pipeline import artifacts

st.set_page_config(
    page_title="Continuing-Education Contact Scoring",
    page_icon="🎯",
    layout="wide",
)

with st.sidebar:
    st.markdown("### 🎯 Contact Scoring")
    st.caption("Demand forecasting for continuing-education marketing")
    st.divider()
    st.page_link("streamlit_app.py", label="Home", icon="🏠")
    st.page_link("pages/1_Upload_and_Score.py", label="1 · Upload & score", icon="📊")
    st.page_link("pages/2_Train_Model.py", label="2 · Train model", icon="🧠")
    st.page_link("pages/3_Evaluate_Model.py", label="3 · Evaluate model", icon="📈")
    st.divider()
    st.caption(
        "MSc Supply Chain Management thesis project\n\n"
        "*AI-Driven Demand Forecasting and Predictive Contact Scoring "
        "in Continuing Education Supply Chains*"
    )

st.title("🎯 Predictive contact scoring")
st.markdown(
    "Score an entire contact database against a new seminar or congress and get a "
    "ranked, ABC-classified call list — with the supply-chain logic that produced "
    "each score made explicit."
)

# ── Model status ─────────────────────────────────────────────────────────
left, right = st.columns([2, 1])
with left:
    ready = artifacts.model_exists()
    if ready:
        try:
            bundle = artifacts.load_bundle()
            metrics = bundle.metrics or {}
            st.success(
                f"Model ready — **{bundle.model_type}**, trained {bundle.trained_at} "
                f"on {bundle.n_rows:,} booking rows · holdout AUC "
                f"{metrics.get('auc', float('nan')):.3f}"
            )
        except Exception as exc:
            st.error(f"Model file exists but cannot be loaded: `{exc}`")
            ready = False
    else:
        st.warning("No model trained yet. Train one below, or on page ②.")

with right:
    if not ready and st.button("Train baseline model", type="primary", width="stretch"):
        with st.spinner("Training on the bundled sample data…"):
            try:
                from model.trainer import train
                _bundle, report = train(
                    bookings_source=config.SAMPLE_BOOKINGS_PATH,
                    contacts_source=config.SAMPLE_CONTACTS_PATH,
                    persist=True,
                )
                st.success(f"Model trained — holdout AUC {report.auc:.3f}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")

st.divider()

# ── Three steps ──────────────────────────────────────────────────────────
step1, step2, step3 = st.columns(3)
with step1:
    st.markdown("#### ① Train once")
    st.write(
        "Upload historical booking records (contact × event × attended) and a contact "
        "master file. The model learns which contact-event combinations convert."
    )
with step2:
    st.markdown("#### ② Score any event")
    st.write(
        "Describe a new event — topic, format, price, city, target audience — and every "
        "contact receives a booking probability, a rank and an ABC tier."
    )
with step3:
    st.markdown("#### ③ Evaluate")
    st.write(
        "Compare the model against an RFM heuristic and a recency rule: lift curve, "
        "precision@K, cost per booking and the ABC split."
    )

st.divider()

# ── SCM mapping ──────────────────────────────────────────────────────────
st.subheader("The SCM framework behind the features")
st.markdown(
    "Each feature is a supply-chain concept expressed on contact data. The same "
    "definition is used at training and scoring time — that is what makes the scores "
    "reproducible."
)
st.dataframe(
    pd.DataFrame({
        "SCM concept": [
            "Demand-signal recency",
            "Demand velocity (ABC-X)",
            "Price-tier alignment",
            "Product-family affinity",
            "Channel familiarity",
            "Historical fill rate",
            "Relationship depth",
            "Target-segment fit",
            "Regional distribution",
            "Safety-stock buffer",
        ],
        "Feature / parameter": [
            "days_since_last_booking",
            "booking_count_12m",
            "price_distance_norm",
            "topic_affinity",
            "format_affinity",
            "hist_booked_rate",
            "hist_n_bookings",
            "industry_match",
            "location_match",
            f"BUFFER_PERCENT = {config.BUFFER_PERCENT} %",
        ],
        "Business meaning": [
            "A silent contact is a weak demand signal",
            "Frequent bookers behave like fast-moving A-items",
            "A contact used to a different price point converts less",
            "People repeat topics more than they repeat formats' randomness",
            "Familiar delivery formats reduce friction",
            "Past conversion is the best available prior",
            "Long relationships carry more reliable demand",
            "Segment match is the marketing equivalent of a product fit",
            "Travel distance suppresses attendance",
            f"TOP_N × (1 + {config.BUFFER_PERCENT} %) contacts are returned",
        ],
    }),
    width="stretch",
    hide_index=True,
)

with st.expander("What data do I need?"):
    st.markdown(
        """
**contacts.csv** — one row per contact

`contact_id, name, email, job_title, industry, location, last_booking_date,
booking_count_12m, avg_booking_price`

**historical_bookings.csv** — one row per contact–event pair

`contact_id, event_topic, event_format, event_price, booked`

Optional booking columns: `event_date`, `event_location`.

- `booked` accepts `1/0`, `yes/no`, `true/false`, `ja/nein`, `attended`.
- Column names are detected automatically (English and German variants, plus common
  CRM exports). A manual override lives in `config.py`.
- **Both files must share the same contact IDs.** `C001` and `C0001` are matched
  automatically; `C001` and `K-77` are not. The app shows a join report before
  training so a mismatch is visible instead of silent.
"""
    )

with st.expander("Deploy on Streamlit Community Cloud"):
    st.markdown(
        """
1. Push this folder to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select the repository and set the main file to `app/streamlit_app.py`.
4. (Optional) In **Advanced settings → Secrets** add `ANTHROPIC_API_KEY = "sk-ant-…"`
   to enable Claude-powered free-text event parsing. Everything works without it.
5. Deploy. On first use the app trains a baseline model from the bundled sample data
   so the scoring page is usable immediately.
"""
    )

st.caption(
    "Bundled demo data: 500 contacts × 2,553 booking rows. It is synthetic — use your "
    "own export for real decisions."
)
