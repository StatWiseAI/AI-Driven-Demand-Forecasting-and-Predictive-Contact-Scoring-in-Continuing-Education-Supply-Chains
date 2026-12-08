"""Upload a contact database, describe an event, score and export."""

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
from agent.llm_client import llm_available, parse_event
from pipeline import artifacts
from pipeline.data_loader import load_contacts
from pipeline.explainer import explain_batch
from pipeline.scorer import score_contacts, select_output_columns
from pipeline.schema import DataError

st.set_page_config(page_title="Upload & score", page_icon="📊", layout="wide")

# ── Model ────────────────────────────────────────────────────────────────
bundle, trained_now, model_error = None, False, None
try:
    bundle, trained_now = artifacts.ensure_model()
except Exception as exc:  # noqa: BLE001 - surfaced to the user
    model_error = exc

st.title("📊 Upload & score")
st.markdown("Score your contact database against a new event.")

if trained_now:
    st.info(
        "No model existed yet, so a baseline model was trained on the bundled sample "
        "data. Train on your own history on page ② for production scores."
    )
if model_error is not None:
    st.error(f"Scoring is unavailable: {model_error}")
    st.stop()

status_left, status_right = st.columns(2)
status_left.success(
    f"Model: {bundle.model_type} · trained {bundle.trained_at} · "
    f"{bundle.n_rows:,} booking rows"
)
status_right.info(
    f"Free-text parsing: {'Claude enabled' if llm_available() else 'rule-based (no API key)'}"
)

st.divider()

# ── 1 · Contacts ─────────────────────────────────────────────────────────
st.subheader("① Contact database")
uploaded = st.file_uploader(
    "Contacts (CSV or Excel)", type=["csv", "xlsx", "xls"],
    help="contact_id, name, email, job_title, industry, location, "
         "last_booking_date, booking_count_12m, avg_booking_price",
)

if uploaded is not None:
    try:
        from app.ui import read_upload
        raw = read_upload(uploaded)
        contacts = load_contacts(raw)
    except DataError as exc:
        st.error(exc.as_text())
        contacts = None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the contacts file: {exc}")
        contacts = None

    if contacts is not None:
        st.session_state["contacts"] = contacts
        st.session_state["contacts_name"] = uploaded.name
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Contacts", f"{len(contacts):,}")
        m2.metric("With history", f"{int(contacts['id_key'].isin(bundle.history.index).sum()):,}"
                  if bundle.history is not None else "—")
        m3.metric("Avg bookings (12 m)",
                  f"{contacts['booking_count_12m'].mean():.1f}"
                  if "booking_count_12m" in contacts else "—")
        m4.metric("File", uploaded.name[:18])

        report = contacts.attrs.get("report", {})
        if report.get("warnings"):
            with st.expander(f"Data notes ({len(report['warnings'])})"):
                for line in report["warnings"]:
                    st.markdown(f"- ⚠️ {line}")
                for line in report.get("mapping", []):
                    st.caption(line)
        with st.expander("Preview — first 5 rows"):
            st.dataframe(contacts.head(5), width="stretch", hide_index=True)

contacts = st.session_state.get("contacts")
if contacts is None:
    st.caption("Upload a file to continue.")

st.divider()

# ── 2 · Event ────────────────────────────────────────────────────────────
st.subheader("② Describe the event")
tab_form, tab_text = st.tabs(["Structured form", "Free text"])

with tab_form:
    fc1, fc2 = st.columns(2)
    with fc1:
        topic = st.text_input("Topic *", value="HR Management", key="topic_input")
        event_format = st.selectbox(
            "Format", ["Seminar", "Congress", "E-Learning", "Workshop", "Other"], key="fmt_input")
        price = st.number_input("Price (€)", min_value=0, value=890, step=50, key="price_input")
    with fc2:
        location = st.text_input("City", value="Frankfurt", key="loc_input")
        audience_raw = st.text_input(
            "Target audience (comma-separated)", value="HR Manager, Team Lead",
            key="aud_input")
        online = st.checkbox("Online event", key="online_input")

    st.session_state["event"] = {
        "topic": topic.strip(),
        "format": event_format,
        "price": float(price),
        "location": "" if online else location.strip(),
        "audience": [a.strip() for a in audience_raw.split(",") if a.strip()],
        "online": bool(online),
    }

with tab_text:
    description = st.text_area(
        "Event description",
        placeholder="Two-day HR management seminar in Frankfurt, 890 EUR, aimed at "
                    "HR managers and team leads.",
        height=90,
    )
    if st.button("Parse description", disabled=not description.strip()):
        parsed = parse_event(description)
        parsed["topic"] = parsed.get("topic") or "HR Management"
        st.session_state["event"] = parsed
        st.success(f"Parsed with {parsed.get('source', 'rules')}.")
        st.json(parsed)
    st.caption(
        "The rule-based parser works without an API key; with `ANTHROPIC_API_KEY` set, "
        "Claude is used and falls back to the rules on any error."
    )

event = st.session_state.get("event", {})
if event.get("topic"):
    st.caption(
        f"Scoring for **{event['topic']}** · {event.get('format', '—')} · "
        f"€{event.get('price', 0):,.0f} · {event.get('location') or ('online' if event.get('online') else '—')}"
    )
else:
    st.warning("Enter a topic before scoring.")

st.divider()

# ── 3 · Score ────────────────────────────────────────────────────────────
st.subheader("③ Score and export")
controls1, controls2, controls3 = st.columns([1, 1, 1])
with controls1:
    top_n = st.number_input("Contacts to return", min_value=10, value=config.TOP_N,
                            step=100)
with controls2:
    want_explanations = st.checkbox(
        f"Explain top {config.TOP_N_EXPLANATIONS}",
        help="Exact TreeSHAP contributions per contact, computed on demand.",
    )
with controls3:
    st.metric("Safety buffer", f"{config.BUFFER_PERCENT} %",
              help="Returned list = contacts × (1 + buffer).")

buffer_n = int(top_n * (1 + config.BUFFER_PERCENT / 100))
ready = contacts is not None and bool(event.get("topic"))

if not ready:
    st.info("Upload contacts and enter an event topic to enable scoring.")

if st.button("Score contacts", type="primary", disabled=not ready):
    with st.spinner("Scoring…"):
        try:
            scored = score_contacts(contacts, event, bundle=bundle)
            st.session_state["scored"] = scored
            st.session_state["scored_event"] = event
            st.session_state["explanations"] = []
            if want_explanations:
                st.session_state["explanations"] = explain_batch(
                    scored, event, bundle, n=config.TOP_N_EXPLANATIONS)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scoring failed: {exc}")

scored = st.session_state.get("scored")
if scored is not None and not scored.empty:
    result = scored.head(buffer_n)
    metrics = st.columns(5)
    metrics[0].metric("Contacts returned", f"{len(result):,}")
    metrics[1].metric("Top score", f"{result['score'].max():.3f}")
    metrics[2].metric("Median score", f"{result['score'].median():.3f}")
    metrics[3].metric("A-tier", f"{int((result['abc_tier'] == 'A').sum()):,}")
    metrics[4].metric("No history", f"{int((~result['history_matched']).sum()):,}",
                      help="Contacts the model has never seen. They are scored from "
                           "the contact master data only.")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        tiers = result["abc_tier"].value_counts().reindex(["A", "B", "C"]).fillna(0)
        figure = go.Figure(go.Bar(
            x=tiers.index, y=tiers.values,
            marker_color=["#1f5fa9", "#e07b39", "#94a3b8"],
            text=tiers.values.astype(int), textposition="outside",
        ))
        figure.update_layout(title="ABC segmentation of the returned list",
                             xaxis_title="Tier", yaxis_title="Contacts", height=320,
                             margin=dict(l=40, r=20, t=55, b=40))
        st.plotly_chart(figure, width="stretch")
    with chart_right:
        histogram = go.Figure(go.Histogram(x=result["score"], nbinsx=40,
                                           marker_color="#1f5fa9"))
        histogram.update_layout(title="Score distribution", xaxis_title="Booking probability",
                                yaxis_title="Contacts", height=320,
                                margin=dict(l=40, r=20, t=55, b=40))
        st.plotly_chart(histogram, width="stretch")

    from app.ui import score_table
    st.markdown("#### Ranked call list")
    score_table(result, height=460)

    export = result[select_output_columns(result)].copy()
    label = (event.get("topic") or "event").replace(" ", "_")[:30]
    st.download_button(
        "⬇️ Download scored list (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"scored_{label}_{len(export)}.csv",
        mime="text/csv",
        type="primary",
    )

    explanations = st.session_state.get("explanations") or []
    if explanations:
        st.divider()
        st.subheader("Why these contacts scored highest")
        st.caption(
            "Contributions are exact TreeSHAP values from the trained booster "
            "(positive = pushed the score up)."
        )
        for item in explanations:
            heading = (f"**{item['name'] or item['contact_id']}** · "
                       f"score {item['score']:.3f} · tier {item['abc_tier']}")
            with st.expander(heading):
                st.markdown(item["explanation"])
                values = item["contributions"]
                ordered = sorted(values.items(), key=lambda pair: pair[1])
                figure = go.Figure(go.Bar(
                    x=[v for _, v in ordered],
                    y=[k.replace("_", " ") for k, _ in ordered],
                    orientation="h",
                    marker_color=["#b23a3a" if v < 0 else "#1f5fa9" for _, v in ordered],
                ))
                figure.update_layout(title="Feature contributions",
                                     xaxis_title="Impact on booking probability",
                                     height=260, margin=dict(l=10, r=10, t=40, b=25))
                st.plotly_chart(figure, width="stretch")
else:
    st.caption("Scores appear here after you press the button.")
