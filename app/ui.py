"""Shared helpers for the Streamlit pages."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

import config


def bootstrap() -> Path:
    """Make the repository root importable from any page (Streamlit Cloud safe)."""
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def read_upload(uploaded) -> pd.DataFrame:
    """Read a Streamlit UploadedFile into a DataFrame (Excel or CSV, any encoding)."""
    name = getattr(uploaded, "name", "upload.csv").lower()
    raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), encoding="latin-1")


def show_report(report: dict, title: str = "Data check") -> None:
    """Render a loader report (mapping, infos, warnings)."""
    if not report:
        return
    warnings = report.get("warnings", [])
    infos = report.get("info", [])
    mapping = report.get("mapping", [])
    if infos and not warnings:
        for line in infos:
            st.caption(f"✓ {line}")
        return
    with st.expander(f"{title} — {len(warnings)} note(s)", expanded=bool(warnings)):
        for line in infos:
            st.markdown(f"- {line}")
        for line in warnings:
            st.markdown(f"- ⚠️ {line}")
        if mapping:
            st.caption("Detected columns: " + " · ".join(mapping))


def model_status() -> tuple[bool, str]:
    from pipeline import artifacts

    if artifacts.model_exists():
        try:
            bundle = artifacts.load_bundle()
            detail = bundle.trained_at or "unknown date"
            if bundle.metrics:
                detail += f" · AUC {bundle.metrics.get('auc', float('nan')):.3f}"
            return True, f"Model ready — {bundle.model_type}, trained {detail}"
        except Exception as exc:  # corrupt artefact
            return False, f"Model file present but unreadable: {exc}"
    return False, "No model yet"


def score_table(frame: pd.DataFrame, height: int = 420) -> None:
    """Show a scored contact table with a progress bar for the score."""
    columns = [c for c in ["rank", "contact_id", "name", "job_title", "industry",
                           "location", "score", "abc_tier", "history_matched"]
               if c in frame.columns]
    st.dataframe(
        frame[columns],
        width="stretch",
        hide_index=True,
        height=height,
        column_config={
            "score": st.column_config.ProgressColumn(
                "Score", min_value=0.0, max_value=1.0, format="%.3f"),
            "history_matched": st.column_config.CheckboxColumn("In history"),
            "rank": st.column_config.NumberColumn("#", width="small"),
        },
    )
