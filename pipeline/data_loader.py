"""
Loading, cleaning and validating contact / booking tables.

Every loader returns a DataFrame in the canonical schema
(``pipeline.schema``) and attaches a human-readable report to
``df.attrs["report"]`` so the UI can explain exactly what happened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from config import CONTACT_COLUMNS, BOOKING_COLUMNS
from pipeline.schema import (
    DataError, add_id_key, apply_schema, coerce_booked, resolve_columns,
)


# ── Reading ──────────────────────────────────────────────────────────────
def _read_any(source: Any) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()

    path = Path(source)
    if not path.exists():
        raise DataError(f"File not found: {path.name}.")

    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        # utf-8-sig strips the BOM that Excel adds to German CSV exports.
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix in (".db", ".sqlite", ".sqlite3"):
        import sqlalchemy as sa
        with sa.create_engine(f"sqlite:///{path}").connect() as conn:
            tables = sa.inspect(conn).get_table_names()
            table = "contacts" if "contacts" in tables else (tables[0] if tables else "")
            if not table:
                raise DataError("The SQLite file contains no tables.")
            return pd.read_sql(f'SELECT * FROM "{table}"', conn)
    raise DataError(
        f"Unsupported file type '{suffix}'.",
        "Upload a .csv or .xlsx file (SQLite .db is also supported).",
    )


# ── Cleaning helpers ─────────────────────────────────────────────────────
def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": "", "None": "", "NaT": ""})
    return df


def _empty_report() -> Dict[str, List[str]]:
    return {"info": [], "warnings": [], "mapping": []}


def _missing_optional(df: pd.DataFrame, fields: List[str], defaults: Dict[str, Any],
                      report: Dict) -> pd.DataFrame:
    for field in fields:
        if field not in df.columns:
            df[field] = defaults[field]
            report["warnings"].append(
                f"Column '{field}' not found — using {defaults[field]!r}. "
                "Related features will be weaker."
            )
    return df


# ── Contacts ─────────────────────────────────────────────────────────────
def load_contacts(source: Any, overrides: Dict[str, str] | None = None) -> pd.DataFrame:
    """Load a contact master file into the canonical schema."""
    raw = _read_any(source)
    if raw.empty:
        raise DataError("The contacts file contains no rows.")

    df = apply_schema(raw, "contacts", overrides or CONTACT_COLUMNS)
    report = _empty_report()
    mapping, _ = resolve_columns(raw, "contacts", overrides or CONTACT_COLUMNS)
    report["mapping"] = [f"{k} ← '{v}'" for k, v in mapping.items()]

    df = _missing_optional(
        df,
        ["name", "email", "job_title", "industry", "location",
         "last_booking_date", "booking_count_12m", "avg_booking_price"],
        {"name": "", "email": "", "job_title": "", "industry": "",
         "location": "", "last_booking_date": pd.NaT,
         "booking_count_12m": 0.0, "avg_booking_price": 0.0},
        report,
    )

    df = _strip_strings(df)
    df["last_booking_date"] = pd.to_datetime(df["last_booking_date"], errors="coerce")
    for col in ("booking_count_12m", "avg_booking_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0)

    df = add_id_key(df)
    blank = int((df["id_key"] == "").sum())
    if blank:
        before = len(df)
        df = df[df["id_key"] != ""].copy()
        report["warnings"].append(f"{before - len(df)} row(s) without a contact ID were dropped.")

    duplicated = int(df["id_key"].duplicated().sum())
    if duplicated:
        df = df.drop_duplicates("id_key", keep="first").copy()
        report["warnings"].append(f"{duplicated} duplicate contact ID(s) removed (first kept).")

    if df.empty:
        raise DataError(
            "No usable contacts after cleaning.",
            "Check that the ID column is not empty in every row.",
        )

    report["info"].append(f"{len(df):,} contacts loaded, {len(df.columns) - 1} fields available.")
    df.attrs["report"] = report
    return df


# ── Bookings ─────────────────────────────────────────────────────────────
def load_bookings(source: Any, overrides: Dict[str, str] | None = None) -> pd.DataFrame:
    """Load historical booking rows into the canonical schema."""
    raw = _read_any(source)
    if raw.empty:
        raise DataError("The bookings file contains no rows.")

    df = apply_schema(raw, "bookings", overrides or BOOKING_COLUMNS)
    report = _empty_report()

    before = len(df)
    df["booked"] = coerce_booked(df["booked"])
    invalid = int(df["booked"].isna().sum())
    if invalid:
        df = df[df["booked"].notna()].copy()
        report["warnings"].append(
            f"{invalid} booking row(s) dropped: 'booked' was neither 0/1 nor yes/no."
        )
    df["booked"] = df["booked"].astype(int)

    df["event_price"] = pd.to_numeric(df["event_price"], errors="coerce")
    bad_price = int(df["event_price"].isna().sum())
    if bad_price:
        df["event_price"] = df["event_price"].fillna(0.0)
        report["warnings"].append(f"{bad_price} booking row(s) had no valid price — set to 0.")

    df = _missing_optional(
        df,
        ["event_format", "event_date", "event_location"],
        {"event_format": "Unknown", "event_date": pd.NaT, "event_location": ""},
        report,
    )
    df["event_topic"] = df["event_topic"].astype(str).str.strip()
    df["event_format"] = df["event_format"].astype(str).str.strip().replace({"": "Unknown"})
    df["event_location"] = df["event_location"].astype(str).str.strip().replace({"": ""})

    df = _strip_strings(df)
    df["booked"] = pd.to_numeric(df["booked"], errors="coerce").fillna(0).astype(int)
    df["event_price"] = pd.to_numeric(df["event_price"], errors="coerce").fillna(0.0)
    df["event_date"] = pd.to_datetime(df.get("event_date"), errors="coerce")

    df = add_id_key(df)
    empty_ids = int((df["id_key"] == "").sum())
    if empty_ids:
        df = df[df["id_key"] != ""].copy()
        report["warnings"].append(f"{empty_ids} booking row(s) without a contact ID were dropped.")

    if df.empty:
        raise DataError(
            "No usable booking rows after cleaning.",
            "Check the 'booked' column: it must contain 0/1 (or yes/no).",
        )

    rate = float(df["booked"].mean())
    report["info"].append(
        f"{len(df):,} booking rows loaded for {df['id_key'].nunique():,} contacts "
        f"(conversion rate {rate:.1%})."
    )
    if len(df) != before:
        report["info"].append(f"{before - len(df):,} row(s) removed during cleaning.")
    if df["booked"].nunique() < 2:
        report["warnings"].append(
            "All booking rows have the same outcome — a model cannot learn from one class."
        )
    df.attrs["report"] = report
    return df


# ── Join diagnostics ─────────────────────────────────────────────────────
def validate_join(contacts: pd.DataFrame, bookings: pd.DataFrame) -> Dict[str, Any]:
    """
    Describe how well the two files link. Used by the UI *before* training so
    ID mismatches are visible instead of silently producing an empty join.
    """
    contact_keys = set(contacts["id_key"])
    booking_keys = set(bookings["id_key"])
    matched_keys = booking_keys & contact_keys
    matched_rows = int(bookings["id_key"].isin(contact_keys).sum())
    unmatched_keys = booking_keys - contact_keys

    sample_missing = sorted(unmatched_keys)[:5]
    sample_contacts = sorted(contact_keys)[:5]

    rows_total = len(bookings)
    coverage = matched_rows / rows_total if rows_total else 0.0

    result = {
        "contacts": len(contacts),
        "booking_rows": rows_total,
        "matched_rows": matched_rows,
        "coverage": coverage,
        "matched_contacts": len(matched_keys),
        "unmatched_contacts_sample": sample_missing,
        "contacts_sample": sample_contacts,
        "ok": coverage >= 0.5 and len(matched_keys) > 0,
    }
    if not matched_keys:
        result["error"] = DataError(
            "The contacts file and the bookings file share no contact IDs.",
            "Both files must identify the same people. IDs such as 'C001' and "
            "'C0001' are matched automatically, but 'C001' and 'K-77' are not.",
            [f"IDs in the bookings file, e.g.: {', '.join(map(str, sample_missing)) or '—'}",
             f"IDs in the contacts file, e.g.: {', '.join(map(str, sample_contacts)) or '—'}",
             "Tip: export both files from the same CRM using the same ID field."],
        )
    return result
