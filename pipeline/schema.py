"""
Column detection, ID harmonisation and typed coercion.

This module is the fix for the two failures that broke the earlier versions:

1. ``KeyError: 'contact_id'`` — the old loader renamed the contacts' ID
   column to ``id`` (because the config map was interpreted backwards) while
   the trainer still merged on ``contact_id``.
2. Silent zero-overlap joins — booking IDs like ``C0001`` and contact IDs
   like ``C001`` look similar but do not match, so every merged row became
   NaN and the model "trained" on nothing.

Both are handled here: every table is normalised to one canonical schema,
and IDs are compared through a stable key (``C001`` -> ``C1``).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import pandas as pd


class DataError(Exception):
    """A data problem that can be explained to the user in one sentence."""

    def __init__(self, message: str, hint: str | None = None,
                 details: List[str] | None = None):
        self.message = message
        self.hint = hint
        self.details = details or []
        super().__init__(message)

    def as_text(self) -> str:
        parts = [self.message]
        if self.hint:
            parts.append(self.hint)
        for d in self.details:
            parts.append(f"• {d}")
        return "\n\n".join(parts)


# ── Canonical schemas ────────────────────────────────────────────────────
CONTACT_FIELDS = [
    "contact_id", "name", "email", "job_title", "industry", "location",
    "last_booking_date", "booking_count_12m", "avg_booking_price",
]
BOOKING_FIELDS = [
    "contact_id", "event_topic", "event_format", "event_price", "booked",
    "event_date", "event_location",
]

REQUIRED_CONTACTS = ["contact_id"]
REQUIRED_BOOKINGS = ["contact_id", "event_topic", "event_price", "booked"]

#: Accepted aliases (English + German + common CRM exports).
ALIASES: Dict[str, Dict[str, List[str]]] = {
    "contacts": {
        "contact_id": ["contact_id", "contactid", "contact id", "id", "customer_id",
                       "customerid", "kunden_id", "kundennummer", "kontakt_id",
                       "kontaktid", "contact_key", "contact_no", "contact_number",
                       "kontaktnummer", "crm_id"],
        "name": ["name", "full_name", "fullname", "contact_name", "contactname",
                 "vorname_nachname", "kunde", "kontaktname", "display_name"],
        "email": ["email", "e_mail", "mail", "email_address", "emailaddress",
                  "e-mail", "mail_address"],
        "job_title": ["job_title", "jobtitle", "job title", "position", "title",
                      "role", "rolle", "funktion", "berufsbezeichnung", "seniority"],
        "industry": ["industry", "branche", "sector", "industry_sector",
                     "industrysegment", "industry_segment", "wirtschaftszweig",
                     "vertical"],
        "location": ["location", "city", "stadt", "ort", "region", "standort",
                     "town", "contact_city"],
        "last_booking_date": ["last_booking_date", "lastbookingdate", "last_booking",
                              "last_event_date", "letzte_buchung", "last_purchase_date",
                              "last_order_date", "last_activity_date"],
        "booking_count_12m": ["booking_count_12m", "booking_count", "bookings_12m",
                              "bookingcount12m", "anzahl_buchungen", "num_bookings",
                              "bookings_last_12m", "booking_frequency", "frequency",
                              "purchase_count"],
        "avg_booking_price": ["avg_booking_price", "average_booking_price", "avg_price",
                              "avg_ticket", "average_price", "durchschnittspreis",
                              "avg_booking_value", "mean_price", "average_order_value"],
    },
    "bookings": {
        "contact_id": ["contact_id", "contactid", "contact id", "id", "customer_id",
                       "customerid", "kunden_id", "kundennummer", "kontakt_id",
                       "kontaktid", "crm_id"],
        "event_topic": ["event_topic", "topic", "eventtopic", "thema", "event_name",
                        "course_topic", "seminar_topic", "topic_name",
                        "veranstaltungsthema", "product"],
        "event_format": ["event_format", "format", "eventformat", "veranstaltungsformat",
                         "delivery_format", "modality", "event_type"],
        "event_price": ["event_price", "price", "eventprice", "preis", "fee",
                        "ticket_price", "kursgebuehr", "event_fee", "amount"],
        "booked": ["booked", "attended", "label", "target", "gebucht",
                   "teilgenommen", "converted", "is_booked", "booking_status",
                   "outcome", "response"],
        "event_date": ["event_date", "date", "start_date", "veranstaltungsdatum",
                       "event_start", "booking_date", "purchase_date"],
        "event_location": ["event_location", "event_city", "venue_city",
                           "veranstaltungsort", "event_place", "venue"],
    },
}

_TRUE = {"1", "1.0", "true", "t", "yes", "y", "ja", "j", "attended", "booked",
         "won", "converted", "teilgenommen", "gebucht"}
_FALSE = {"0", "0.0", "false", "f", "no", "n", "nein", "did not attend",
          "not attended", "lost", "cancelled", "canceled", "no-show", "noshow"}


def clean_header(value) -> str:
    """Normalise a header for comparison: 'Contact ID' / 'contactID' -> 'contactid'."""
    s = str(value).replace("\ufeff", "").strip()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve_columns(df: pd.DataFrame, kind: str,
                    overrides: Dict[str, str] | None = None
                    ) -> Tuple[Dict[str, str], List[str]]:
    """
    Map canonical field names to the columns actually present in ``df``.

    Returns ``(mapping, unmapped_columns)``. Matching order:
    explicit override -> exact alias -> conservative substring match.
    """
    aliases = ALIASES[kind]
    present = {}
    for col in df.columns:
        present.setdefault(clean_header(col), col)

    overrides = {k: v for k, v in (overrides or {}).items() if v}
    mapping: Dict[str, str] = {}
    used: set = set()

    for canonical in aliases:
        target = overrides.get(canonical)
        if target and target in df.columns:
            mapping[canonical] = target
            used.add(target)
            continue

        for alias in aliases[canonical]:
            key = clean_header(alias)
            if key in present and present[key] not in used:
                mapping[canonical] = present[key]
                used.add(present[key])
                break
        else:
            # Conservative containment: only on reasonably long keys.
            best, best_len = None, 0
            for key, col in present.items():
                if col in used or len(key) < 5:
                    continue
                for alias in aliases[canonical]:
                    akey = clean_header(alias)
                    if len(akey) >= 5 and (akey in key or key in akey):
                        if len(akey) > best_len:
                            best, best_len = col, len(akey)
            if best is not None:
                mapping[canonical] = best
                used.add(best)

    unmapped = [c for c in df.columns if c not in used]
    return mapping, unmapped


def apply_schema(df: pd.DataFrame, kind: str,
                 overrides: Dict[str, str] | None = None) -> pd.DataFrame:
    """Rename ``df`` to canonical column names, keeping unmapped columns as-is."""
    mapping, unmapped = resolve_columns(df, kind, overrides)
    out = df.rename(columns={v: k for k, v in mapping.items()}).copy()

    # If two source columns collapsed onto one canonical name, keep the first.
    out = out.loc[:, ~out.columns.duplicated()]

    required = REQUIRED_CONTACTS if kind == "contacts" else REQUIRED_BOOKINGS
    missing = [c for c in required if c not in out.columns]
    if missing:
        detected = ", ".join(map(str, df.columns[:12])) or "(none)"
        raise DataError(
            f"Could not find the required column(s): {', '.join(missing)}.",
            "Rename the column in your file, or map it explicitly in config.py "
            f"(CONTACT_COLUMNS / BOOKING_COLUMNS).",
            [f"Columns detected in your file: {detected}",
             "See data/ for correctly formatted example files."],
        )
    out.attrs["unmapped"] = unmapped
    return out


def normalise_id(value) -> str:
    """
    Stable comparison key for contact IDs.

    'C001' and 'C0001' both become 'C1', 'c-001 ' becomes 'C1',
    numeric IDs read from Excel as '1.0' become '1'.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    s = re.sub(r"[\s\-_/]", "", s).upper()
    m = re.fullmatch(r"([A-Z]*)(0*)(\d+)", s)
    if m:
        return f"{m.group(1)}{int(m.group(3))}"
    return s


def add_id_key(df: pd.DataFrame, column: str = "contact_id") -> pd.DataFrame:
    """Attach the normalised join key used everywhere internally."""
    df = df.copy()
    df["id_key"] = df[column].map(normalise_id)
    return df


def coerce_booked(series: pd.Series) -> pd.Series:
    """Convert assorted yes/no, true/false, 1/0 encodings to 0/1 (NaN if invalid)."""
    def _one(value):
        if pd.isna(value):
            return None
        if isinstance(value, (bool,)):
            return int(value)
        if isinstance(value, (int, float)):
            if float(value) == 1.0:
                return 1
            if float(value) == 0.0:
                return 0
            return None
        s = str(value).strip().lower()
        if s in _TRUE:
            return 1
        if s in _FALSE:
            return 0
        # numeric strings such as "1" / "0.0"
        try:
            f = float(s.replace(",", "."))
        except ValueError:
            return None
        if f == 1.0:
            return 1
        if f == 0.0:
            return 0
        return None

    return series.map(_one).astype("Float64")
