"""
Optional Claude layer.

Nothing in the app requires an API key: free-text event descriptions are parsed
with a deterministic rule-based parser, and every LLM call is wrapped so a
missing key, an invalid model name or a network error simply degrades to the
rule-based result instead of crashing the page.
"""

from __future__ import annotations

import json
import os
import re

import config

FORMAT_KEYWORDS = {
    "workshop": "Workshop",
    "seminar": "Seminar",
    "congress": "Congress",
    "conference": "Congress",
    "kongress": "Congress",
    "e-learning": "E-Learning",
    "elearning": "E-Learning",
    "online": "E-Learning",
    "webinar": "E-Learning",
    "training": "Workshop",
}

KNOWN_TOPICS = [
    "Supply Chain", "Logistics", "SAP S/4HANA", "Project Management",
    "Leadership", "HR Management", "Finance", "Marketing",
    "IT & Digitalisation", "Legal & Compliance", "Controlling",
    "Procurement", "Sustainability", "Data Analytics", "Change Management",
]


def api_key() -> str | None:
    """Key from the environment or from Streamlit secrets — never raises."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    try:
        import streamlit as st
        value = st.secrets.get("ANTHROPIC_API_KEY")  # type: ignore[attr-defined]
        return str(value).strip() if value else None
    except Exception:
        return None


def llm_available() -> bool:
    if not config.USE_LLM or not api_key():
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except Exception:
        return False


# ── Rule-based parser (always available) ─────────────────────────────────
def parse_event_rules(text: str) -> dict:
    """Extract topic / format / price / location / audience with regexes."""
    lowered = (text or "").lower()

    price = 0.0
    price_match = (re.search(r"(\d[\d.,]{1,7})\s*(?:€|eur|euro)", lowered)
                   or re.search(r"(?:€|eur|euro)\s*(\d[\d.,]{1,7})", lowered))
    if price_match:
        raw = price_match.group(1).replace(".", "").replace(",", ".")
        try:
            price = float(raw)
        except ValueError:
            price = 0.0

    event_format = "Seminar"
    for keyword, value in FORMAT_KEYWORDS.items():
        if keyword in lowered:
            event_format = value
            break

    location = ""
    location_match = re.search(
        r"\bin\s+([A-ZÄÖÜ][\wÄÖÜäöüß\-]+(?:\s+[A-ZÄÖÜ][\wÄÖÜäöüß\-]+)?)", text or "")
    if location_match:
        location = location_match.group(1).split(",")[0].strip()

    audience: list[str] = []
    audience_match = re.search(
        r"(?:aimed at|targeting|for)\s+([^.;]+)", lowered)
    if audience_match:
        chunk = re.split(r"\s+(?:in|at|on)\s+", audience_match.group(1))[0]
        audience = [part.strip(" .") for part in re.split(r",| and | und |/", chunk)
                    if part.strip(" .") and len(part.strip(" .")) > 2]

    topic = ""
    for candidate in KNOWN_TOPICS:
        if candidate.lower() in lowered:
            topic = candidate
            break
    if not topic:
        topic_match = re.search(r"^([^,.;]+?)\s+(?:seminar|congress|conference|workshop|"
                                r"training|webinar|in)\b", text or "", re.IGNORECASE)
        if topic_match:
            topic = topic_match.group(1).strip().title()

    return {
        "topic": topic,
        "format": event_format,
        "price": price,
        "location": location,
        "audience": audience[:6],
        "online": any(word in lowered for word in ("online", "webinar", "e-learning", "virtual")),
        "source": "rules",
    }


# ── Optional Claude parser ───────────────────────────────────────────────
def parse_event_llm(text: str) -> dict | None:
    """Ask Claude for structured JSON; return None on any failure."""
    if not llm_available():
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key())
        message = client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=config.LLM_MAX_TOKENS,
            system=(
                "You extract event parameters from a description. Reply with JSON only, "
                'keys: topic (string), format (Seminar|Congress|E-Learning|Workshop|Other), '
                "price (number, EUR), location (string), audience (array of job titles), "
                "online (boolean). Use empty values when unknown."
            ),
            messages=[{"role": "user", "content": text}],
        )
        raw = "".join(block.text for block in message.content if getattr(block, "text", ""))
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        parsed.setdefault("format", "Seminar")
        parsed.setdefault("price", 0.0)
        parsed.setdefault("location", "")
        parsed.setdefault("audience", [])
        parsed.setdefault("online", False)
        parsed["price"] = float(parsed.get("price") or 0.0)
        parsed["audience"] = [str(a) for a in parsed.get("audience") or []][:6]
        parsed["source"] = "claude"
        return parsed
    except Exception:
        return None


def parse_event(text: str) -> dict:
    """Best available parse: Claude when configured, rules otherwise."""
    return parse_event_llm(text) or parse_event_rules(text)
