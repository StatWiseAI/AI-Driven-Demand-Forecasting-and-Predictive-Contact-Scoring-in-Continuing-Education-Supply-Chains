"""End-to-end smoke test — no Streamlit, no browser.

    python scripts/smoke_test.py
    python scripts/smoke_test.py --contacts my_contacts.csv --bookings my_bookings.csv

Exits non-zero if any stage fails, so it can gate a deployment.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def _check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        raise AssertionError(label)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contacts", default=str(config.SAMPLE_CONTACTS_PATH))
    parser.add_argument("--bookings", default=str(config.SAMPLE_BOOKINGS_PATH))
    parser.add_argument("--model-out", default=str(ROOT / "artifacts" / "smoke_model.pkl"))
    args = parser.parse_args()

    from model.evaluator import evaluate
    from model.trainer import train
    from pipeline.data_loader import load_bookings, load_contacts, validate_join
    from pipeline.explainer import explain_batch
    from pipeline.scorer import score_contacts

    contacts = load_contacts(args.contacts)
    bookings = load_bookings(args.bookings)
    _check("contacts loaded", len(contacts) > 0, f"{len(contacts):,} rows")
    _check("bookings loaded", len(bookings) > 0, f"{len(bookings):,} rows")
    _check("canonical contact schema", "contact_id" in contacts.columns
           and "id_key" in contacts.columns)

    join = validate_join(contacts, bookings)
    _check("join has matches", join["matched_contacts"] > 0,
           f"{join['matched_contacts']:,} contacts, {join['coverage']:.0%} of rows")

    bundle, report = train(args.bookings, args.contacts,
                           model_path=args.model_out, persist=True)
    _check("training runs", len(report.feature_names) > 0,
           f"AUC {report.auc:.3f}, {report.n_rows:,} rows")
    _check("artefact written", Path(args.model_out).exists())

    event = {"topic": "HR Management", "format": "Seminar", "price": 890.0,
             "location": contacts["location"].iloc[0], "audience": ["HR Manager"]}
    scored = score_contacts(contacts, event, bundle=bundle)
    _check("scoring runs", len(scored) == len(contacts))
    _check("scores in range", bool(scored["score"].between(0, 1).all()))
    _check("ranking is sorted", bool(scored["score"].is_monotonic_decreasing))
    _check("ABC tiers assigned", set(scored["abc_tier"]).issubset({"A", "B", "C"}))
    _check("output has contact_id", "contact_id" in scored.columns)

    explanations = explain_batch(scored, event, bundle, n=3)
    _check("explanations produced", len(explanations) == 3,
           f"method: {explanations[0]['method']}")

    result = evaluate(args.contacts, args.bookings, event)
    _check("evaluation runs", 0.0 <= result["auc"] <= 1.0 or result["auc"] != result["auc"],
           f"AUC {result['auc']:.3f}, test rows {result['n_test']:,}")
    _check("tables populated", len(result["precision_at_k"]) > 0
           and len(result["roi_table"]) > 0)

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
