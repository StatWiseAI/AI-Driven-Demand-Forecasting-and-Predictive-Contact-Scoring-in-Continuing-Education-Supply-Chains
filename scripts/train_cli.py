"""Train the model from the command line.

    python scripts/train_cli.py --bookings data/synthetic_bookings.csv \
                                 --contacts data/synthetic_contacts.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from model.trainer import train  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the contact scoring model.")
    parser.add_argument("--bookings", default=str(config.SAMPLE_BOOKINGS_PATH))
    parser.add_argument("--contacts", default=str(config.SAMPLE_CONTACTS_PATH))
    parser.add_argument("--model-type", default=config.MODEL_TYPE,
                        choices=["xgboost", "lightgbm"])
    parser.add_argument("--output", default=None, help="Artefact path")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE)
    args = parser.parse_args()

    bundle, report = train(
        bookings_source=args.bookings,
        contacts_source=args.contacts,
        model_type=args.model_type,
        model_path=args.output,
        test_size=args.test_size,
    )
    print(f"AUC            : {report.auc:.4f}")
    print(f"PR-AUC         : {report.auc_pr:.4f}")
    print(f"Precision@10%  : {report.precision_at_10:.4f}")
    print(f"Rows (train/test): {report.n_train:,} / {report.n_test:,}")
    print(f"Positive rate  : {report.positive_rate:.2%}")
    print(f"Artefact       : {report.model_path}")
    for note in report.warnings:
        print(f"WARNING: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
