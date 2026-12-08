"""
Central configuration for the Continuing-Education Contact Scoring app.

Everything a user may reasonably want to change lives here:

* file locations (model artefact, demo data)
* model type and hyper-parameters
* which features the model uses
* ABC / buffer / cost settings used on the evaluation page
* optional Claude integration

Column names are detected automatically (see ``pipeline/schema.py``).
The ``CONTACT_COLUMNS`` / ``BOOKING_COLUMNS`` maps below are an *optional
manual override* for datasets whose headers the auto-detection cannot read.
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACT_DIR = REPO_ROOT / "artifacts"
OUTPUT_DIR = REPO_ROOT / "outputs"

#: Bundled, mutually consistent demo data (500 contacts, 2,553 booking rows).
SAMPLE_CONTACTS_PATH = DATA_DIR / "synthetic_contacts.csv"
SAMPLE_BOOKINGS_PATH = DATA_DIR / "synthetic_bookings.csv"

#: Trained model artefact. Override with the SCORING_MODEL_PATH env var.
MODEL_PATH = Path(os.getenv("SCORING_MODEL_PATH", str(ARTIFACT_DIR / "model.pkl")))

#: When no model exists yet, train one from the bundled sample data on first use.
AUTO_TRAIN_ON_FIRST_USE = True

# ── Output settings ──────────────────────────────────────────────────────
TOP_N = 500                  # default number of contacts returned
BUFFER_PERCENT = 10          # safety buffer added on top of TOP_N
OUTPUT_FORMAT = "csv"        # "csv" or "excel"

# ── Model settings ───────────────────────────────────────────────────────
MODEL_TYPE = os.getenv("SCORING_MODEL_TYPE", "xgboost")   # "xgboost" | "lightgbm"
TEST_SIZE = 0.20
RANDOM_STATE = 42

XGBOOST_PARAMS = {
    "n_estimators": 400,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 3.0,
    "reg_lambda": 1.0,
    "eval_metric": "auc",
    "n_jobs": 4,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_samples": 20,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": 4,
}

# ── Feature switches ─────────────────────────────────────────────────────
# Every feature below is computed identically at training and scoring time,
# which is what makes the model reproducible. Leave all switches on unless
# you have a specific reason to drop one.
FEATURES = {
    "days_since_last_booking": True,   # demand-signal recency
    "booking_count_12m":       True,   # demand velocity
    "price_distance_norm":     True,   # price-tier alignment
    "topic_affinity":          True,   # share of past bookings on this topic
    "format_affinity":         True,   # share of past bookings in this format
    "hist_booked_rate":        True,   # historical conversion rate
    "hist_n_bookings":         True,   # historical depth of the relationship
    "industry_match":          True,   # target-segment match
    "location_match":          True,   # geographic match
}

# ── Data cleaning / feature constants ────────────────────────────────────
RECENCY_MAX_DAYS = 730        # "never booked" default for recency
DEFAULT_FORMAT_AFFINITY = 0.5 # used when a contact has no format history

# ── Portfolio / evaluation settings ──────────────────────────────────────
ABC_THRESHOLDS = {"A": 0.20, "B": 0.50}   # A = top 20 %, B = next 30 %
COST_PER_CONTACT_EUR = 5.0                # outreach cost per contact
EVAL_K_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50)

# ── Optional LLM layer (never required) ──────────────────────────────────
USE_LLM = True
LLM_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
LLM_MAX_TOKENS = 1024
TOP_N_EXPLANATIONS = 10      # contacts explained on the score page

# ── Manual column overrides (optional) ───────────────────────────────────
# Maps INTERNAL name -> YOUR column header. Leave as-is for automatic
# detection; edit only if auto-detection fails on your file.
CONTACT_COLUMNS = {
    "contact_id":        "contact_id",
    "name":              "name",
    "email":             "email",
    "job_title":         "job_title",
    "industry":          "industry",
    "location":          "location",
    "last_booking_date": "last_booking_date",
    "booking_count_12m": "booking_count_12m",
    "avg_booking_price": "avg_booking_price",
}

BOOKING_COLUMNS = {
    "contact_id":   "contact_id",
    "event_topic":  "event_topic",
    "event_format": "event_format",
    "event_price":  "event_price",
    "booked":       "booked",
}
