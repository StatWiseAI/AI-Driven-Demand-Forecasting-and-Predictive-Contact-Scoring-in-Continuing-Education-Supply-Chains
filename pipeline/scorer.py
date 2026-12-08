"""
Scoring: contact table + event description -> ranked, ABC-classified list.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from pipeline.artifacts import ModelBundle, load_bundle
from pipeline.feature_engineer import build_features


def score_contacts(df: pd.DataFrame, event: dict,
                   model_path: str | Path | None = None,
                   bundle: ModelBundle | None = None) -> pd.DataFrame:
    """Score every contact for one event and return the sorted table."""
    bundle = bundle or load_bundle(model_path)

    features = build_features(
        df, event,
        history=bundle.history,
        global_rate=bundle.global_rate,
    )

    names = list(bundle.feature_names)
    for name in names:
        if name not in features.columns:
            features[name] = 0.0
    features = features[names]

    probabilities = np.asarray(bundle.predict_proba(features), dtype=float)[:, 1]

    scored = df.copy()
    scored["score"] = probabilities
    if bundle.history is not None and "id_key" in scored.columns:
        scored["history_matched"] = scored["id_key"].isin(bundle.history.index)
    else:
        scored["history_matched"] = False

    scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
    scored["rank"] = np.arange(1, len(scored) + 1)
    scored["abc_tier"] = assign_abc(scored["score"])
    return scored


def assign_abc(scores: pd.Series) -> pd.Series:
    """A = top 20 %, B = next 30 %, C = bottom 50 %."""
    n = len(scores)
    a_cut = int(n * config.ABC_THRESHOLDS["A"])
    b_cut = int(n * config.ABC_THRESHOLDS["B"])
    tiers = pd.Series("C", index=scores.index, dtype=object)
    tiers.iloc[:a_cut] = "A"
    tiers.iloc[a_cut:b_cut] = "B"
    return tiers


def select_output_columns(scored: pd.DataFrame) -> list[str]:
    """Contact columns worth exporting, in a stable order."""
    preferred = ["rank", "contact_id", "name", "email", "job_title", "industry",
                 "location", "last_booking_date", "booking_count_12m",
                 "avg_booking_price", "score", "abc_tier", "history_matched"]
    return [c for c in preferred if c in scored.columns]
