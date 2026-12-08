"""
Model artefact handling: save, load, locate, and bootstrap.

The artefact is a :class:`ModelBundle` — the estimator plus everything the
scorer needs to reproduce the training-time feature space (feature order,
contact history, global conversion rate, metrics). A bare pickled estimator
from an older version is still accepted and upgraded on load.
"""

from __future__ import annotations

import pickle
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config

BUNDLE_VERSION = 3


@dataclass
class ModelBundle:
    model: object
    feature_names: list
    model_type: str
    history: pd.DataFrame | None
    global_rate: float
    trained_at: str = ""
    metrics: dict = field(default_factory=dict)
    n_rows: int = 0
    version: int = BUNDLE_VERSION

    def predict_proba(self, features: pd.DataFrame):
        return self.model.predict_proba(features)


_cached_path: Path | None = None


def _writable(path: Path) -> Path:
    """Return ``path`` if its folder is writable, else a temp-dir fallback."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = path.parent / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return path
    except Exception:
        fallback = Path(tempfile.gettempdir()) / "seminar_scoring"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback / path.name


def active_model_path() -> Path:
    """Absolute path of the artefact actually used by this process."""
    global _cached_path
    if _cached_path is None:
        configured = Path(config.MODEL_PATH)
        if not configured.is_absolute():
            configured = config.REPO_ROOT / configured
        _cached_path = _writable(configured)
    return _cached_path


def model_exists(model_path: str | Path | None = None) -> bool:
    target = Path(model_path) if model_path else active_model_path()
    try:
        return target.exists() and target.stat().st_size > 0
    except OSError:
        return False


def save_bundle(bundle: ModelBundle, model_path: str | Path | None = None) -> Path:
    target = _writable(Path(model_path) if model_path else active_model_path())
    temp = target.with_name(target.name + ".tmp")
    with open(temp, "wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(target)
    return target


def load_bundle(model_path: str | Path | None = None) -> ModelBundle:
    target = Path(model_path) if model_path else active_model_path()
    if not model_exists(target):
        raise FileNotFoundError(
            f"No trained model at '{target}'. Train one on the 'Train model' page "
            "(or press the button on the home page to train on the sample data)."
        )
    with open(target, "rb") as handle:
        obj = pickle.load(handle)

    if isinstance(obj, ModelBundle):
        return obj

    # Legacy artefact: a bare estimator saved by an older version.
    return ModelBundle(
        model=obj,
        feature_names=[n for n, on in config.FEATURES.items() if on],
        model_type=type(obj).__name__,
        history=None,
        global_rate=0.1,
        trained_at="",
        metrics={},
        version=1,
    )


def ensure_model(model_path: str | Path | None = None) -> tuple[ModelBundle, bool]:
    """
    Load the model, or train a baseline one from the bundled sample data.

    Returns ``(bundle, trained_now)``.
    """
    target = Path(model_path) if model_path else active_model_path()

    if model_exists(target):
        try:
            return load_bundle(target), False
        except Exception:
            # Corrupt or built with an incompatible library — retrain below.
            pass

    if not config.AUTO_TRAIN_ON_FIRST_USE:
        raise FileNotFoundError("No trained model yet. Train one on page ②.")

    if not (config.SAMPLE_CONTACTS_PATH.exists() and config.SAMPLE_BOOKINGS_PATH.exists()):
        raise FileNotFoundError(
            "No trained model and no bundled sample data found. "
            "Train a model on page ② before scoring."
        )

    from model.trainer import train

    bundle, _report = train(
        bookings_source=config.SAMPLE_BOOKINGS_PATH,
        contacts_source=config.SAMPLE_CONTACTS_PATH,
        persist=True,
        model_path=target,
    )
    return bundle, True


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
