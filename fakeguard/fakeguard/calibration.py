"""Calibration data written by scripts/evaluate.py --save (data/calibration.json):
per content type a decision threshold and per-source ensemble weights learned from YOUR labelled data."""
from __future__ import annotations
import json
from typing import Dict

from .config import Settings, get_settings


def _load(kind: str, s: Settings) -> dict:
    try:
        return json.loads(s.calibration_path.read_text())[kind]
    except Exception:
        return {}


def get_threshold(kind: str, s: Settings | None = None) -> float:
    try:
        return max(25.0, min(75.0, float(_load(kind, s or get_settings())["threshold"])))
    except Exception:
        return 50.0


def get_weights(kind: str, s: Settings | None = None) -> Dict[str, float]:
    try:
        w = _load(kind, s or get_settings()).get("weights", {})
        return {str(k): max(0.0, float(v)) for k, v in w.items()}
    except Exception:
        return {}
