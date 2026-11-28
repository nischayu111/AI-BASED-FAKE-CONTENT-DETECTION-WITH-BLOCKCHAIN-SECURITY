"""Risk scoring and verdict.

score  = ensemble mean of the models' own P(fake) x 100 (NOT a calibrated probability).
bands  = LOW < t-15, MEDIUM, HIGH >= t+15, where t = 50 by default or the threshold you calibrated
         on your own labelled data with scripts/evaluate.py --save.
Metadata evidence (generator strings in the file) raises the score to >= 97.
With no AI model available the result is INCONCLUSIVE, never presented as a real verdict.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

from .calibration import get_threshold  # noqa: F401  (re-exported)
from .config import Settings, get_settings
from .detectors.base import DetectionResult

HEURISTIC_SHRINK = 0.6
BAND_HALF_WIDTH = 15.0

VERDICTS = {
    "text": {"HIGH": "Likely AI-generated text", "MEDIUM": "Uncertain - mixed or weak signals",
             "LOW": "Likely human-written (no strong AI signals)"},
    "image": {"HIGH": "Likely AI-generated or manipulated image", "MEDIUM": "Uncertain - mixed or weak signals",
              "LOW": "Likely authentic (no strong AI signals)"},
    "video": {"HIGH": "Likely AI-generated or manipulated video", "MEDIUM": "Uncertain - mixed or weak signals",
              "LOW": "Likely authentic (no strong AI signals)"},
}


@dataclass
class RiskAssessment:
    score: float
    level: str
    reliability: str
    summary: str
    verdict: str = ""
    agreement: str = ""
    signal_strength: int = 0
    threshold: float = 50.0
    reasons: List[str] = field(default_factory=list)


def level_for(score: float, low: float = 35.0, high: float = 65.0) -> str:
    return "LOW" if score < low else "MEDIUM" if score < high else "HIGH"


def agreement_for(model_scores) -> str:
    probs = [m["prob"] for m in model_scores]
    if len(probs) < 2:
        return "single model" if probs else "n/a"
    spread = max(probs) - min(probs)
    return "high" if spread < 0.25 else "moderate" if spread < 0.5 else "low (models disagree)"


def compute_risk(r: DetectionResult, settings: Settings | None = None) -> RiskAssessment:
    s = settings or get_settings()
    pct = float(r.score) * 100
    agreement = agreement_for(r.model_scores)
    reasons = list(r.evidence)

    if not r.model_based and not r.metadata_flag:
        pct = 50 + (pct - 50) * HEURISTIC_SHRINK
        pct = round(max(0.0, min(100.0, pct)), 1)
        return RiskAssessment(
            pct, "INCONCLUSIVE", "heuristic-only (low reliability)",
            f"{r.content_type.capitalize()}: no AI model could run, so no real verdict can be given. "
            f"Heuristic indicator {pct}/100 is shown for reference only.",
            "Inconclusive - no AI model was available", agreement, 0, 50.0, reasons)

    t = get_threshold(r.content_type, s)
    pct = round(max(0.0, min(100.0, pct)), 1)
    level = level_for(pct, t - BAND_HALF_WIDTH, t + BAND_HALF_WIDTH)
    reliability = "model-based" if r.model_based else "metadata evidence only"
    if r.details.get("words", 100) < 40 and r.content_type == "text":
        reliability += "; short input"
    if agreement.startswith("low"):
        reliability += "; models disagree"
    verdict = VERDICTS[r.content_type][level]
    summary = (f"{r.content_type.capitalize()} scored {pct}/100 ({level}) via {r.method}. "
               "This is a probabilistic indicator of AI generation, not proof.")
    return RiskAssessment(pct, level, reliability, summary, verdict, agreement,
                          int(round(abs(pct - 50) * 2)), t, reasons)
