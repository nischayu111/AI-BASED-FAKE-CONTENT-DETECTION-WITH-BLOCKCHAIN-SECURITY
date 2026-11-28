from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class DetectionResult:
    content_type: str
    score: float                 # in [0,1]; higher = more likely AI-generated/manipulated
    method: str
    model_based: bool            # True if at least one pretrained classifier produced the score
    model_name: Optional[str] = None
    backend: Optional[str] = None    # "hf-api" | "local" | "mixed" | "heuristic"
    details: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    model_scores: List[Dict[str, Any]] = field(default_factory=list)   # [{model, prob, backend}]
    evidence: List[str] = field(default_factory=list)                  # human-readable findings
    metadata_flag: bool = False  # True if file metadata states the content is AI-generated

    def to_dict(self):
        return asdict(self)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def backend_label(backends) -> str:
    b = {("hf-api" if x == "api" else x) for x in backends}
    return next(iter(b)) if len(b) == 1 else "mixed"


def weighted_mean(pairs) -> float:
    """pairs = [(value, weight)]. Falls back to a plain mean if all weights are zero."""
    pairs = list(pairs)
    tot = sum(w for _, w in pairs)
    if tot <= 0:
        return mean(v for v, _ in pairs)
    return sum(v * w for v, w in pairs) / tot
