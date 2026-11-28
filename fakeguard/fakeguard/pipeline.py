"""Orchestration: hash -> detect -> score -> persist -> (optional) anchor on-chain."""
from __future__ import annotations
import os
import tempfile
from typing import Tuple

from .blockchain import BlockchainClient
from .config import Settings, get_settings
from .db import Database
from .detectors.base import DetectionResult
from .detectors.image import analyze_image
from .detectors.text import analyze_text
from .detectors.video import analyze_video
from .hashing import sha256_bytes, sha256_text
from .risk import RiskAssessment, compute_risk


def _persist(db: Database, user_id: int, kind: str, label: str, digest: str,
             res: DetectionResult, risk: RiskAssessment) -> int:
    details = dict(res.details)
    details.update({"warnings": res.warnings, "model_name": res.model_name, "backend": res.backend,
                    "raw_score": round(res.score, 4), "risk_summary": risk.summary,
                    "models": res.model_scores, "evidence": res.evidence, "verdict": risk.verdict,
                    "agreement": risk.agreement, "signal_strength": risk.signal_strength,
                    "threshold": risk.threshold, "metadata_flag": res.metadata_flag})
    return db.add_analysis(user_id, kind, label, digest, risk.score, risk.level, risk.reliability,
                           res.method, details)


def run_text(db: Database, user_id: int, text: str, settings: Settings | None = None) -> Tuple[int, str]:
    res = analyze_text(text, settings)
    digest = sha256_text(text)  # hash exactly what the user supplied
    risk = compute_risk(res, settings)
    snippet = " ".join(text.split())[:60] + ("..." if len(text) > 60 else "")
    return _persist(db, user_id, "text", snippet, digest, res, risk), digest


def run_image(db: Database, user_id: int, data: bytes, filename: str,
              settings: Settings | None = None) -> Tuple[int, str]:
    res = analyze_image(data, settings)
    return _persist(db, user_id, "image", filename, sha256_bytes(data), res, compute_risk(res, settings)), sha256_bytes(data)


def run_video(db: Database, user_id: int, data: bytes, filename: str,
              settings: Settings | None = None) -> Tuple[int, str]:
    s = settings or get_settings()
    if len(data) > s.max_video_mb * 1024 * 1024:
        raise ValueError(f"Video exceeds {s.max_video_mb} MB limit")
    suffix = os.path.splitext(filename)[1] or ".mp4"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        res = analyze_video(path, s)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    digest = sha256_bytes(data)
    return _persist(db, user_id, "video", filename, digest, res, compute_risk(res, s)), digest


def anchor(db: Database, analysis_id: int, client: BlockchainClient | None = None) -> dict:
    a = db.get_analysis(analysis_id)
    if not a:
        raise ValueError("Unknown analysis id")
    client = client or BlockchainClient()
    out = client.register(a["sha256"], a["risk_score"], a["content_type"])
    db.set_chain(analysis_id, out["tx_hash"], out["block_number"], out["contract"])
    return out
