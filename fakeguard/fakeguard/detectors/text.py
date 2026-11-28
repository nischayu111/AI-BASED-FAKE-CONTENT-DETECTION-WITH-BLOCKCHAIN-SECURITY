"""Text detector: ensemble of pretrained classifiers over ~150-word passages, with a documented
stylometric fallback when no model can run."""
from __future__ import annotations
import math
import re

from .. import models, providers
from ..calibration import get_weights
from ..config import Settings, get_settings
from ..models import ModelUnavailable, chunk_words
from .base import DetectionResult, backend_label, clamp, mean, weighted_mean

MIN_CHARS = 20
PASSAGE_WORDS = 150
MAX_PASSAGES = 20


def split_passages(text: str, target: int = PASSAGE_WORDS):
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if p.strip()]
    out, cur, n = [], [], 0
    for p in parts:
        w = len(p.split())
        if w > target * 2:
            if cur:
                out.append(" ".join(cur)); cur, n = [], 0
            out.extend(chunk_words(p, target))
            continue
        cur.append(p); n += w
        if n >= target:
            out.append(" ".join(cur)); cur, n = [], 0
    if cur:
        if out and n < target // 3:
            out[-1] += " " + " ".join(cur)
        else:
            out.append(" ".join(cur))
    return out or [text.strip()]


def heuristic_text_features(text: str) -> dict:
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.split()) > 1]
    lens = [len(s.split()) for s in sents] or [len(words)]
    mu = sum(lens) / len(lens)
    cv = (math.sqrt(sum((l - mu) ** 2 for l in lens) / len(lens)) / mu) if mu else 0.0
    sample = words[:200]
    ttr = len(set(sample)) / len(sample) if sample else 0.0
    tri = list(zip(words, words[1:], words[2:]))
    rep = 1 - len(set(tri)) / len(tri) if tri else 0.0
    return {"words": len(words), "sentences": len(sents), "sentence_len_cv": round(cv, 3),
            "type_token_ratio": round(ttr, 3), "repeated_trigram_ratio": round(rep, 3),
            "avg_word_len": round(sum(map(len, words)) / len(words), 2) if words else 0.0}


def heuristic_text_score(f: dict) -> float:
    """Unvalidated stylometric heuristic (uniform sentence length, low lexical diversity, repeated phrasing).
    Weights are design choices, NOT fitted to data. Used only when no model can run."""
    burst = clamp(1 - f["sentence_len_cv"] / 0.8)
    div = clamp(1 - (f["type_token_ratio"] - 0.4) / 0.4)
    rep = clamp(f["repeated_trigram_ratio"] * 5)
    return clamp(0.5 * burst + 0.3 * div + 0.2 * rep)


def analyze_text(text: str, settings: Settings | None = None) -> DetectionResult:
    s = settings or get_settings()
    text = (text or "").strip()
    if len(text) < MIN_CHARS:
        raise ValueError(f"Text must contain at least {MIN_CHARS} characters")
    feats = heuristic_text_features(text)
    warnings, evidence = [], []
    if feats["words"] < 50:
        warnings.append("Very short text (<50 words): every detector is unreliable at this length.")

    passages = split_passages(text)
    if len(passages) > MAX_PASSAGES:
        passages = passages[:MAX_PASSAGES]
        warnings.append(f"Long text: only the first {MAX_PASSAGES} passages (~{MAX_PASSAGES * PASSAGE_WORDS} words) were analysed.")
    weights = [max(1, len(p.split())) for p in passages]

    wts = get_weights("text", s)
    per_model, scores = [], []

    def add(name, probs, backend, overall=None):
        mp = overall if overall is not None else sum(p * w for p, w in zip(probs, weights)) / sum(weights)
        per_model.append((name, probs))
        scores.append({"model": name, "prob": round(mp, 4), "backend": backend, "weight": wts.get(name, 1.0)})

    for m in s.text_models:
        try:
            probs, backend = models.classify_texts(passages, m, s)
            add(m, probs, backend)
        except ModelUnavailable as e:
            warnings.append(f"Model '{m}' skipped: {e}")
    if providers.sapling_available(s):
        try:
            sc, sents, trunc = providers.sapling_text(text, s)
            vec = []
            for p in passages:
                vals = [v for sent, v in sents if sent.strip() and sent.strip() in p]
                vec.append(mean(vals) if vals else sc)
            add(providers.SAPLING_NAME, vec, providers.SAPLING_BACKEND, overall=sc)
            if trunc:
                warnings.append(f"Sapling API analysed only the first {providers.MAX_SAPLING_CHARS} characters.")
        except ModelUnavailable as e:
            warnings.append(f"{providers.SAPLING_NAME} skipped: {e}")

    if scores:
        passage_probs = [weighted_mean((pm[i], wts.get(n, 1.0)) for n, pm in per_model) for i in range(len(passages))]
        ens = weighted_mean((x["prob"], x["weight"]) for x in scores)
        flagged = sum(1 for p in passage_probs if p >= 0.5)
        evidence.append(f"{flagged} of {len(passages)} passages scored as likely AI-written by the ensemble.")
        warnings.append("Text detectors are weaker on edited/paraphrased text, short text and output of newer LLMs; "
                        "they can also flag human writing. Treat as a signal, not proof.")
        return DetectionResult(
            "text", clamp(ens), f"Ensemble of {len(scores)} text detector(s) over {len(passages)} passage(s)",
            True, ", ".join(x["model"] for x in scores), backend_label([x["backend"] for x in scores]),
            {"passages": [{"text": p, "prob": round(q, 4)} for p, q in zip(passages, passage_probs)],
             "stylometry": feats, "words": feats["words"]},
            warnings, scores, evidence)

    h = heuristic_text_score(feats)
    warnings.append("No AI model could run, so a weak statistical fallback was used. "
                    "Run 'System check' / download_models.bat to see why.")
    return DetectionResult("text", h, "Local stylometric heuristic (fallback, unvalidated)", False, None, "heuristic",
                           {"stylometry": feats, "words": feats["words"],
                            "passages": [{"text": p, "prob": round(h, 4)} for p in passages]},
                           warnings, [], evidence)
