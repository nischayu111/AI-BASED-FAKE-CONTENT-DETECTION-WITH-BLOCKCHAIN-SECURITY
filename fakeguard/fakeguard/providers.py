"""Optional third-party detection APIs that offer a free tier (you must create an account and supply keys).

* Sightengine - AI-generated image detection ("genai" model): POST https://api.sightengine.com/1.0/check.json
  with multipart `media`, `models=genai`, `api_user`, `api_secret`; reads `type.ai_generated` (0..1).
* Sapling - AI content detector: POST https://api.sapling.ai/api/v1/aidetect with JSON {key, text};
  reads `score` (0..1) and optional `sentence_scores`.

The request/response formats are implemented from the providers' public documentation and could not be
exercised against the live services when this code was written. Any mismatch raises ModelUnavailable
(shown as a warning, provider skipped) - results are never invented. Check each provider's current free-tier
limits and terms before use; your content is sent to them when keys are configured.
"""
from __future__ import annotations
import time
from typing import List, Tuple

import requests

from .config import Settings
from .models import COOLDOWN_S, ModelUnavailable, _api_off

SIGHTENGINE_URL = "https://api.sightengine.com/1.0/check.json"
SAPLING_URL = "https://api.sapling.ai/api/v1/aidetect"
SIGHTENGINE_NAME = "Sightengine AI-image API"
SAPLING_NAME = "Sapling AI-text API"
SIGHTENGINE_BACKEND = "sightengine-api"
SAPLING_BACKEND = "sapling-api"
MAX_SAPLING_CHARS = 20000


def sightengine_available(s: Settings) -> bool:
    return bool(s.sightengine_user and s.sightengine_secret)


def sapling_available(s: Settings) -> bool:
    return bool(s.sapling_key)


def _guard(name: str):
    if time.time() < _api_off.get(name, 0):
        raise ModelUnavailable(f"{name} paused for a few minutes after an earlier failure")


def _fail(name: str, msg: str):
    _api_off[name] = time.time() + COOLDOWN_S
    raise ModelUnavailable(msg)


def sightengine_image(data: bytes, s: Settings) -> float:
    """P(AI-generated) for one encoded image."""
    _guard(SIGHTENGINE_NAME)
    try:
        r = requests.post(SIGHTENGINE_URL, files={"media": ("image", data)},
                          data={"models": "genai", "api_user": s.sightengine_user,
                                "api_secret": s.sightengine_secret}, timeout=60)
        j = r.json()
    except (requests.RequestException, ValueError) as e:
        _fail(SIGHTENGINE_NAME, f"Sightengine request failed: {e}")
    if r.status_code != 200 or j.get("status") != "success":
        _fail(SIGHTENGINE_NAME, f"Sightengine error (HTTP {r.status_code}): {str(j.get('error', j))[:200]}")
    try:
        return max(0.0, min(1.0, float(j["type"]["ai_generated"])))
    except (KeyError, TypeError, ValueError):
        _fail(SIGHTENGINE_NAME, "unexpected Sightengine response (expected type.ai_generated)")


def sapling_text(text: str, s: Settings) -> Tuple[float, List[Tuple[str, float]], bool]:
    """Return (P(AI) for the text, [(sentence, score)], truncated)."""
    _guard(SAPLING_NAME)
    truncated = len(text) > MAX_SAPLING_CHARS
    try:
        r = requests.post(SAPLING_URL, json={"key": s.sapling_key, "text": text[:MAX_SAPLING_CHARS]}, timeout=60)
        j = r.json()
    except (requests.RequestException, ValueError) as e:
        _fail(SAPLING_NAME, f"Sapling request failed: {e}")
    if r.status_code != 200:
        _fail(SAPLING_NAME, f"Sapling error (HTTP {r.status_code}): {str(j)[:200]}")
    try:
        score = max(0.0, min(1.0, float(j["score"])))
    except (KeyError, TypeError, ValueError):
        _fail(SAPLING_NAME, "unexpected Sapling response (expected score)")
    sents = []
    for x in j.get("sentence_scores") or []:
        try:
            sents.append((str(x["sentence"]), float(x["score"])))
        except (KeyError, TypeError, ValueError):
            continue
    return score, sents, truncated
