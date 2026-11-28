"""Model inference backends (Hugging Face hosted API or local `transformers` on CPU).

A failed backend is put on a 5-minute cool-down so one broken model/endpoint cannot make every
request slow. Unknown output labels are refused rather than guessed.
"""
from __future__ import annotations
import io
import time
from functools import lru_cache
from typing import Dict, List, Tuple

import requests

from .config import Settings

FAKE_LABELS = {"fake", "artificial", "ai", "ai-generated", "generated", "synthetic", "deepfake",
               "chatgpt", "machine", "llm", "gpt"}
REAL_LABELS = {"real", "human", "authentic", "natural"}
COOLDOWN_S = 300

_api_off: Dict[str, float] = {}
_local_off: Dict[tuple, tuple] = {}


class ModelUnavailable(Exception):
    pass


def reset_cooldowns():
    _api_off.clear()
    _local_off.clear()


def fake_probability(scores: List[Dict]) -> float:
    """Convert classifier output to P(fake). Refuses to guess on unknown labels."""
    d = {str(s["label"]).strip().lower(): float(s["score"]) for s in scores}
    for k, v in d.items():
        if k in FAKE_LABELS:
            return v
    for k, v in d.items():
        if k in REAL_LABELS:
            return 1.0 - v
    raise ModelUnavailable(f"unrecognised output labels {sorted(d)} (add them to FAKE_LABELS/REAL_LABELS in models.py)")


def _flat(raw):
    return raw[0] if raw and isinstance(raw[0], list) else raw


def _backend_order(s: Settings) -> List[str]:
    if s.backend == "local":
        return ["local"]
    if s.backend == "api":
        return ["api"]
    return ["api", "local"] if s.hf_token else ["local"]


@lru_cache(maxsize=6)
def _load_pipeline(task: str, model: str, threads: int):
    try:
        import torch
        from transformers import pipeline
    except ImportError as e:
        raise ModelUnavailable(f"transformers/torch not installed ({e})")
    try:
        torch.set_num_threads(threads)
        return pipeline(task, model=model, device=-1)
    except Exception as e:  # download failure, offline, corrupt cache, OOM ...
        raise ModelUnavailable(f"could not load '{model}' locally: {str(e)[:300]}")


def _local_pipeline(task: str, model: str, threads: int):
    key = (task, model)
    off = _local_off.get(key)
    if off and time.time() < off[0]:
        raise ModelUnavailable(off[1])
    try:
        return _load_pipeline(task, model, threads)
    except ModelUnavailable as e:
        _local_off[key] = (time.time() + COOLDOWN_S, str(e))
        raise


def _api_post(s: Settings, model: str, *, json=None, data=None, content_type=None):
    if not s.hf_token:
        raise ModelUnavailable("HF_TOKEN not set")
    if time.time() < _api_off.get(model, 0):
        raise ModelUnavailable("HF API paused after an earlier failure")
    headers = {"Authorization": f"Bearer {s.hf_token}"}
    if content_type:
        headers["Content-Type"] = content_type
    url = f"{s.hf_api_base.rstrip('/')}/{model}"
    try:
        r = requests.post(url, headers=headers, json=json, data=data, timeout=60)
        if r.status_code != 200:
            raise ModelUnavailable(f"HF API HTTP {r.status_code}: {r.text[:160]}")
        return r.json()
    except (requests.RequestException, ValueError) as e:
        _api_off[model] = time.time() + COOLDOWN_S
        raise ModelUnavailable(f"HF API request failed: {e}")
    except ModelUnavailable:
        _api_off[model] = time.time() + COOLDOWN_S
        raise


def chunk_words(text: str, size: int = 300) -> List[str]:
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, len(w), size)] or [text]


def classify_texts(texts: List[str], model: str, s: Settings) -> Tuple[List[float], str]:
    """P(fake) for each text with ONE model. Returns (probabilities, backend_used)."""
    errors = []
    for backend in _backend_order(s):
        try:
            if backend == "api":
                probs = [fake_probability(_flat(_api_post(s, model, json={"inputs": t}))) for t in texts]
            else:
                pipe = _local_pipeline("text-classification", model, s.torch_threads)
                probs = [fake_probability(_flat(pipe(t, top_k=None, truncation=True, max_length=512)))
                         for t in texts]
            return probs, backend
        except ModelUnavailable as e:
            errors.append(f"{backend}: {e}")
    raise ModelUnavailable(" | ".join(errors))


def classify_images(images: List[bytes], model: str, s: Settings) -> Tuple[List[float], str]:
    """P(fake) for each encoded image with ONE model. Returns (probabilities, backend_used)."""
    errors = []
    for backend in _backend_order(s):
        try:
            if backend == "api":
                probs = [fake_probability(_flat(_api_post(s, model, data=b, content_type="application/octet-stream")))
                         for b in images]
            else:
                from PIL import Image
                pipe = _local_pipeline("image-classification", model, s.torch_threads)
                probs = [fake_probability(_flat(pipe(Image.open(io.BytesIO(b)).convert("RGB"), top_k=None)))
                         for b in images]
            return probs, backend
        except ModelUnavailable as e:
            errors.append(f"{backend}: {e}")
    raise ModelUnavailable(" | ".join(errors))
