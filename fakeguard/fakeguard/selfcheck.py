"""Runs every configured model on a tiny sample and reports exactly what works and what does not."""
from __future__ import annotations
import time

import cv2
import numpy as np

from . import models, providers
from .config import Settings, get_settings

SAMPLE_TEXT = ("The committee reviewed the annual budget on Tuesday and approved several amendments. "
               "Members raised concerns about infrastructure spending, but the final vote was unanimous.")


def run_selfcheck(s: Settings | None = None):
    s = s or get_settings()
    models.reset_cooldowns()
    rng = np.random.default_rng(0)
    img = cv2.imencode(".png", rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))[1].tobytes()
    rows = []
    for kind, names, fn, payload in (("text", s.text_models, models.classify_texts, [SAMPLE_TEXT]),
                                     ("image", s.image_models, models.classify_images, [img])):
        for m in names:
            t0 = time.time()
            try:
                probs, backend = fn(payload, m, s)
                rows.append({"kind": kind, "model": m, "ok": True, "backend": backend,
                             "sample_prob": round(probs[0], 4), "seconds": round(time.time() - t0, 1), "error": ""})
            except models.ModelUnavailable as e:
                rows.append({"kind": kind, "model": m, "ok": False, "backend": "-", "sample_prob": None,
                             "seconds": round(time.time() - t0, 1), "error": str(e)})
    extra = []
    if providers.sapling_available(s):
        extra.append(("text", providers.SAPLING_NAME, providers.SAPLING_BACKEND,
                      lambda: providers.sapling_text(SAMPLE_TEXT, s)[0]))
    if providers.sightengine_available(s):
        extra.append(("image", providers.SIGHTENGINE_NAME, providers.SIGHTENGINE_BACKEND,
                      lambda: providers.sightengine_image(img, s)))
    for kind, name, backend, fn in extra:
        t0 = time.time()
        try:
            rows.append({"kind": kind, "model": name, "ok": True, "backend": backend, "sample_prob": round(fn(), 4),
                         "seconds": round(time.time() - t0, 1), "error": ""})
        except models.ModelUnavailable as e:
            rows.append({"kind": kind, "model": name, "ok": False, "backend": "-", "sample_prob": None,
                         "seconds": round(time.time() - t0, 1), "error": str(e)})
    return rows
