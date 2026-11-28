"""Image detector: model ensemble + file-metadata evidence + ELA heatmap; OpenCV heuristic fallback."""
from __future__ import annotations
import base64
import io
import math

import cv2
import numpy as np

from .. import models, providers
from ..calibration import get_weights
from ..config import Settings, get_settings
from ..models import ModelUnavailable
from .base import DetectionResult, backend_label, clamp, weighted_mean

# Strings that generators/tools write into files. Presence is strong evidence of AI origin.
AI_MARKERS = ["stable diffusion", "midjourney", "dall-e", "dall\u00b7e", "adobe firefly", "comfyui",
              "automatic1111", "novelai", "leonardo.ai", "stability.ai", "invokeai",
              "trainedalgorithmicmedia", "compositesynthetic"]  # last two: IPTC digital-source-type terms


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image (supported: JPG, PNG, WEBP, BMP)")
    return img


def _shrink(bgr: np.ndarray, max_side: int = 768) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr
    k = max_side / max(h, w)
    return cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def jpeg_b64(bgr: np.ndarray, quality: int = 70) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()


def metadata_findings(data: bytes) -> dict:
    """Inspect PNG text chunks, EXIF and raw bytes for generator signatures. Absence proves nothing
    (re-saving/screenshots strip metadata); presence of generator strings is strong evidence."""
    out = {"strong_markers": [], "notes": [], "exif": {}}
    info, exif = {}, {}
    try:
        from PIL import ExifTags, Image
        im = Image.open(io.BytesIO(data))
        info = dict(im.info or {})
        exif = im.getexif()
        for tag, val in exif.items():
            name = ExifTags.TAGS.get(tag, str(tag))
            if name in ("Make", "Model", "Software", "DateTime", "Artist"):
                out["exif"][name] = str(val)[:120]
    except Exception:
        pass
    params = str(info.get("parameters", "")).lower()
    if "steps:" in params and "sampler" in params:
        out["strong_markers"].append("Stable Diffusion WebUI generation parameters (Steps/Sampler) in PNG metadata")
    if "prompt" in info and "workflow" in info:
        out["strong_markers"].append("ComfyUI prompt/workflow in PNG metadata")
    blob = data[:3_000_000].lower()
    for kw in AI_MARKERS:
        if kw.encode("utf-8") in blob:
            out["strong_markers"].append(f"Generator/AI-provenance string found in file: '{kw}'")
    out["strong_markers"] = list(dict.fromkeys(out["strong_markers"]))
    if b"c2pa" in blob or b"jumb" in blob:
        out["notes"].append("Content Credentials (C2PA) data present; its signature is NOT verified by this app.")
    if out["exif"].get("Make") or out["exif"].get("Model"):
        out["notes"].append("Camera EXIF present (" + " ".join(filter(None, [out["exif"].get("Make"), out["exif"].get("Model")]))
                            + "). Supports a camera origin but EXIF can be forged.")
    elif not out["strong_markers"]:
        out["notes"].append("No camera EXIF. Weak signal only: screenshots and re-compressed web images lose it too.")
    return out


def ela_heatmap_b64(bgr: np.ndarray) -> str:
    bgr = _shrink(bgr, 512)
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    d = cv2.absdiff(bgr, cv2.imdecode(enc, cv2.IMREAD_COLOR)).max(axis=2).astype(np.float32)
    d = d / (d.max() + 1e-6) * 255
    return jpeg_b64(_shrink(cv2.applyColorMap(d.astype(np.uint8), cv2.COLORMAP_JET), 320))


def forensic_metrics(bgr: np.ndarray) -> dict:
    bgr = _shrink(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    ela = np.abs(bgr.astype(np.int16) - cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.int16))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32))))
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    hf = float(mag[r > 0.5].sum() / (mag.sum() + 1e-9))
    return {"laplacian_variance": round(lap_var, 3), "ela_mean": round(float(ela.mean()), 4),
            "ela_std": round(float(ela.std()), 4), "high_freq_ratio": round(hf, 5),
            "size": f"{bgr.shape[1]}x{bgr.shape[0]}"}


def heuristic_image_score(m: dict) -> float:
    """Unvalidated smoothness heuristic, used only when no model can run."""
    smooth = clamp(1 - math.log10(m["laplacian_variance"] + 1) / 3.0)
    ela_low = clamp(1 - m["ela_mean"] / 4.0)
    hf_low = clamp(1 - m["high_freq_ratio"] / 0.02)
    return clamp(0.5 * smooth + 0.3 * ela_low + 0.2 * hf_low)


def analyze_image(data: bytes, settings: Settings | None = None) -> DetectionResult:
    s = settings or get_settings()
    bgr = decode_image(data)
    metrics = forensic_metrics(bgr)
    meta = metadata_findings(data)
    details = {"forensic_metrics": metrics, "metadata": meta, "ela_heatmap_b64": ela_heatmap_b64(bgr)}
    warnings, evidence, scores = [], [], []
    wts = get_weights("image", s)
    for m in s.image_models:
        try:
            probs, backend = models.classify_images([data], m, s)
            scores.append({"model": m, "prob": round(probs[0], 4), "backend": backend, "weight": wts.get(m, 1.0)})
        except ModelUnavailable as e:
            warnings.append(f"Model '{m}' skipped: {e}")
    if providers.sightengine_available(s):
        try:
            p = providers.sightengine_image(data, s)
            scores.append({"model": providers.SIGHTENGINE_NAME, "prob": round(p, 4),
                           "backend": providers.SIGHTENGINE_BACKEND, "weight": wts.get(providers.SIGHTENGINE_NAME, 1.0)})
        except ModelUnavailable as e:
            warnings.append(f"{providers.SIGHTENGINE_NAME} skipped: {e}")

    flag = bool(meta["strong_markers"])
    evidence += meta["strong_markers"] + meta["notes"]
    if scores:
        score = weighted_mean((x["prob"], x["weight"]) for x in scores)
        method = f"Ensemble of {len(scores)} image detector(s)"
        warnings.append("Image classifiers generalise poorly to generators they were not trained on; "
                        "a low score does not prove authenticity.")
        names, backend, model_based = ", ".join(x["model"] for x in scores), backend_label([x["backend"] for x in scores]), True
    else:
        score = heuristic_image_score(metrics)
        method = "OpenCV smoothness/ELA heuristic (fallback, unvalidated)"
        warnings.append("No AI model could run, so a weak forensic fallback was used. "
                        "Run 'System check' / download_models.bat to see why.")
        names, backend, model_based = None, "heuristic", False
    if flag:
        score = max(score, 0.97)
        method += " + metadata evidence"
    return DetectionResult("image", clamp(score), method, model_based, names, backend, details, warnings,
                           scores, evidence, flag)
