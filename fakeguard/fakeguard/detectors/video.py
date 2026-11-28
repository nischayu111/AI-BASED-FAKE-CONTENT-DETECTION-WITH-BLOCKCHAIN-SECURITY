"""Video detector: evenly sampled frames -> image-classifier ensemble -> temporal aggregation."""
from __future__ import annotations
import cv2
import numpy as np

from .. import models, providers
from ..calibration import get_weights
from ..config import Settings, get_settings
from ..models import ModelUnavailable
from .base import DetectionResult, backend_label, clamp, weighted_mean
from .image import _shrink, forensic_metrics, heuristic_image_score, jpeg_b64


def sample_frames(path: str, k: int):
    """Return (frames, info). Uses seeking, falls back to sequential read if seeking fails."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video (try MP4/H.264, AVI or MOV)")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frames, idxs = [], []
    if n > 0:
        for i in np.linspace(0, n - 1, min(k, n)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(_shrink(f, 512)); idxs.append(int(i))
    if not frames:
        cap.release()
        cap = cv2.VideoCapture(path)
        allf = []
        while len(allf) <= 3000:
            ok, f = cap.read()
            if not ok:
                break
            allf.append(f)
        n = len(allf)
        for i in (np.linspace(0, n - 1, min(k, n)).astype(int) if n else []):
            frames.append(_shrink(allf[int(i)], 512)); idxs.append(int(i))
    cap.release()
    if not frames:
        raise ValueError("No decodable frames found in video")
    return frames, {"frame_count": n, "fps": round(fps, 2), "duration_s": round(n / fps, 1) if fps else None,
                    "frames_analysed": len(frames), "frame_indices": idxs}


def temporal_stats(frames) -> dict:
    g = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    d = [float(np.abs(a - b).mean()) for a, b in zip(g, g[1:])]
    return {"mean_frame_diff": round(float(np.mean(d)), 3) if d else 0.0,
            "std_frame_diff": round(float(np.std(d)), 3) if d else 0.0}


def aggregate(probs) -> float:
    """0.6*mean + 0.4*90th percentile: a strongly flagged frame raises the score without a single outlier
    dominating. A design choice, not a fitted value."""
    return clamp(0.6 * float(np.mean(probs)) + 0.4 * float(np.percentile(probs, 90)))


def analyze_video(path: str, settings: Settings | None = None) -> DetectionResult:
    s = settings or get_settings()
    frames, info = sample_frames(path, s.max_video_frames)
    info.update(temporal_stats(frames))
    jpegs = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for f in frames]
    wts = get_weights("video", s)
    warnings, sources = [], []          # sources: (name, backend, {frame_index: prob})
    for m in s.image_models:
        try:
            probs, backend = models.classify_images(jpegs, m, s)
            sources.append((m, backend, dict(enumerate(probs))))
        except ModelUnavailable as e:
            warnings.append(f"Model '{m}' skipped: {e}")
    if providers.sightengine_available(s) and s.external_video_frames > 0:
        idxs = sorted(set(np.linspace(0, len(frames) - 1, min(s.external_video_frames, len(frames))).astype(int).tolist()))
        got = {}
        try:
            for i in idxs:
                got[i] = providers.sightengine_image(jpegs[i], s)
        except ModelUnavailable as e:
            warnings.append(f"{providers.SIGHTENGINE_NAME} stopped early: {e}")
        if got:
            sources.append((providers.SIGHTENGINE_NAME, providers.SIGHTENGINE_BACKEND, got))
            info["external_frames_sent"] = len(got)

    if sources:
        scores = [{"model": n, "prob": round(aggregate(list(d.values())), 4), "backend": b, "weight": wts.get(n, 1.0)}
                  for n, b, d in sources]
        fprob = {}
        for i in range(len(frames)):
            pairs = [(d[i], wts.get(n, 1.0)) for n, _, d in sources if i in d]
            if pairs:
                fprob[i] = weighted_mean(pairs)
        order_idx = sorted(fprob)
        fp = [fprob[i] for i in order_idx]
        top = sorted(order_idx, key=lambda i: -fprob[i])[:3]
        thumbs = [{"frame": info["frame_indices"][i], "prob": round(fprob[i], 4),
                   "jpeg_b64": jpeg_b64(_shrink(frames[i], 240))} for i in top]
        flagged = sum(1 for p in fp if p >= 0.5)
        warnings.append("Frame-level image detectors only: no audio analysis and no dedicated face-swap/temporal "
                        "deepfake model. A low score does not prove the video is authentic.")
        return DetectionResult(
            "video", aggregate(fp), f"Image-detector ensemble ({len(scores)} source(s)) on {len(fp)} frame scores",
            True, ", ".join(x["model"] for x in scores), backend_label([x["backend"] for x in scores]),
            {"video": info, "frame_probabilities": [round(p, 4) for p in fp], "top_frames": thumbs},
            warnings, scores, [f"{flagged} of {len(fp)} scored frames rated as likely AI-generated."])

    hs = [heuristic_image_score(forensic_metrics(f)) for f in frames]
    warnings.append("No AI model could run, so a weak forensic fallback was used. "
                    "Run 'System check' / download_models.bat to see why.")
    return DetectionResult("video", clamp(float(np.mean(hs))),
                           "OpenCV smoothness/ELA heuristic on sampled frames (fallback, unvalidated)", False, None,
                           "heuristic", {"video": info, "frame_probabilities": [round(h, 4) for h in hs]}, warnings)
