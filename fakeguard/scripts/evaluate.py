"""Measure accuracy on YOUR labelled data, compare every detector, and (optionally) calibrate.
Nothing is hard-coded; every number comes from your files.

  python scripts/evaluate.py --kind image --real DIR_REAL --fake DIR_AI [--save]
  python scripts/evaluate.py --kind text  --real DIR_HUMAN_TXT --fake DIR_AI_TXT [--save]
  python scripts/evaluate.py --kind video --real DIR --fake DIR [--save]

For each detector (local models and any configured API) it prints balanced accuracy, so you can see which ones
actually work on your content. --save then writes data/calibration.json with
  * weights: per-detector weight = max(0, 2*(balanced_accuracy-0.5))  (chance-level detectors get weight 0)
  * threshold: the decision threshold with the best balanced accuracy on the weighted ensemble.
Use >= 30 (ideally 100+) samples per class and judge final accuracy on files NOT used for tuning.
Note: API detectors consume your free-tier quota while evaluating.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fakeguard.config import get_settings
from fakeguard.detectors.image import analyze_image
from fakeguard.detectors.text import analyze_text
from fakeguard.detectors.video import analyze_video


def run_one(kind, path, s):
    if kind == "image":
        return analyze_image(path.read_bytes(), s)
    if kind == "video":
        return analyze_video(str(path), s)
    return analyze_text(path.read_text(encoding="utf-8", errors="ignore"), s)


def confusion(scores, labels, t):
    tp = sum(1 for p, y in zip(scores, labels) if p >= t and y == 1)
    fp = sum(1 for p, y in zip(scores, labels) if p >= t and y == 0)
    tn = sum(1 for p, y in zip(scores, labels) if p < t and y == 0)
    fn = sum(1 for p, y in zip(scores, labels) if p < t and y == 1)
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {"acc": (tp + tn) / max(len(labels), 1), "balanced_acc": (rec + spec) / 2,
            "precision": tp / max(tp + fp, 1), "recall": rec, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def source_stats(samples):
    """Balanced accuracy at 50 for each detector that produced a score. samples: [{label, probs{name:p}}]"""
    names = sorted({n for x in samples for n in x["probs"]})
    out = {}
    for n in names:
        sub = [x for x in samples if n in x["probs"]]
        labels = [x["label"] for x in sub]
        if sum(labels) and len(labels) - sum(labels):
            out[n] = {**confusion([x["probs"][n] * 100 for x in sub], labels, 50), "n": len(sub)}
    return out


def derive_weights(stats):
    w = {n: round(max(0.0, 2 * (st["balanced_acc"] - 0.5)), 3) for n, st in stats.items()}
    return w if sum(w.values()) > 0 else {}


def ensemble_score(sample, weights):
    probs = sample["probs"]
    if not probs:
        return sample["score"] * 100
    num = sum(weights.get(k, 1.0) * p for k, p in probs.items())
    den = sum(weights.get(k, 1.0) for k in probs)
    sc = num / den if den > 0 else sum(probs.values()) / len(probs)
    if sample["flag"]:
        sc = max(sc, 0.97)
    return sc * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["image", "text", "video"], required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    samples, fallback = [], 0
    for label, d in ((0, a.real), (1, a.fake)):
        for p in sorted(Path(d).iterdir()):
            if not p.is_file():
                continue
            try:
                r = run_one(a.kind, p, s)
            except Exception as e:
                print(f"skip {p.name}: {e}")
                continue
            fallback += (not r.model_based)
            samples.append({"label": label, "probs": {m["model"]: m["prob"] for m in r.model_scores},
                            "flag": r.metadata_flag, "score": r.score})
    labels = [x["label"] for x in samples]
    n1, n0 = sum(labels), len(labels) - sum(labels)
    if n1 == 0 or n0 == 0:
        print("Need samples from both classes.")
        return 1
    print(f"samples: {n0} real, {n1} fake\n\nPer-detector (threshold 50):")
    stats = source_stats(samples)
    for n, st in stats.items():
        print(f"  {n}: balanced_acc={st['balanced_acc']:.3f} precision={st['precision']:.3f} "
              f"recall={st['recall']:.3f} (n={st['n']})")
    weights = derive_weights(stats)
    print("\nSuggested weights:", weights or "(equal - no detector beat chance)")
    scores = [ensemble_score(x, weights) for x in samples]
    m = confusion(scores, labels, 50)
    print("\nEnsemble at threshold 50: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    best = max(range(20, 81), key=lambda t: (confusion(scores, labels, t)["balanced_acc"], -abs(t - 50)))
    mb = confusion(scores, labels, best)
    print(f"Best threshold {best}: balanced_acc={mb['balanced_acc']:.3f} acc={mb['acc']:.3f} "
          f"precision={mb['precision']:.3f} recall={mb['recall']:.3f}")
    print("NOTE: weights/threshold are tuned on these same files, so these figures are optimistic.")
    if min(n0, n1) < 30:
        print("WARNING: fewer than 30 samples per class - calibration would be unreliable.")
    if fallback:
        print(f"WARNING: {fallback} samples used the heuristic fallback, not AI models.")
    if a.save:
        if fallback or min(n0, n1) < 30:
            print("Not saving: need all samples model-based and >= 30 per class.")
            return 1
        path = s.calibration_path
        cal = json.loads(path.read_text()) if path.exists() else {}
        cal[a.kind] = {"threshold": best, "weights": weights, "n_real": n0, "n_fake": n1}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cal, indent=1))
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
