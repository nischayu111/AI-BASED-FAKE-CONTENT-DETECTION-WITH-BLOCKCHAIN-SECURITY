"""Ensemble, evidence, verdict and calibration logic, using deterministic stand-ins for the neural models
(real model inference is covered by test_models_real.py and the System check page)."""
import dataclasses, io, json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from fakeguard import models, risk
from fakeguard.detectors import image as imgdet, text as txtdet, video as viddet
from fakeguard.detectors.base import DetectionResult
from .helpers import make_settings, make_video, noise_image_bytes

S = make_settings()
LONG = ("The committee reviewed the annual budget on Tuesday and approved several amendments. " * 40)


def fake_text(table):
    def f(texts, model, s):
        if model not in table:
            raise models.ModelUnavailable("offline")
        return [table[model]] * len(texts), "local"
    return f


class TextEnsemble(unittest.TestCase):
    def test_ensemble_mean_and_agreement(self):
        with mock.patch.object(models, "classify_texts", fake_text({"__missing__/t1": 0.9, "__missing__/t2": 0.7})):
            r = txtdet.analyze_text(LONG, S)
        self.assertTrue(r.model_based)
        self.assertAlmostEqual(r.score, 0.8, places=3)
        self.assertEqual(len(r.model_scores), 2)
        a = risk.compute_risk(r, S)
        self.assertEqual((a.level, a.agreement), ("HIGH", "high"))
        self.assertEqual(a.verdict, "Likely AI-generated text")
        self.assertTrue(r.details["passages"])

    def test_one_model_failing_is_skipped_not_fatal(self):
        with mock.patch.object(models, "classify_texts", fake_text({"__missing__/t1": 0.1})):
            r = txtdet.analyze_text(LONG, S)
        self.assertTrue(r.model_based)
        self.assertAlmostEqual(r.score, 0.1, places=3)
        self.assertTrue(any("t2" in w and "skipped" in w for w in r.warnings))
        self.assertEqual(risk.compute_risk(r, S).level, "LOW")

    def test_disagreement_flagged(self):
        with mock.patch.object(models, "classify_texts", fake_text({"__missing__/t1": 0.95, "__missing__/t2": 0.1})):
            r = txtdet.analyze_text(LONG, S)
        a = risk.compute_risk(r, S)
        self.assertEqual(a.level, "MEDIUM")
        self.assertIn("disagree", a.reliability)

    def test_all_models_fail_is_inconclusive(self):
        r = txtdet.analyze_text(LONG, S)
        a = risk.compute_risk(r, S)
        self.assertFalse(r.model_based)
        self.assertEqual(a.level, "INCONCLUSIVE")
        self.assertIn("Inconclusive", a.verdict)

    def test_passage_split(self):
        ps = txtdet.split_passages(LONG)
        self.assertGreater(len(ps), 2)
        self.assertTrue(all(p.strip() for p in ps))

    def test_passage_limit(self):
        with mock.patch.object(models, "classify_texts", fake_text({"__missing__/t1": 0.5})):
            r = txtdet.analyze_text(LONG * 12, S)
        self.assertLessEqual(len(r.details["passages"]), txtdet.MAX_PASSAGES)
        self.assertTrue(any("first" in w for w in r.warnings))


class ImageEvidence(unittest.TestCase):
    def png_with(self, **text):
        buf = io.BytesIO()
        info = PngInfo()
        for k, v in text.items():
            info.add_text(k, v)
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(buf, "PNG", pnginfo=info)
        return buf.getvalue()

    def test_stable_diffusion_parameters_detected(self):
        data = self.png_with(parameters="a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7")
        m = imgdet.metadata_findings(data)
        self.assertTrue(m["strong_markers"])

    def test_clean_png_has_no_markers(self):
        self.assertEqual(imgdet.metadata_findings(noise_image_bytes())["strong_markers"], [])

    def test_metadata_overrides_low_model_score(self):
        data = self.png_with(parameters="x\nSteps: 20, Sampler: Euler a")
        fake = lambda imgs, model, s: ([0.05] * len(imgs), "local")
        with mock.patch.object(models, "classify_images", fake):
            r = imgdet.analyze_image(data, S)
        self.assertGreaterEqual(r.score, 0.97)
        a = risk.compute_risk(r, S)
        self.assertEqual(a.level, "HIGH")
        self.assertTrue(r.metadata_flag)

    def test_metadata_only_without_models_is_high_not_inconclusive(self):
        data = self.png_with(parameters="x\nSteps: 20, Sampler: Euler a")
        r = imgdet.analyze_image(data, S)
        self.assertFalse(r.model_based)
        self.assertEqual(risk.compute_risk(r, S).level, "HIGH")

    def test_ela_heatmap_is_decodable_jpeg(self):
        import base64
        d = imgdet.analyze_image(noise_image_bytes(), S).details["ela_heatmap_b64"]
        self.assertTrue(base64.b64decode(d).startswith(b"\xff\xd8"))

    def test_image_ensemble_mean(self):
        probs = {"__missing__/i1": 0.8, "__missing__/i2": 0.4}
        fake = lambda imgs, model, s: ([probs[model]] * len(imgs), "local")
        with mock.patch.object(models, "classify_images", fake):
            r = imgdet.analyze_image(noise_image_bytes(), S)
        self.assertAlmostEqual(r.score, 0.6, places=3)
        self.assertEqual(risk.compute_risk(r, S).agreement, "moderate")


class VideoEnsemble(unittest.TestCase):
    def test_video_ensemble_and_top_frames(self):
        fake = lambda imgs, model, s: ([0.9 if i == 3 else 0.2 for i in range(len(imgs))], "local")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(models, "classify_images", fake):
            p = os.path.join(d, "v.avi")
            make_video(p)
            r = viddet.analyze_video(p, S)
        self.assertTrue(r.model_based)
        self.assertEqual(r.details["top_frames"][0]["prob"], 0.9)
        self.assertEqual(len(r.details["frame_probabilities"]), S.max_video_frames)
        self.assertGreater(r.score, 0.2)


class CalibrationAndBands(unittest.TestCase):
    def mk(self, score):
        return DetectionResult("text", score, "m", True, details={"words": 500})

    def test_default_bands(self):
        self.assertEqual(risk.compute_risk(self.mk(0.30), S).level, "LOW")
        self.assertEqual(risk.compute_risk(self.mk(0.50), S).level, "MEDIUM")
        self.assertEqual(risk.compute_risk(self.mk(0.70), S).level, "HIGH")

    def test_calibration_file_shifts_bands(self):
        with tempfile.TemporaryDirectory() as d:
            cal = Path(d) / "cal.json"
            cal.write_text(json.dumps({"text": {"threshold": 70}}))
            s = dataclasses.replace(S, calibration_path=cal)
            self.assertEqual(risk.compute_risk(self.mk(0.70), s).level, "MEDIUM")   # bands 55/85
            self.assertEqual(risk.compute_risk(self.mk(0.90), s).level, "HIGH")
            self.assertEqual(risk.compute_risk(self.mk(0.50), s).level, "LOW")

    def test_bad_calibration_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            cal = Path(d) / "cal.json"
            cal.write_text("not json")
            s = dataclasses.replace(S, calibration_path=cal)
            self.assertEqual(risk.get_threshold("text", s), 50.0)

    def test_short_text_reliability_note(self):
        r = DetectionResult("text", 0.9, "m", True, details={"words": 12})
        self.assertIn("short input", risk.compute_risk(r, S).reliability)


class Misc(unittest.TestCase):
    def test_label_mapping_chatgpt(self):
        self.assertAlmostEqual(models.fake_probability([{"label": "Human", "score": .3}, {"label": "ChatGPT", "score": .7}]), .7)

    def test_selfcheck_reports_failures(self):
        from fakeguard.selfcheck import run_selfcheck
        rows = run_selfcheck(S)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(not r["ok"] and r["error"] for r in rows))

    def test_selfcheck_success_path(self):
        from fakeguard.selfcheck import run_selfcheck
        with mock.patch.object(models, "classify_texts", lambda t, m, s: ([0.4], "local")), \
             mock.patch.object(models, "classify_images", lambda i, m, s: ([0.6], "local")):
            rows = run_selfcheck(S)
        self.assertTrue(all(r["ok"] for r in rows))

    def test_api_failure_cooldown(self):
        models.reset_cooldowns()
        s = dataclasses.replace(S, backend="api", hf_token="x", hf_api_base="http://127.0.0.1:1")
        with self.assertRaises(models.ModelUnavailable):
            models.classify_texts(["hello"], "m/x", s)
        self.assertIn("m/x", models._api_off)
        with self.assertRaises(models.ModelUnavailable) as cm:
            models.classify_texts(["hello"], "m/x", s)
        self.assertIn("paused", str(cm.exception))
        models.reset_cooldowns()

    def test_db_migration_from_username_schema(self):
        import sqlite3
        from fakeguard.db import Database
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "old.db")
            c = sqlite3.connect(p)
            c.execute("CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT)")
            c.commit(); c.close()
            db = Database(p)
            db.create_user("a@b.co", "h", "s")
            self.assertEqual(db.get_user("A@B.CO")["email"], "a@b.co")
            self.assertTrue(any(f.startswith("old.db.old-") for f in os.listdir(d)))


if __name__ == "__main__":
    unittest.main()
