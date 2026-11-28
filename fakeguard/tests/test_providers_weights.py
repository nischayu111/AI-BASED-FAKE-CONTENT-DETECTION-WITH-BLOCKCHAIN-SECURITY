"""Third-party API integrations tested against SIMULATED HTTP responses (the live services were not reachable
when this was written), plus weight calibration and the evaluate.py logic."""
import dataclasses, importlib.util, json, os, tempfile, unittest
from pathlib import Path
from unittest import mock

from fakeguard import models, providers, risk
from fakeguard.detectors import image as imgdet, text as txtdet, video as viddet
from fakeguard.detectors.base import backend_label, weighted_mean
from .helpers import make_settings, make_video, noise_image_bytes

LONG = "The committee reviewed the annual budget on Tuesday and approved several amendments. " * 40


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b = status, body

    def json(self):
        if self._b is None:
            raise ValueError("no json")
        return self._b


S = make_settings(sightengine_user="u", sightengine_secret="k", sapling_key="sk")
NOHF = ("__missing__/a",)


def S_with(**kw):
    return dataclasses.replace(S, **kw)


class SightengineTests(unittest.TestCase):
    def setUp(self):
        models.reset_cooldowns()

    def test_success_parse_and_request_shape(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"status": "success", "type": {"ai_generated": 0.93}})) as post:
            self.assertAlmostEqual(providers.sightengine_image(b"img", S), 0.93)
        kw = post.call_args.kwargs
        self.assertEqual(kw["data"]["models"], "genai")
        self.assertIn("media", kw["files"])
        self.assertEqual(post.call_args.args[0], providers.SIGHTENGINE_URL)

    def test_error_status_raises_and_pauses(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(401, {"status": "failure", "error": {"message": "bad key"}})):
            with self.assertRaises(models.ModelUnavailable) as cm:
                providers.sightengine_image(b"img", S)
        self.assertIn("bad key", str(cm.exception))
        with mock.patch.object(providers.requests, "post") as post:
            with self.assertRaises(models.ModelUnavailable):
                providers.sightengine_image(b"img", S)
            post.assert_not_called()   # paused

    def test_unexpected_format_is_error_not_guess(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"status": "success", "type": {}})):
            with self.assertRaises(models.ModelUnavailable):
                providers.sightengine_image(b"img", S)

    def test_network_error(self):
        with mock.patch.object(providers.requests, "post", side_effect=providers.requests.ConnectionError("down")):
            with self.assertRaises(models.ModelUnavailable):
                providers.sightengine_image(b"img", S)


class SaplingTests(unittest.TestCase):
    def setUp(self):
        models.reset_cooldowns()

    def test_success(self):
        body = {"score": 0.8, "sentence_scores": [{"sentence": "Hello there.", "score": 0.9}, {"bad": 1}]}
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, body)) as post:
            sc, sents, trunc = providers.sapling_text("Hello there. More.", S)
        self.assertEqual((sc, sents, trunc), (0.8, [("Hello there.", 0.9)], False))
        self.assertEqual(post.call_args.kwargs["json"]["key"], "sk")

    def test_truncation_flag_and_errors(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"score": 0.1})):
            self.assertTrue(providers.sapling_text("a" * (providers.MAX_SAPLING_CHARS + 5), S)[2])
        models.reset_cooldowns()
        with mock.patch.object(providers.requests, "post", return_value=Resp(429, {"msg": "quota"})):
            with self.assertRaises(models.ModelUnavailable):
                providers.sapling_text("x", S)


class Integration(unittest.TestCase):
    def setUp(self):
        models.reset_cooldowns()
        self.hf_text = mock.patch.object(models, "classify_texts", lambda t, m, s: ([0.6] * len(t), "local"))
        self.hf_img = mock.patch.object(models, "classify_images", lambda i, m, s: ([0.4] * len(i), "local"))
        self.hf_text.start(); self.hf_img.start()
        self.s = S_with(text_models=NOHF, image_models=NOHF)

    def tearDown(self):
        self.hf_text.stop(); self.hf_img.stop()

    def test_text_includes_sapling_and_sentence_mapping(self):
        sent = "The committee reviewed the annual budget on Tuesday and approved several amendments."
        body = {"score": 1.0, "sentence_scores": [{"sentence": sent, "score": 1.0}]}
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, body)):
            r = txtdet.analyze_text(LONG, self.s)
        names = [m["model"] for m in r.model_scores]
        self.assertEqual(names, ["__missing__/a", providers.SAPLING_NAME])
        self.assertAlmostEqual(r.score, 0.8, places=3)            # mean(0.6, 1.0)
        self.assertEqual(r.backend, "mixed")
        self.assertTrue(all(p["prob"] > 0.6 for p in r.details["passages"]))

    def test_sapling_failure_is_a_warning_only(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(500, {"e": 1})):
            r = txtdet.analyze_text(LONG, self.s)
        self.assertEqual(len(r.model_scores), 1)
        self.assertTrue(any("Sapling" in w and "skipped" in w for w in r.warnings))

    def test_only_api_when_no_local_models(self):
        with mock.patch.object(models, "classify_texts", side_effect=models.ModelUnavailable("x")), \
             mock.patch.object(providers.requests, "post", return_value=Resp(200, {"score": 0.9})):
            r = txtdet.analyze_text(LONG, self.s)
        self.assertTrue(r.model_based)
        self.assertEqual(r.backend, "sapling-api")
        self.assertAlmostEqual(r.score, 0.9)

    def test_image_with_sightengine(self):
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"status": "success", "type": {"ai_generated": 0.8}})):
            r = imgdet.analyze_image(noise_image_bytes(), self.s)
        self.assertEqual(len(r.model_scores), 2)
        self.assertAlmostEqual(r.score, 0.6, places=3)

    def test_no_keys_means_no_external_calls(self):
        s = S_with(text_models=NOHF, image_models=NOHF, sapling_key=None, sightengine_user=None)
        with mock.patch.object(providers.requests, "post") as post:
            txtdet.analyze_text(LONG, s)
            imgdet.analyze_image(noise_image_bytes(), s)
        post.assert_not_called()

    def test_video_external_frames_off_by_default_and_capped_when_on(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi"); make_video(p)
            with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"status": "success", "type": {"ai_generated": 1.0}})) as post:
                viddet.analyze_video(p, self.s)
                self.assertEqual(post.call_count, 0)
                r = viddet.analyze_video(p, S_with(text_models=NOHF, image_models=NOHF, external_video_frames=3))
                self.assertEqual(post.call_count, 3)
        self.assertEqual(r.details["video"]["external_frames_sent"], 3)
        self.assertEqual(len(r.model_scores), 2)


class Weights(unittest.TestCase):
    def cal(self, data):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        p = Path(d.name) / "c.json"; p.write_text(json.dumps(data))
        return p

    def test_weighted_mean(self):
        self.assertAlmostEqual(weighted_mean([(1.0, 3), (0.0, 1)]), 0.75)
        self.assertAlmostEqual(weighted_mean([(1.0, 0), (0.0, 0)]), 0.5)

    def test_backend_label(self):
        self.assertEqual(backend_label(["sapling-api"]), "sapling-api")
        self.assertEqual(backend_label(["api"]), "hf-api")
        self.assertEqual(backend_label(["local", "api"]), "mixed")

    def test_calibrated_weights_change_ensemble(self):
        cal = self.cal({"text": {"threshold": 50, "weights": {"__missing__/a": 0.0, providers.SAPLING_NAME: 1.0}}})
        s = S_with(text_models=NOHF, calibration_path=cal)
        with mock.patch.object(models, "classify_texts", lambda t, m, s_: ([0.0] * len(t), "local")), \
             mock.patch.object(providers.requests, "post", return_value=Resp(200, {"score": 0.9})):
            r = txtdet.analyze_text(LONG, s)
        self.assertAlmostEqual(r.score, 0.9, places=3)            # zero-weighted model ignored
        self.assertEqual(r.model_scores[0]["weight"], 0.0)

    def test_bad_calibration_file_gives_equal_weights(self):
        p = Path(tempfile.mkdtemp()) / "c.json"; p.write_text("{oops")
        from fakeguard.calibration import get_weights
        self.assertEqual(get_weights("text", S_with(calibration_path=p)), {})


class EvaluateLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py")
        cls.ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.ev)

    def samples(self):
        out = []
        for i in range(10):                      # "good" separates classes, "bad" is random-ish, "coin" always .5
            out.append({"label": 0, "probs": {"good": 0.1, "bad": 0.6 if i % 2 else 0.4, "coin": 0.5}, "flag": False, "score": 0.2})
            out.append({"label": 1, "probs": {"good": 0.9, "bad": 0.6 if i % 2 else 0.4, "coin": 0.5}, "flag": False, "score": 0.8})
        return out

    def test_stats_and_weights(self):
        st = self.ev.source_stats(self.samples())
        self.assertAlmostEqual(st["good"]["balanced_acc"], 1.0)
        w = self.ev.derive_weights(st)
        self.assertEqual(w["good"], 1.0)
        self.assertEqual(w["coin"], 0.0)
        self.assertLess(w["bad"], 0.5)

    def test_all_chance_gives_no_weights(self):
        st = {"a": {"balanced_acc": 0.5}, "b": {"balanced_acc": 0.4}}
        self.assertEqual(self.ev.derive_weights(st), {})

    def test_ensemble_uses_weights_and_metadata_override(self):
        s = {"probs": {"a": 0.2, "b": 0.8}, "flag": False, "score": 0.5}
        self.assertAlmostEqual(self.ev.ensemble_score(s, {"a": 1, "b": 3}), 65.0)
        self.assertGreaterEqual(self.ev.ensemble_score({**s, "flag": True}, {}), 97)
        self.assertAlmostEqual(self.ev.ensemble_score({"probs": {}, "flag": False, "score": 0.3}, {}), 30.0)

    def test_weighting_improves_ensemble_accuracy_on_toy_data(self):
        smp = self.samples(); labels = [x["label"] for x in smp]
        eq = self.ev.confusion([self.ev.ensemble_score(x, {}) for x in smp], labels, 50)["balanced_acc"]
        wt = self.ev.confusion([self.ev.ensemble_score(x, self.ev.derive_weights(self.ev.source_stats(smp))) for x in smp], labels, 50)["balanced_acc"]
        self.assertGreaterEqual(wt, eq)


class SelfcheckProviders(unittest.TestCase):
    def test_provider_rows_present_when_keys_set(self):
        from fakeguard.selfcheck import run_selfcheck
        with mock.patch.object(providers.requests, "post", return_value=Resp(200, {"score": 0.5, "status": "success", "type": {"ai_generated": 0.5}})):
            rows = run_selfcheck(S)
        names = [r["model"] for r in rows]
        self.assertIn(providers.SAPLING_NAME, names)
        self.assertIn(providers.SIGHTENGINE_NAME, names)
        self.assertTrue(all(r["ok"] for r in rows if r["model"] in (providers.SAPLING_NAME, providers.SIGHTENGINE_NAME)))


if __name__ == "__main__":
    unittest.main()
