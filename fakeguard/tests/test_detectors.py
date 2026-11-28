import os, tempfile, unittest
from fakeguard.detectors.text import analyze_text, heuristic_text_features
from fakeguard.detectors.image import analyze_image, forensic_metrics, decode_image
from fakeguard.detectors.video import analyze_video, aggregate
from fakeguard.models import fake_probability, ModelUnavailable, chunk_words
from .helpers import make_settings, noise_image_bytes, smooth_image_bytes, make_video

S = make_settings()


class LabelTests(unittest.TestCase):
    def test_label_mapping(self):
        self.assertAlmostEqual(fake_probability([{"label": "Real", "score": .2}, {"label": "Fake", "score": .8}]), .8)
        self.assertAlmostEqual(fake_probability([{"label": "human", "score": .7}, {"label": "artificial", "score": .3}]), .3)
        self.assertAlmostEqual(fake_probability([{"label": "human", "score": .7}]), .3)

    def test_unknown_labels_rejected(self):
        with self.assertRaises(ModelUnavailable):
            fake_probability([{"label": "LABEL_0", "score": .5}])

    def test_chunking(self):
        self.assertEqual(len(chunk_words("w " * 650)), 3)


class TextTests(unittest.TestCase):
    def test_too_short(self):
        with self.assertRaises(ValueError):
            analyze_text("hi", S)

    def test_fallback_when_model_missing(self):
        r = analyze_text("The quick brown fox jumps over the lazy dog. " * 8, S)
        self.assertFalse(r.model_based)
        self.assertEqual(r.backend, "heuristic")
        self.assertTrue(0 <= r.score <= 1)
        self.assertTrue(any("fallback" in w for w in r.warnings))

    def test_repetitive_scores_higher_than_varied(self):
        rep = "The system is good. The system is good. " * 20
        varied = ("Rain hammered the tin roof while Marta, half asleep, argued with a stubborn kettle. "
                  "Nothing worked! Why does every winter start like this? Coffee, eventually, saved the morning "
                  "though the neighbours' dog disagreed loudly about the whole affair. Odd.")
        self.assertGreater(analyze_text(rep, S).score, analyze_text(varied, S).score)

    def test_features(self):
        f = heuristic_text_features("One two three. Four five six seven.")
        self.assertEqual(f["sentences"], 2)


class ImageTests(unittest.TestCase):
    def test_fallback(self):
        r = analyze_image(noise_image_bytes(), S)
        self.assertFalse(r.model_based)
        self.assertTrue(0 <= r.score <= 1)
        self.assertIn("laplacian_variance", r.details["forensic_metrics"])

    def test_smooth_scores_higher_than_noise(self):
        self.assertGreater(analyze_image(smooth_image_bytes(), S).score, analyze_image(noise_image_bytes(), S).score)

    def test_deterministic(self):
        d = noise_image_bytes(3)
        self.assertEqual(analyze_image(d, S).score, analyze_image(d, S).score)

    def test_bad_bytes(self):
        with self.assertRaises(ValueError):
            analyze_image(b"not an image", S)

    def test_decode_and_metrics(self):
        m = forensic_metrics(decode_image(noise_image_bytes()))
        self.assertEqual(m["size"], "256x256")


class VideoTests(unittest.TestCase):
    def test_fallback_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi")
            make_video(p)
            r = analyze_video(p, S)
        self.assertFalse(r.model_based)
        self.assertEqual(r.details["video"]["frames_analysed"], S.max_video_frames)
        self.assertTrue(0 <= r.score <= 1)

    def test_invalid_video(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.mp4")
            
            with open(p, "wb") as fh:
                fh.write(b"garbage")
            with self.assertRaises(ValueError):
                analyze_video(p, S)

    def test_aggregate(self):
        self.assertAlmostEqual(aggregate([0.5, 0.5, 0.5]), 0.5)
        self.assertGreater(aggregate([0.1, 0.1, 0.9]), aggregate([0.1, 0.1, 0.1]))


if __name__ == "__main__":
    unittest.main()
