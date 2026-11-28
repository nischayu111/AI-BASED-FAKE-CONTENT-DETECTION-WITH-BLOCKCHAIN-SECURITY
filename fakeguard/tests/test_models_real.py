"""Runs the real pretrained models. Skipped unless transformers+torch are installed and
RUN_MODEL_TESTS=1 (first run downloads ~0.5 GB per model)."""
import os, unittest
try:
    import transformers, torch  # noqa
    HAVE = True
except ImportError:
    HAVE = False
from .helpers import make_settings, noise_image_bytes


@unittest.skipUnless(HAVE and os.getenv("RUN_MODEL_TESTS") == "1", "set RUN_MODEL_TESTS=1 with transformers+torch installed")
class RealModelTests(unittest.TestCase):
    def test_text_model_runs(self):
        from fakeguard.config import get_settings
        import dataclasses
        from fakeguard.detectors.text import analyze_text
        s = dataclasses.replace(get_settings(), backend="local")
        r = analyze_text("The committee reviewed the annual budget and approved several amendments. " * 5, s)
        self.assertTrue(r.model_based, r.warnings)
        self.assertTrue(0 <= r.score <= 1)

    def test_image_model_runs(self):
        from fakeguard.config import get_settings
        import dataclasses
        from fakeguard.detectors.image import analyze_image
        s = dataclasses.replace(get_settings(), backend="local")
        r = analyze_image(noise_image_bytes(), s)
        self.assertTrue(r.model_based, r.warnings)
        self.assertTrue(0 <= r.score <= 1)


if __name__ == "__main__":
    unittest.main()
