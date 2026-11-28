import os, tempfile, unittest
from fakeguard import auth, pipeline
from fakeguard.db import Database
from fakeguard.hashing import sha256_bytes, sha256_text
from fakeguard.report import build_report
from .helpers import make_settings, noise_image_bytes, make_video

S = make_settings()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.uid = auth.register_user(self.db, "ivy@example.com", "correcthorse")

    def test_text_end_to_end(self):
        t = "Plain words repeated for testing purposes only. " * 6
        aid, h = pipeline.run_text(self.db, self.uid, t, S)
        self.assertEqual(h, sha256_text(t))
        a = self.db.get_analysis(aid)
        self.assertEqual(a["sha256"], h)
        self.assertIn("warnings", a["details"])

    def test_image_and_video_end_to_end(self):
        d = noise_image_bytes()
        aid, h = pipeline.run_image(self.db, self.uid, d, "x.png", S)
        self.assertEqual(h, sha256_bytes(d))
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "v.avi")
            make_video(p)
            with open(p, "rb") as fh:
                data = fh.read()
        vid, vh = pipeline.run_video(self.db, self.uid, data, "v.avi", S)
        self.assertEqual(vh, sha256_bytes(data))
        self.assertEqual(self.db.get_analysis(vid)["content_type"], "video")

    def test_video_size_limit(self):
        import dataclasses
        tiny = dataclasses.replace(S, max_video_mb=0)
        with self.assertRaises(ValueError):
            pipeline.run_video(self.db, self.uid, b"x" * 10, "v.mp4", tiny)

    def test_anchor_uses_client(self):
        aid, h = pipeline.run_text(self.db, self.uid, "Some sample text for anchoring tests. " * 4, S)

        class Fake:  # stands in only for unit-testing DB bookkeeping; real chain test is in test_blockchain.py
            def register(self, sha, risk, ctype):
                assert sha == h
                return {"tx_hash": "0x1", "block_number": 5, "contract": "0xC"}
        pipeline.anchor(self.db, aid, Fake())
        self.assertEqual(self.db.get_analysis(aid)["block_number"], 5)

    def test_pdf_report(self):
        aid, _ = pipeline.run_image(self.db, self.uid, noise_image_bytes(), "a<b>.png", S)
        pdf = build_report(self.db.get_analysis(aid))
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1500)
        self.db.set_chain(aid, "0xabc", 3, "0xdef")
        self.assertTrue(build_report(self.db.get_analysis(aid), {"exists": True}).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
