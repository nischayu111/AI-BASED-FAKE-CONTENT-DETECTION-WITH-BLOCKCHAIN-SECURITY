import io, os, tempfile, unittest
from fakeguard import auth, hashing
from fakeguard.db import Database
from fakeguard.risk import compute_risk, level_for
from fakeguard.detectors.base import DetectionResult


class HashingTests(unittest.TestCase):
    def test_known_vector(self):
        self.assertEqual(hashing.sha256_text("abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_stream_equals_bytes(self):
        data = os.urandom(3_000_000)
        self.assertEqual(hashing.sha256_stream(io.BytesIO(data)), hashing.sha256_bytes(data))

    def test_validator(self):
        self.assertTrue(hashing.is_valid_sha256("a" * 64))
        self.assertFalse(hashing.is_valid_sha256("xyz"))
        self.assertFalse(hashing.is_valid_sha256("g" * 64))


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")

    def test_register_and_login(self):
        auth.register_user(self.db, "alice@example.com", "correcthorse")
        u = auth.authenticate(self.db, "ALICE@EXAMPLE.COM", "correcthorse")
        self.assertEqual(u["role"], "user")

    def test_wrong_password_and_lockout(self):
        auth.register_user(self.db, "bob@example.com", "correcthorse")
        for _ in range(5):
            with self.assertRaises(auth.AuthError):
                auth.authenticate(self.db, "bob@example.com", "wrong")
        with self.assertRaises(auth.AuthError) as cm:
            auth.authenticate(self.db, "bob@example.com", "correcthorse")
        self.assertIn("Too many", str(cm.exception))

    def test_validation_and_duplicates(self):
        with self.assertRaises(auth.AuthError):
            auth.register_user(self.db, "not-an-email", "correcthorse")
        with self.assertRaises(auth.AuthError):
            auth.register_user(self.db, "carol@example.com", "short")
        auth.register_user(self.db, "carol@example.com", "correcthorse")
        with self.assertRaises(auth.AuthError):
            auth.register_user(self.db, "Carol", "correcthorse")

    def test_password_not_stored_plain(self):
        auth.register_user(self.db, "dave@example.com", "correcthorse")
        self.assertNotIn("correcthorse", str(self.db.get_user("dave@example.com")))

    def test_disabled_account(self):
        uid = auth.register_user(self.db, "erin@example.com", "correcthorse")
        self.db.set_active(uid, False)
        with self.assertRaises(auth.AuthError):
            auth.authenticate(self.db, "erin@example.com", "correcthorse")

    def test_ensure_admin(self):
        self.assertTrue(auth.ensure_admin(self.db, "admin@example.com", "adminpass123"))
        self.assertFalse(auth.ensure_admin(self.db, "admin@example.com", "adminpass123"))
        self.assertEqual(auth.authenticate(self.db, "admin@example.com", "adminpass123")["role"], "admin")


class DbTests(unittest.TestCase):
    def test_analysis_roundtrip_and_stats(self):
        db = Database(":memory:")
        uid = auth.register_user(db, "frank@example.com", "correcthorse")
        aid = db.add_analysis(uid, "text", "hello", "a" * 64, 42.5, "MEDIUM", "model-based", "m", {"k": 1})
        db.set_chain(aid, "0xabc", 7, "0xcontract")
        a = db.get_analysis(aid)
        self.assertEqual(a["details"], {"k": 1})
        self.assertEqual(a["block_number"], 7)
        self.assertEqual(len(db.find_by_hash("a" * 64)), 1)
        st = db.stats()
        self.assertEqual((st["analyses"], st["anchored"]), (1, 1))
        self.assertEqual(st["by_level"], {"MEDIUM": 1})

    def test_file_db_persists(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.db")
            auth.register_user(Database(p), "gina@example.com", "correcthorse")
            self.assertIsNotNone(Database(p).get_user("gina@example.com"))

    def test_delete_user_cascades(self):
        db = Database(":memory:")
        uid = auth.register_user(db, "hank@example.com", "correcthorse")
        db.add_analysis(uid, "text", "x", "b" * 64, 1, "LOW", "r", "m", {})
        db.delete_user(uid)
        self.assertEqual(db.stats()["analyses"], 0)


class RiskTests(unittest.TestCase):
    def mk(self, score, model):
        return DetectionResult("text", score, "m", model)

    def test_levels(self):
        self.assertEqual(level_for(10), "LOW")
        self.assertEqual(level_for(50), "MEDIUM")
        self.assertEqual(level_for(90), "HIGH")

    def test_model_score_passthrough(self):
        r = compute_risk(self.mk(0.9, True))
        self.assertEqual((r.score, r.level, r.reliability), (90.0, "HIGH", "model-based"))

    def test_heuristic_is_shrunk(self):
        r = compute_risk(self.mk(1.0, False))
        self.assertEqual(r.score, 80.0)
        self.assertIn("low reliability", r.reliability)


if __name__ == "__main__":
    unittest.main()
