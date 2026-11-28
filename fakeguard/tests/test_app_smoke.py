"""Executes app.py end-to-end against a stubbed `streamlit` (the real package is not needed).
Catches NameErrors/typos/logic errors in every page. It does NOT test real browser rendering."""
import os, runpy, sys, tempfile, unittest
from unittest.mock import MagicMock

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class StopRerun(Exception):
    pass


def make_streamlit(page, state, uploads=None, clicks=()):
    st = MagicMock(name="streamlit")
    st.session_state = state
    st.cache_resource = lambda f: f
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    def col():
        c = MagicMock()
        c.button.return_value = False
        c.selectbox.side_effect = lambda label, options, **k: options[0]
        c.text_input.return_value = ""
        return c
    st.columns.side_effect = lambda n, *a, **k: [col() for _ in range(n if isinstance(n, int) else len(n))]
    st.button.side_effect = lambda label, *a, **k: label in clicks
    st.text_input.return_value = ""
    st.text_area.return_value = ""
    st.file_uploader.return_value = None
    st.rerun.side_effect = StopRerun

    def radio(label, options, **k):
        return page if label == "Navigate" else options[0]
    st.radio.side_effect = radio
    st.selectbox.side_effect = lambda label, options, **k: options[0]
    return st


class AppSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ.update(DB_PATH=os.path.join(cls.tmp.name, "t.db"), ADMIN_EMAIL="admin@example.com",
                          ADMIN_PASSWORD="adminpass123", WEB3_PROVIDER_URL="http://127.0.0.1:1",
                          DETECTOR_BACKEND="local", TEXT_MODELS="__missing__/m", IMAGE_MODELS="__missing__/m")
        os.environ.pop("HF_TOKEN", None)
        from fakeguard.auth import ensure_admin
        from fakeguard.config import get_settings
        from fakeguard.db import Database
        ensure_admin(Database(get_settings().db_path), "admin@example.com", "adminpass123")

    def run_app(self, st, **kw):
        saved = sys.modules.get("streamlit")
        sys.modules["streamlit"] = st
        try:
            runpy.run_path(APP, run_name="__main__")
        except StopRerun:
            pass
        finally:
            if saved is None:
                sys.modules.pop("streamlit", None)
            else:
                sys.modules["streamlit"] = saved

    def admin_state(self, role="admin"):
        from fakeguard.db import Database
        from fakeguard.config import get_settings
        u = Database(get_settings().db_path).get_user("admin@example.com")
        return {"user": {"id": u["id"], "email": "admin@example.com", "role": u["role"]}}

    def test_login_screen_and_bad_login(self):
        st = make_streamlit("Analyze", {}, clicks=("Sign in",))
        st.text_input.side_effect = lambda label, **k: "admin@example.com" if "Email" in label else "wrong-password"
        self.run_app(st)
        st.error.assert_called()

    def test_good_login_sets_session(self):
        state = {}
        st = make_streamlit("Analyze", state, clicks=("Sign in",))
        st.text_input.side_effect = lambda label, **k: "admin@example.com" if "Email" in label else "adminpass123"
        self.run_app(st)
        self.assertEqual(state["user"]["role"], "admin")

    def test_all_pages_render_for_admin(self):
        for page in ("Analyze", "History", "Verify", "Admin"):
            st = make_streamlit(page, self.admin_state())
            self.run_app(st)

    def test_text_analysis_then_history_verify_admin(self):
        text = "A repeated sentence for the smoke test of the whole application. " * 6
        state = self.admin_state()
        st = make_streamlit("Analyze", state, clicks=("Analyze text",))
        st.text_area.return_value = text
        self.run_app(st)
        self.assertIn("last", state)
        for page in ("History", "Admin"):
            self.run_app(make_streamlit(page, state))
        st = make_streamlit("Verify", state)
        st.radio.side_effect = lambda label, options, **k: {"Input": "Text", "Navigate": "Verify"}.get(label, options[0])
        st.text_area.return_value = text
        self.run_app(st)
        st.error.assert_called()  # chain unreachable -> explicit error, no fake success

    def test_anchor_without_node_shows_error(self):
        state = self.admin_state()
        self.run_app(self._analyze(state))
        st = make_streamlit("Analyze", state, clicks=("⛓️ Anchor hash on blockchain",))
        self.run_app(st)
        st.error.assert_called()

    def _analyze(self, state):
        st = make_streamlit("Analyze", state, clicks=("Analyze text",))
        st.text_area.return_value = "Another sample text used for the anchor test. " * 6
        return st

    def test_disabled_user_is_logged_out(self):
        from fakeguard.db import Database
        from fakeguard.config import get_settings
        from fakeguard.auth import register_user
        db = Database(get_settings().db_path)
        uid = register_user(db, "zed@example.com", "correcthorse")
        db.set_active(uid, False)
        state = {"user": {"id": uid, "email": "zed@example.com", "role": "user"}}
        st = make_streamlit("Analyze", state)
        self.run_app(st)
        self.assertNotIn("user", state)
        st.warning.assert_called()

    def test_non_admin_has_no_admin_page(self):
        from fakeguard.db import Database
        from fakeguard.config import get_settings
        from fakeguard.auth import register_user
        db = Database(get_settings().db_path)
        uid = register_user(db, "yan@example.com", "correcthorse")
        captured = {}
        st = make_streamlit("Analyze", {"user": {"id": uid, "email": "yan@example.com", "role": "admin"}})  # stale role

        def radio(label, options, **k):
            captured[label] = options
            return options[0]
        st.radio.side_effect = radio
        self.run_app(st)
        self.assertNotIn("Admin", captured["Navigate"])


class AppResultViews(AppSmoke):
    """Renders the rich result views (needs ensemble output, so neural models are stubbed)."""

    def setUp(self):
        from unittest import mock
        from fakeguard import models
        self.patches = [mock.patch.object(models, "classify_texts", lambda t, m, s: ([0.8] * len(t), "local")),
                        mock.patch.object(models, "classify_images", lambda i, m, s: ([0.7] * len(i), "local"))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _upload(self, data, name):
        up = MagicMock()
        up.getvalue.return_value = data
        up.name = name
        return up

    def test_text_view_has_highlights_and_models_table(self):
        state = self.admin_state()
        st = make_streamlit("Analyze", state, clicks=("Analyze text",))
        st.text_area.return_value = "The committee reviewed the annual budget on Tuesday. " * 60
        self.run_app(st)
        html_calls = [c for c in st.markdown.call_args_list if c.kwargs.get("unsafe_allow_html")]
        self.assertTrue(html_calls and "rgba(220,38,38" in html_calls[0].args[0])
        st.error.assert_called()  # 0.8 -> HIGH banner

    def test_html_escaped_in_highlights(self):
        state = self.admin_state()
        st = make_streamlit("Analyze", state, clicks=("Analyze text",))
        st.text_area.return_value = "<script>alert(1)</script> plain words here to be long enough for analysis."
        self.run_app(st)
        html_calls = [c for c in st.markdown.call_args_list if c.kwargs.get("unsafe_allow_html")]
        self.assertNotIn("<script>", html_calls[0].args[0])

    def test_image_view(self):
        from .helpers import noise_image_bytes
        state = self.admin_state()
        st = make_streamlit("Analyze", state, clicks=("Analyze image",))
        st.radio.side_effect = lambda label, options, **k: {"Content type": "Image", "Navigate": "Analyze"}.get(label, options[0])
        st.file_uploader.return_value = self._upload(noise_image_bytes(), "x.png")
        self.run_app(st)
        self.assertTrue(st.image.called)

    def test_video_view(self):
        from .helpers import make_video
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.avi")
            make_video(p)
            data = open(p, "rb").read()
        state = self.admin_state()
        st = make_streamlit("Analyze", state, clicks=("Analyze video",))
        st.radio.side_effect = lambda label, options, **k: {"Content type": "Video", "Navigate": "Analyze"}.get(label, options[0])
        st.file_uploader.return_value = self._upload(data, "v.avi")
        self.run_app(st)
        self.assertTrue(st.line_chart.called)

    def test_system_check_page(self):
        st = make_streamlit("System check", self.admin_state(), clicks=("Run model self-test",))
        self.run_app(st)
        st.dataframe.assert_called()


if __name__ == "__main__":
    unittest.main()
