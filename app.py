"""FakeGuard - AI fake-content detection with blockchain anchoring (Streamlit UI)."""
import base64
import html

import pandas as pd
import streamlit as st

from fakeguard import pipeline
from fakeguard.auth import AuthError, authenticate, ensure_admin, hash_password, register_user
from fakeguard.blockchain import BlockchainClient, BlockchainError
from fakeguard.config import get_settings
from fakeguard.db import Database
from fakeguard.hashing import is_valid_sha256, sha256_bytes, sha256_text
from fakeguard.report import build_report
from fakeguard.selfcheck import run_selfcheck

st.set_page_config(page_title="FakeGuard", page_icon="🛡️", layout="wide")
S = get_settings()


@st.cache_resource
def get_db():
    db = Database(S.db_path)
    pw = S.admin_password
    if pw and pw != "__GENERATED__":  # never accept the .env.example placeholder
        ensure_admin(db, S.admin_email, pw)
    return db


DB = get_db()
CHAIN = BlockchainClient(S)
LEVEL_ICON = {"LOW": "🟢", "MEDIUM": "🟠", "HIGH": "🔴", "INCONCLUSIVE": "⚪"}


# ----------------------------------------------------------------- auth screens
def login_screen():
    st.title("🛡️ FakeGuard")
    st.caption("AI-generated / manipulated content detection with blockchain-anchored integrity records")
    tabs = st.tabs(["Sign in", "Register"] if S.allow_registration else ["Sign in"])
    with tabs[0]:
        e = st.text_input("Email", key="li_e")
        p = st.text_input("Password", type="password", key="li_p")
        if st.button("Sign in", type="primary"):
            try:
                st.session_state["user"] = authenticate(DB, e, p)
                st.rerun()
            except AuthError as ex:
                st.error(str(ex))
    if S.allow_registration:
        with tabs[1]:
            e = st.text_input("Email address", key="rg_e")
            p = st.text_input("Password (min 8 characters)", type="password", key="rg_p")
            p2 = st.text_input("Confirm password", type="password", key="rg_p2")
            if st.button("Create account"):
                if p != p2:
                    st.error("Passwords do not match")
                else:
                    try:
                        register_user(DB, e, p)
                        st.success("Account created. You can sign in now.")
                    except AuthError as ex:
                        st.error(str(ex))


# ----------------------------------------------------------------- result rendering
def _highlight_html(passages):
    spans = []
    for p in passages:
        q = p["prob"]
        color = "220,38,38" if q >= 0.5 else "34,160,80"
        alpha = 0.12 + 0.43 * abs(q - 0.5) * 2
        spans.append(f'<span title="P(AI)={q:.2f}" style="background:rgba({color},{alpha:.2f});'
                     f'padding:2px 3px;border-radius:3px;line-height:1.9">{html.escape(p["text"])}</span>')
    return " ".join(spans)


def _render_type_details(a):
    d = a["details"]
    if a["content_type"] == "text" and d.get("passages"):
        st.subheader("Passage-level view")
        if d.get("models"):
            st.caption("Red = passage the ensemble rates as likely AI-written, green = likely human. Hover for the value.")
            st.markdown(_highlight_html(d["passages"]), unsafe_allow_html=True)
        with st.expander("Stylometric statistics"):
            st.json(d.get("stylometry", {}))
    elif a["content_type"] == "image":
        c1, c2 = st.columns(2)
        if d.get("ela_heatmap_b64"):
            c1.image(base64.b64decode(d["ela_heatmap_b64"]), caption="Error-level-analysis heatmap")
        meta = d.get("metadata", {})
        with c2:
            st.markdown("**File metadata**")
            if meta.get("exif"):
                st.json(meta["exif"])
            for n in meta.get("notes", []):
                st.caption("• " + n)
        with st.expander("Forensic metrics"):
            st.json(d.get("forensic_metrics", {}))
    elif a["content_type"] == "video":
        if d.get("frame_probabilities"):
            st.subheader("Frame timeline (P(AI) per sampled frame)")
            st.line_chart(pd.Series(d["frame_probabilities"], name="P(AI)"))
        tops = d.get("top_frames", [])
        if tops:
            st.subheader("Most suspicious frames")
            cols = st.columns(len(tops))
            for col, f in zip(cols, tops):
                col.image(base64.b64decode(f["jpeg_b64"]), caption=f"frame {f['frame']} - P(AI) {f['prob']:.2f}")
        with st.expander("Video info"):
            st.json(d.get("video", {}))


def show_analysis(aid: int, allow_anchor: bool = True):
    a = DB.get_analysis(aid)
    if not a:
        st.warning("Analysis not found")
        return
    user = st.session_state["user"]
    if a["email"] != user["email"] and user["role"] != "admin":
        st.error("Not allowed")
        return
    d = a["details"]
    banner = {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}.get(a["risk_level"], st.info)
    banner(f"{LEVEL_ICON.get(a['risk_level'], '')} **{d.get('verdict') or a['risk_level']}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk score", f"{a['risk_score']} / 100")
    c2.metric("Risk level", a["risk_level"])
    c3.metric("Signal strength", f"{d.get('signal_strength', 0)} / 100")
    c4.metric("Model agreement", d.get("agreement", "-"))
    st.progress(int(max(0, min(100, a["risk_score"]))))
    st.caption(f"Reliability: {a['reliability']} - decision threshold {d.get('threshold', 50)} "
               "(bands: LOW below threshold-15, HIGH from threshold+15). Scores are not calibrated probabilities.")
    for e in d.get("evidence", []):
        st.markdown("- " + e)
    for w in d.get("warnings", []):
        st.warning(w)
    if d.get("models"):
        st.subheader("Per-model results")
        st.dataframe(pd.DataFrame(d["models"]).rename(columns={"prob": "P(AI)"}), hide_index=True)
    _render_type_details(a)

    st.divider()
    st.markdown(f"**SHA-256:** `{a['sha256']}`")
    if a["tx_hash"]:
        st.success(f"Anchored on-chain - tx `{a['tx_hash']}` - block {a['block_number']} - "
                   f"contract `{a['chain_address']}`")
    elif allow_anchor:
        if st.button("⛓️ Anchor hash on blockchain", key=f"anch_{aid}"):
            try:
                with st.spinner("Sending transaction to Ganache..."):
                    out = pipeline.anchor(DB, aid, CHAIN)
                st.success(f"Confirmed in block {out['block_number']}: {out['tx_hash']}")
                st.rerun()
            except BlockchainError as e:
                st.error(str(e))
    with st.expander("Technical details"):
        st.json({k: v for k, v in d.items() if k not in
                 ("warnings", "passages", "ela_heatmap_b64", "top_frames", "frame_probabilities", "models", "evidence")})
    onchain = None
    if a["tx_hash"]:
        try:
            onchain = CHAIN.verify(a["sha256"])
        except BlockchainError:
            pass
    st.download_button("📄 Download PDF report", build_report(a, onchain),
                       file_name=f"fakeguard_report_{aid}.pdf", mime="application/pdf", key=f"pdf_{aid}")


# ----------------------------------------------------------------- pages
def page_analyze():
    st.header("Analyze content")
    kind = st.radio("Content type", ["Text", "Image", "Video"], horizontal=True)
    user = st.session_state["user"]
    try:
        if kind == "Text":
            text = st.text_area("Paste text (150+ words gives the most reliable result)", height=240)
            if st.button("Analyze text", type="primary"):
                with st.spinner("Running detector ensemble (first run may download models)..."):
                    aid, _ = pipeline.run_text(DB, user["id"], text, S)
                st.session_state["last"] = aid
        elif kind == "Image":
            f = st.file_uploader("Upload image (original file works best; screenshots/re-saves lose metadata)",
                                 type=["jpg", "jpeg", "png", "webp", "bmp"])
            if f:
                st.image(f, width=360)
            if f and st.button("Analyze image", type="primary"):
                with st.spinner("Running detector ensemble..."):
                    aid, _ = pipeline.run_image(DB, user["id"], f.getvalue(), f.name, S)
                st.session_state["last"] = aid
        else:
            f = st.file_uploader("Upload video (max %d MB)" % S.max_video_mb,
                                 type=["mp4", "avi", "mov", "mkv", "webm"])
            if f and st.button("Analyze video", type="primary"):
                with st.spinner(f"Sampling up to {S.max_video_frames} frames and running detector ensemble..."):
                    aid, _ = pipeline.run_video(DB, user["id"], f.getvalue(), f.name, S)
                st.session_state["last"] = aid
    except ValueError as e:
        st.error(str(e))
    if st.session_state.get("last"):
        st.divider()
        show_analysis(st.session_state["last"])


def page_history():
    st.header("History")
    user = st.session_state["user"]
    rows = DB.list_analyses(user["id"])
    if not rows:
        st.info("No analyses yet.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df[["id", "created_at", "content_type", "label", "risk_score", "risk_level", "tx_hash"]],
                 hide_index=True)
    aid = st.selectbox("Open analysis", [r["id"] for r in rows])
    show_analysis(aid)


def page_verify():
    st.header("Verify integrity")
    st.caption("Recompute the SHA-256 of content and look it up locally and on the blockchain.")
    mode = st.radio("Input", ["File", "Text", "Paste SHA-256"], horizontal=True)
    digest = None
    if mode == "File":
        f = st.file_uploader("Any file", key="vf")
        if f:
            digest = sha256_bytes(f.getvalue())
    elif mode == "Text":
        t = st.text_area("Exact text", key="vt")
        if t:
            digest = sha256_text(t)
    else:
        h = st.text_input("SHA-256 (64 hex chars)").strip().lower()
        if h:
            if is_valid_sha256(h):
                digest = h
            else:
                st.error("Not a valid SHA-256")
    if not digest:
        return
    st.code(digest)
    local = DB.find_by_hash(digest)
    user = st.session_state["user"]
    if user["role"] != "admin":
        local = [r for r in local if r["email"] == user["email"]]
    st.subheader("Local database")
    if local:
        st.dataframe(pd.DataFrame(local), hide_index=True)
    else:
        st.info("No local record.")
    st.subheader("Blockchain")
    try:
        r = CHAIN.verify(digest)
        if r["exists"]:
            st.success(f"✅ Registered on-chain at {r['timestamp_utc']} by {r['submitter']} "
                       f"(type: {r['content_type']}, risk score at registration: {r['risk_score']})")
            st.caption("A match proves this exact content was registered at that time; "
                       "any 1-byte change produces a different hash.")
        else:
            st.warning("No on-chain record for this hash.")
    except BlockchainError as e:
        st.error(str(e))


def page_system():
    st.header("System check")
    st.caption("Tests every configured AI model on a tiny sample. If a model fails here, results fall back to "
               "weaker methods - fix the error shown and re-run.")
    st.write(f"Backend mode: **{S.backend}** - HF token: **{'set' if S.hf_token else 'not set'}** - "
             f"Sightengine key: **{'set' if S.sightengine_user and S.sightengine_secret else 'not set'}** - "
             f"Sapling key: **{'set' if S.sapling_key else 'not set'}**")
    if S.sightengine_user or S.sapling_key:
        st.caption("External APIs receive your content when their keys are set.")
    if st.button("Run model self-test", type="primary"):
        with st.spinner("Loading models (first run downloads them, can take several minutes)..."):
            rows = run_selfcheck(S)
        st.session_state["selfcheck"] = rows
    rows = st.session_state.get("selfcheck")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        ok = sum(r["ok"] for r in rows)
        (st.success if ok == len(rows) else st.warning)(f"{ok} of {len(rows)} models working")
    st.subheader("Blockchain")
    st.json(CHAIN.status())


def page_admin():
    st.header("Admin dashboard")
    stt = DB.stats()
    c = st.columns(3)
    c[0].metric("Users", stt["users"])
    c[1].metric("Analyses", stt["analyses"])
    c[2].metric("Anchored on-chain", stt["anchored"])
    l, r = st.columns(2)
    with l:
        st.subheader("By content type")
        if stt["by_type"]:
            st.bar_chart(pd.Series(stt["by_type"]))
    with r:
        st.subheader("By risk level")
        if stt["by_level"]:
            st.bar_chart(pd.Series(stt["by_level"]))

    st.subheader("Users")
    users = DB.list_users()
    st.dataframe(pd.DataFrame(users), hide_index=True)
    me = st.session_state["user"]
    with st.expander("Manage users"):
        name = st.selectbox("User (email)", [u["email"] for u in users])
        target = DB.get_user(name)
        a, b, d = st.columns(3)
        new_role = a.selectbox("Role", ["user", "admin"], index=0 if target["role"] == "user" else 1)
        if a.button("Set role"):
            if target["id"] == me["id"] and new_role != "admin":
                st.error("You cannot demote yourself.")
            else:
                DB.set_role(target["id"], new_role)
                st.rerun()
        if b.button("Enable / disable"):
            if target["id"] == me["id"]:
                st.error("You cannot disable yourself.")
            else:
                DB.set_active(target["id"], not target["active"])
                st.rerun()
        if d.button("Delete user (and history)"):
            if target["id"] == me["id"]:
                st.error("You cannot delete yourself.")
            else:
                DB.delete_user(target["id"])
                st.rerun()
        pw = st.text_input("Reset password to", type="password")
        if st.button("Reset password") and len(pw) >= 8:
            h, s = hash_password(pw)
            DB.set_password(target["id"], h, s)
            st.success("Password updated")
    with st.expander("Create user"):
        ne = st.text_input("Email", key="cu")
        np_ = st.text_input("Password", type="password", key="cp")
        nr = st.selectbox("Role", ["user", "admin"], key="cr")
        if st.button("Create"):
            try:
                register_user(DB, ne, np_, nr)
                st.success("Created")
                st.rerun()
            except AuthError as e:
                st.error(str(e))

    st.subheader("All analyses")
    rows = DB.list_analyses(None, 2000)
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True)
        st.download_button("Export CSV", df.to_csv(index=False).encode(), "analyses.csv", "text/csv")
        aid = st.selectbox("Open analysis", [r["id"] for r in rows], key="adm_open")
        show_analysis(aid, allow_anchor=True)


# ----------------------------------------------------------------- main
def main():
    if "user" not in st.session_state:
        login_screen()
        return
    # Re-validate the session against the DB: disabled/deleted users are logged out, role changes apply.
    fresh = DB.get_user_by_id(st.session_state["user"]["id"])
    if not fresh or not fresh["active"]:
        st.session_state.clear()
        st.warning("Your account is no longer active.")
        login_screen()
        return
    user = st.session_state["user"] = {"id": fresh["id"], "email": fresh["email"], "role": fresh["role"]}
    with st.sidebar:
        st.title("🛡️ FakeGuard")
        st.write(f"Signed in as **{user['email']}** ({user['role']})")
        pages = ["Analyze", "History", "Verify", "System check"] + (["Admin"] if user["role"] == "admin" else [])
        page = st.radio("Navigate", pages)
        stt = CHAIN.status()
        st.caption("⛓️ Ganache: " + ("connected" if stt.get("connected") else "not connected"))
        if stt.get("connected") and not stt.get("contract"):
            st.caption("Contract not deployed")
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
    {"Analyze": page_analyze, "History": page_history, "Verify": page_verify,
     "System check": page_system, "Admin": page_admin}[page]()


main()
