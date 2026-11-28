"""SQLite persistence: users and analysis history."""
from __future__ import annotations
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT UNIQUE NOT NULL COLLATE NOCASE,
  password_hash TEXT NOT NULL,
  salt TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user','admin')),
  active INTEGER NOT NULL DEFAULT 1,
  failed_attempts INTEGER NOT NULL DEFAULT 0,
  locked_until REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  content_type TEXT NOT NULL CHECK(content_type IN ('text','image','video')),
  label TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  risk_score REAL NOT NULL,
  risk_level TEXT NOT NULL,
  reliability TEXT NOT NULL,
  method TEXT NOT NULL,
  details_json TEXT NOT NULL,
  tx_hash TEXT,
  block_number INTEGER,
  chain_address TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_an_hash ON analyses(sha256);
CREATE INDEX IF NOT EXISTS idx_an_user ON analyses(user_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Database:
    def __init__(self, path):
        self.path = str(path)
        self._keep = None
        if self.path == ":memory:":  # one shared connection for in-memory DBs
            self._keep = sqlite3.connect(":memory:", check_same_thread=False)
            self._keep.row_factory = sqlite3.Row
        else:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._migrate_old_schema()
        c = self._conn()
        try:
            c.executescript(SCHEMA)
            c.commit()
        finally:
            self._release(c)

    def _migrate_old_schema(self):
        """v1.0 databases used usernames. Back the old file up and start fresh (email login needs new accounts)."""
        if not Path(self.path).exists():
            return
        c = sqlite3.connect(self.path)
        try:
            cols = [r[1] for r in c.execute("PRAGMA table_info(users)")]
        finally:
            c.close()
        if cols and "email" not in cols:
            Path(self.path).replace(self.path + f".old-{int(time.time())}")

    def _conn(self):
        if self._keep is not None:
            return self._keep
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        return c

    def _release(self, c):
        if self._keep is None:
            c.close()

    def _run(self, sql, params=(), *, one=False, many=False, commit=False):
        c = self._conn()
        try:
            cur = c.execute(sql, params)
            if commit:
                c.commit()
            if one:
                r = cur.fetchone()
                return dict(r) if r else None
            if many:
                return [dict(r) for r in cur.fetchall()]
            return cur.lastrowid
        finally:
            self._release(c)

    # ---- users ----
    def create_user(self, email, password_hash, salt, role="user") -> int:
        return self._run("INSERT INTO users(email,password_hash,salt,role,created_at) VALUES(?,?,?,?,?)",
                         (email, password_hash, salt, role, now_iso()), commit=True)

    def get_user(self, email) -> Optional[Dict]:
        return self._run("SELECT * FROM users WHERE email=?", ((email or "").strip().lower(),), one=True)

    def get_user_by_id(self, uid) -> Optional[Dict]:
        return self._run("SELECT * FROM users WHERE id=?", (uid,), one=True)

    def list_users(self) -> List[Dict]:
        return self._run("SELECT id,email,role,active,created_at FROM users ORDER BY id", many=True)

    def count_admins(self) -> int:
        return self._run("SELECT COUNT(*) n FROM users WHERE role='admin' AND active=1", one=True)["n"]

    def set_role(self, uid, role):
        self._run("UPDATE users SET role=? WHERE id=?", (role, uid), commit=True)

    def set_active(self, uid, active: bool):
        self._run("UPDATE users SET active=? WHERE id=?", (int(active), uid), commit=True)

    def set_password(self, uid, password_hash, salt):
        self._run("UPDATE users SET password_hash=?, salt=?, failed_attempts=0, locked_until=0 WHERE id=?",
                  (password_hash, salt, uid), commit=True)

    def delete_user(self, uid):
        self._run("DELETE FROM analyses WHERE user_id=?", (uid,), commit=True)
        self._run("DELETE FROM users WHERE id=?", (uid,), commit=True)

    def record_login(self, uid, success: bool, max_fail=5, lock_seconds=300):
        if success:
            self._run("UPDATE users SET failed_attempts=0, locked_until=0 WHERE id=?", (uid,), commit=True)
            return
        u = self.get_user_by_id(uid)
        n = u["failed_attempts"] + 1
        lock = time.time() + lock_seconds if n >= max_fail else 0
        self._run("UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?",
                  (0 if lock else n, lock, uid), commit=True)

    # ---- analyses ----
    def add_analysis(self, user_id, content_type, label, sha256, risk_score, risk_level,
                     reliability, method, details: Dict[str, Any]) -> int:
        return self._run(
            """INSERT INTO analyses(user_id,content_type,label,sha256,risk_score,risk_level,
               reliability,method,details_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (user_id, content_type, label, sha256, risk_score, risk_level, reliability, method,
             json.dumps(details, default=str), now_iso()), commit=True)

    def set_chain(self, analysis_id, tx_hash, block_number, address):
        self._run("UPDATE analyses SET tx_hash=?, block_number=?, chain_address=? WHERE id=?",
                  (tx_hash, block_number, address, analysis_id), commit=True)

    def get_analysis(self, aid) -> Optional[Dict]:
        r = self._run("""SELECT a.*, u.email FROM analyses a JOIN users u ON u.id=a.user_id
                         WHERE a.id=?""", (aid,), one=True)
        if r:
            r["details"] = json.loads(r.pop("details_json"))
        return r

    def list_analyses(self, user_id=None, limit=500) -> List[Dict]:
        q = """SELECT a.id,a.created_at,u.email,a.content_type,a.label,a.sha256,a.risk_score,
                      a.risk_level,a.reliability,a.method,a.tx_hash,a.block_number
               FROM analyses a JOIN users u ON u.id=a.user_id"""
        p: tuple = ()
        if user_id is not None:
            q += " WHERE a.user_id=?"
            p = (user_id,)
        q += " ORDER BY a.id DESC LIMIT ?"
        return self._run(q, p + (limit,), many=True)

    def find_by_hash(self, sha256) -> List[Dict]:
        return self._run("""SELECT a.id,a.created_at,u.email,a.content_type,a.label,a.risk_score,
                                   a.risk_level,a.tx_hash FROM analyses a JOIN users u ON u.id=a.user_id
                            WHERE a.sha256=? ORDER BY a.id""", (sha256,), many=True)

    def stats(self) -> Dict[str, Any]:
        s = {
            "users": self._run("SELECT COUNT(*) n FROM users", one=True)["n"],
            "analyses": self._run("SELECT COUNT(*) n FROM analyses", one=True)["n"],
            "anchored": self._run("SELECT COUNT(*) n FROM analyses WHERE tx_hash IS NOT NULL", one=True)["n"],
        }
        s["by_type"] = {r["content_type"]: r["n"] for r in self._run(
            "SELECT content_type, COUNT(*) n FROM analyses GROUP BY content_type", many=True)}
        s["by_level"] = {r["risk_level"]: r["n"] for r in self._run(
            "SELECT risk_level, COUNT(*) n FROM analyses GROUP BY risk_level", many=True)}
        return s
