"""Persistent memory of the agent: trades, decisions, lessons, strategy versions, key/value state."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from .config import StrategyParams

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id TEXT PRIMARY KEY, mode TEXT, symbol TEXT, side TEXT, strategy TEXT, params_version TEXT,
    qty REAL, entry_price REAL, entry_time INTEGER, initial_stop REAL, risk_amount REAL,
    exit_price REAL, exit_time INTEGER, exit_reason TEXT, pnl REAL, r_multiple REAL,
    mae_r REAL, mfe_r REAL, bars_held INTEGER, regime TEXT, cycle_phase TEXT,
    context TEXT, tags TEXT, reflected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS decisions (ts INTEGER, mode TEXT, symbol TEXT, event TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS lessons (id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER, source TEXT,
    kind TEXT, text TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS versions (version TEXT PRIMARY KEY, created INTEGER, parent TEXT,
    status TEXT, reason TEXT, params TEXT, metrics TEXT);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS experiments (fingerprint TEXT, champion TEXT, name TEXT, first_tested INTEGER,
    last_tested INTEGER, times INTEGER, passed INTEGER, mean_score REAL, reason TEXT,
    PRIMARY KEY(fingerprint, champion));
CREATE TABLE IF NOT EXISTS equity (ts INTEGER, mode TEXT, equity REAL);
"""


class Journal:
    def __init__(self, path: Path, default_params: Optional[StrategyParams] = None):
        self.default_params = default_params or StrategyParams()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---- kv ------------------------------------------------------------------------------
    def get(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))
        self.db.commit()

    # ---- trades --------------------------------------------------------------------------
    def record_trade(self, row: dict, mode: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO trades (id, mode, symbol, side, strategy, params_version, qty, entry_price,"
            " entry_time, initial_stop, risk_amount, exit_price, exit_time, exit_reason, pnl, r_multiple, mae_r,"
            " mfe_r, bars_held, regime, cycle_phase, context) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["id"], mode, row["symbol"], row["side"], row["strategy"], row["params_version"], row["qty"],
             row["entry_price"], row["entry_time"], row["initial_stop"], row["risk_amount"], row["exit_price"],
             row["exit_time"], row["exit_reason"], row["pnl"], row["r_multiple"], row["mae_r"], row["mfe_r"],
             row["bars_held"], row["regime"], row["cycle_phase"], json.dumps(row["context"], default=str)))
        self.db.commit()

    def trades(self, mode: Optional[str] = None, limit: int = 1000) -> list[dict]:
        q = "SELECT * FROM trades" + (" WHERE mode=?" if mode else "") + " ORDER BY exit_time DESC LIMIT ?"
        rows = self.db.execute(q, ((mode, limit) if mode else (limit,))).fetchall()
        return [dict(r) | {"context": json.loads(r["context"] or "{}"),
                           "tags": json.loads(r["tags"] or "[]")} for r in rows]

    def unreflected(self) -> list[dict]:
        return [t for t in self.trades() if not t["reflected"]]

    def mark_reflected(self, trade_id: str, tags: list[str]) -> None:
        self.db.execute("UPDATE trades SET reflected=1, tags=? WHERE id=?", (json.dumps(tags), trade_id))
        self.db.commit()

    # ---- decisions / lessons / equity ------------------------------------------------------
    def decision(self, mode: str, info: dict) -> None:
        self.db.execute("INSERT INTO decisions VALUES (?,?,?,?,?)",
                        (int(info.get("time") or time.time() * 1000), mode, info.get("symbol"),
                         info.get("event"), json.dumps(info, default=str)))
        self.db.commit()

    def lesson(self, source: str, kind: str, text: str, data: Optional[dict] = None) -> None:
        self.db.execute("INSERT INTO lessons (created, source, kind, text, data) VALUES (?,?,?,?,?)",
                        (int(time.time()), source, kind, text, json.dumps(data or {}, default=str)))
        self.db.commit()

    def lessons(self, limit: int = 20) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM lessons ORDER BY id DESC LIMIT ?", (limit,))]

    def equity_point(self, mode: str, ts: int, equity: float) -> None:
        self.db.execute("INSERT INTO equity VALUES (?,?,?)", (ts, mode, equity))
        self.db.commit()

    # ---- experiment memory (learner) ---------------------------------------------------------
    def record_experiment(self, fingerprint: str, champion: str, name: str, now_ms: int, passed: bool,
                          mean_score: float, reason: str) -> None:
        self.db.execute(
            "INSERT INTO experiments VALUES (?,?,?,?,?,1,?,?,?) ON CONFLICT(fingerprint, champion) DO UPDATE SET "
            "name=excluded.name, last_tested=excluded.last_tested, times=times+1, passed=excluded.passed, "
            "mean_score=excluded.mean_score, reason=excluded.reason",
            (fingerprint, champion, name, now_ms, now_ms, int(passed), mean_score, reason))
        self.db.commit()

    def rejected_since(self, champion: str, since_ms: int) -> set[str]:
        """Fingerprints of candidates that failed against this champion at or after since_ms."""
        return {r[0] for r in self.db.execute("SELECT fingerprint FROM experiments WHERE champion=? AND passed=0 "
                                              "AND last_tested>=?", (champion, since_ms))}

    def last_tested(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self.db.execute("SELECT fingerprint, MAX(last_tested) FROM experiments "
                                                    "GROUP BY fingerprint")}

    def experiments(self, limit: int = 20) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM experiments ORDER BY last_tested DESC, "
                                                 "mean_score DESC LIMIT ?", (limit,))]

    # ---- strategy versions -----------------------------------------------------------------
    def save_version(self, version: str, params: StrategyParams, parent: Optional[str], status: str,
                     reason: str, metrics: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO versions VALUES (?,?,?,?,?,?,?)",
                        (version, int(time.time()), parent, status, reason,
                         json.dumps(params.to_dict()), json.dumps(metrics, default=str)))
        self.db.commit()

    def update_metrics(self, version: str, metrics: dict) -> None:
        self.db.execute("UPDATE versions SET metrics=? WHERE version=?", (json.dumps(metrics, default=str), version))
        self.db.commit()

    def set_status(self, version: str, status: str) -> None:
        self.db.execute("UPDATE versions SET status=? WHERE version=?", (status, version))
        self.db.commit()

    def versions(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM versions ORDER BY created, version")]

    def champion(self) -> tuple[str, StrategyParams]:
        row = self.db.execute("SELECT version, params FROM versions WHERE status='champion' "
                              "ORDER BY created DESC LIMIT 1").fetchone()
        if row is None:
            params = self.default_params
            self.save_version("v1", params, None, "champion", "initial defaults", {})
            return "v1", params
        return row["version"], StrategyParams.from_dict(json.loads(row["params"]))

    def next_version_name(self) -> str:
        n = self.db.execute("SELECT COUNT(*) FROM versions").fetchone()[0]
        return f"v{n + 1}"
