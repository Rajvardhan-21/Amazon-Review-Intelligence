"""SQLite-backed audit log and moderation workflow persistence (ISM)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from backend.config import AUDIT_DB_PATH

VALID_ROLES = {"Admin", "Analyst", "Viewer"}


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(AUDIT_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_audit_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                module TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                status TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS moderation_actions (
                review_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                reason TEXT,
                actor_role TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_event(
    action: str,
    module: str,
    actor_role: str = "System",
    status: str = "success",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    init_audit_db()
    role = actor_role if actor_role in VALID_ROLES | {"System"} else "Analyst"
    ts = datetime.now(timezone.utc).isoformat()
    payload = details or {}
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (timestamp, action, module, actor_role, status, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, action, module, role, status, json.dumps(payload, default=str)),
        )
        conn.commit()
        row_id = cur.lastrowid
    return {
        "id": row_id,
        "timestamp": ts,
        "action": action,
        "module": module,
        "actor_role": role,
        "status": status,
        "details": payload,
    }


def get_audit_logs(
    limit: int = 100,
    role: Optional[str] = None,
    module: Optional[str] = None,
) -> List[Dict[str, Any]]:
    init_audit_db()
    query = "SELECT * FROM audit_logs WHERE 1=1"
    params: List[Any] = []
    if role and role != "all":
        query += " AND actor_role = ?"
        params.append(role)
    if module and module != "all":
        query += " AND module = ?"
        params.append(module)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(min(max(limit, 1), 500))

    with _get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [
        {
            "id": r["id"],
            "timestamp": r["timestamp"],
            "action": r["action"],
            "module": r["module"],
            "actor_role": r["actor_role"],
            "status": r["status"],
            "details": json.loads(r["details_json"]),
        }
        for r in rows
    ]


def set_moderation_status(
    review_id: str,
    status: str,
    actor_role: str = "Admin",
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    init_audit_db()
    ts = datetime.now(timezone.utc).isoformat()
    role = actor_role if actor_role in VALID_ROLES else "Admin"
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO moderation_actions (review_id, status, reason, actor_role, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(review_id) DO UPDATE SET
                status = excluded.status,
                reason = excluded.reason,
                actor_role = excluded.actor_role,
                updated_at = excluded.updated_at
            """,
            (review_id, status, reason or "", role, ts),
        )
        conn.commit()
    log_event(
        action=f"moderation_{status}",
        module="ISM Governance",
        actor_role=role,
        details={"review_id": review_id, "reason": reason or ""},
    )
    return {
        "review_id": review_id,
        "status": status,
        "reason": reason or "",
        "actor_role": role,
        "updated_at": ts,
    }


def get_moderation_map() -> Dict[str, Dict[str, Any]]:
    init_audit_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM moderation_actions").fetchall()
    return {
        r["review_id"]: {
            "review_id": r["review_id"],
            "status": r["status"],
            "reason": r["reason"],
            "actor_role": r["actor_role"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    }
