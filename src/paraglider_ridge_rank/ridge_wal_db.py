from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator


class OptimisticLockError(RuntimeError):
    """Raised when a stale expected_version collides during BEGIN IMMEDIATE."""

    def __init__(self, expected_version: int, actual_version: int, reason_code: str = "STALE_POLICY_VERSION") -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.reason_code = reason_code
        super().__init__(f"{reason_code}: expected version {expected_version}, active version is {actual_version}")


class StaleDispatchError(RuntimeError):
    """Raised when a dispatch was computed under a policy revision that is no longer active."""

    def __init__(self, stale_config_hash: str, active_config_hash: str, reason_code: str = "STALE_POLICY_VERSION") -> None:
        self.stale_config_hash = stale_config_hash
        self.active_config_hash = active_config_hash
        self.reason_code = reason_code
        super().__init__(
            f"{reason_code}: dispatch config_hash {stale_config_hash} no longer active "
            f"(active {active_config_hash})"
        )


class PolicyNotFoundError(LookupError):
    """Raised when a requested policy version does not exist."""


class RidgeWalStore:
    """Thread-safe SQLite WAL persistence with graceful in-memory fallback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.requested_path = str(db_path) if db_path is not None else ":memory:"
        self.degraded = False
        self.reason_code = "OK"
        self.fallback_error = ""
        self._lock = threading.RLock()
        self._conn = self._open_connection(self.requested_path)
        self._init_schema()

    def _open_connection(self, target: str) -> sqlite3.Connection:
        if target == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn
        path = Path(target)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded = True
            self.reason_code = "DB_DEGRADED_MEMORY"
            self.fallback_error = f"{type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self.begin_immediate() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_revisions (
                    policy_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (policy_id, version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rank_journal (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            # Idempotency guard: a retried dispatch with the same request_id
            # must never append a second audit row.
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS ux_rank_journal_request_id
                ON rank_journal(request_id)
                """
            )

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "requested_path": self.requested_path,
            "degraded": self.degraded,
            "reason_code": self.reason_code,
            "fallback_error": self.fallback_error,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _utc_now(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def get_active_policy(self, policy_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT policy_id, version, config_hash, payload_json, actor, note, created_utc
                FROM policy_revisions
                WHERE policy_id = ? AND is_active = 1
                LIMIT 1
                """,
                (policy_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "policy_id": str(row["policy_id"]),
            "version": int(row["version"]),
            "config_hash": str(row["config_hash"]),
            "payload": json.loads(str(row["payload_json"])),
            "actor": str(row["actor"]),
            "note": str(row["note"]),
            "created_utc": str(row["created_utc"]),
        }

    def get_active_config_hash(self, policy_id: str) -> str | None:
        """Lightweight active config_hash lookup (single indexed column)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT config_hash FROM policy_revisions WHERE policy_id = ? AND is_active = 1 LIMIT 1",
                (policy_id,),
            ).fetchone()
        return None if row is None else str(row["config_hash"])

    def list_policy_versions(self, policy_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT policy_id, version, config_hash, actor, note, created_utc, is_active
                FROM policy_revisions
                WHERE policy_id = ?
                ORDER BY version ASC
                """,
                (policy_id,),
            ).fetchall()
        return [
            {
                "policy_id": str(row["policy_id"]),
                "version": int(row["version"]),
                "config_hash": str(row["config_hash"]),
                "actor": str(row["actor"]),
                "note": str(row["note"]),
                "created_utc": str(row["created_utc"]),
                "is_active": bool(row["is_active"]),
            }
            for row in rows
        ]

    def seed_policy_if_empty(
        self,
        policy_id: str,
        payload: dict[str, Any],
        config_hash: str,
        actor: str = "bootstrap",
        note: str = "initial seed",
    ) -> dict[str, Any]:
        with self.begin_immediate() as conn:
            existing = conn.execute(
                "SELECT version FROM policy_revisions WHERE policy_id = ? AND is_active = 1 LIMIT 1",
                (policy_id,),
            ).fetchone()
            if existing is None:
                now_utc = self._utc_now()
                payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO policy_revisions (
                        policy_id, version, config_hash, payload_json, actor, note, created_utc, is_active
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, 1)
                    """,
                    (policy_id, config_hash, payload_json, actor, note, now_utc),
                )
        active = self.get_active_policy(policy_id)
        if active is None:
            raise PolicyNotFoundError(f"failed to initialize policy {policy_id}")
        return active

    def commit_policy_revision(
        self,
        policy_id: str,
        expected_version: int,
        payload: dict[str, Any],
        config_hash: str,
        actor: str,
        note: str,
    ) -> dict[str, Any]:
        now_utc = self._utc_now()
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self.begin_immediate() as conn:
            active_row = conn.execute(
                "SELECT version FROM policy_revisions WHERE policy_id = ? AND is_active = 1 LIMIT 1",
                (policy_id,),
            ).fetchone()
            current_version = int(active_row["version"]) if active_row is not None else 0
            if current_version != expected_version:
                raise OptimisticLockError(expected_version, current_version)
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_revisions WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            conn.execute(
                "UPDATE policy_revisions SET is_active = 0 WHERE policy_id = ? AND is_active = 1",
                (policy_id,),
            )
            conn.execute(
                """
                INSERT INTO policy_revisions (
                    policy_id, version, config_hash, payload_json, actor, note, created_utc, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (policy_id, next_version, config_hash, payload_json, actor, note, now_utc),
            )
        active = self.get_active_policy(policy_id)
        assert active is not None
        return active

    def rollback_policy_revision(
        self,
        policy_id: str,
        expected_version: int,
        target_version: int,
        actor: str,
        note: str,
    ) -> dict[str, Any]:
        now_utc = self._utc_now()
        with self.begin_immediate() as conn:
            active_row = conn.execute(
                "SELECT version FROM policy_revisions WHERE policy_id = ? AND is_active = 1 LIMIT 1",
                (policy_id,),
            ).fetchone()
            current_version = int(active_row["version"]) if active_row is not None else 0
            if current_version != expected_version:
                raise OptimisticLockError(expected_version, current_version)
            target_row = conn.execute(
                """
                SELECT config_hash, payload_json
                FROM policy_revisions
                WHERE policy_id = ? AND version = ?
                LIMIT 1
                """,
                (policy_id, target_version),
            ).fetchone()
            if target_row is None:
                raise PolicyNotFoundError(f"target version {target_version} not found for {policy_id}")
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_revisions WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            conn.execute(
                "UPDATE policy_revisions SET is_active = 0 WHERE policy_id = ? AND is_active = 1",
                (policy_id,),
            )
            conn.execute(
                """
                INSERT INTO policy_revisions (
                    policy_id, version, config_hash, payload_json, actor, note, created_utc, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    policy_id,
                    next_version,
                    str(target_row["config_hash"]),
                    str(target_row["payload_json"]),
                    actor,
                    note or f"rollback to v{target_version}",
                    now_utc,
                ),
            )
        active = self.get_active_policy(policy_id)
        assert active is not None
        return active

    def last_journal_hash(self) -> tuple[int, str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT seq_id, entry_hash FROM rank_journal ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return 0, "0" * 64
        return int(row["seq_id"]), str(row["entry_hash"])

    def find_journal_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        """Return the existing audit row for a request_id, or None (idempotency lookup)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT seq_id, request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc
                FROM rank_journal
                WHERE request_id = ?
                LIMIT 1
                """,
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "seq_id": int(row["seq_id"]),
            "request_id": str(row["request_id"]),
            "config_hash": str(row["config_hash"]),
            "prev_hash": str(row["prev_hash"]),
            "entry_hash": str(row["entry_hash"]),
            "payload": json.loads(str(row["payload_json"])),
            "created_utc": str(row["created_utc"]),
        }

    def append_journal_row(
        self,
        request_id: str,
        config_hash: str,
        prev_hash: str,
        entry_hash: str,
        payload_json: str,
        created_utc: str,
    ) -> tuple[int, bool]:
        """Insert a journal row idempotently.

        Returns ``(seq_id, inserted)`` where ``inserted`` is False when a row
        with the same request_id already existed (including a racing insert
        that landed inside this write transaction).
        """
        with self.begin_immediate() as conn:
            existing = conn.execute(
                "SELECT seq_id FROM rank_journal WHERE request_id = ? LIMIT 1",
                (request_id,),
            ).fetchone()
            if existing is not None:
                return int(existing["seq_id"]), False
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO rank_journal (
                        request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc),
                )
            except sqlite3.IntegrityError:
                # Hard backstop from the unique index under a raced insert.
                row = conn.execute(
                    "SELECT seq_id FROM rank_journal WHERE request_id = ? LIMIT 1",
                    (request_id,),
                ).fetchone()
                if row is None:  # pragma: no cover - defensive
                    raise
                return int(row["seq_id"]), False
            return int(cursor.lastrowid), True

    def fetch_journal_rows(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq_id, request_id, config_hash, prev_hash, entry_hash, payload_json, created_utc
                FROM rank_journal
                ORDER BY seq_id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "seq_id": int(row["seq_id"]),
                "request_id": str(row["request_id"]),
                "config_hash": str(row["config_hash"]),
                "prev_hash": str(row["prev_hash"]),
                "entry_hash": str(row["entry_hash"]),
                "payload": json.loads(str(row["payload_json"])),
                "created_utc": str(row["created_utc"]),
            }
            for row in rows
        ]
