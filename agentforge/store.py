"""SQLite-backed durable store: runs, event log, checkpoints, approvals.

The engine writes through to this store on every event, so a workflow can
survive a process restart. ``RunStore()`` with no path uses an in-memory
database (handy for tests); pass a file path for real durability.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Optional


class RunStore:
    """Thread-safe SQLite store for workflow runs."""

    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_schema()

    # ------------------------------------------------------------------
    # schema
    # ------------------------------------------------------------------
    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    ts REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs (id)
                );
                CREATE INDEX IF NOT EXISTS idx_events_run
                    ON events (run_id, seq);
                CREATE TABLE IF NOT EXISTS checkpoints (
                    run_id TEXT PRIMARY KEY,
                    step_index INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs (id)
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    question TEXT NOT NULL,
                    context TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    decision TEXT,
                    created_at REAL NOT NULL,
                    resolved_at REAL,
                    FOREIGN KEY (run_id) REFERENCES runs (id)
                );
                """
            )

    # ------------------------------------------------------------------
    # runs
    # ------------------------------------------------------------------
    def create_run(self, run_id: str, name: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO runs (id, name, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, name, "running", now, now),
            )

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        return dict(row) if row else None

    def update_run_status(self, run_id: str, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE id = ?",
                (status, time.time(), run_id),
            )

    def list_runs(self, status: Optional[str] = None) -> list[dict]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM runs WHERE status = ? ORDER BY created_at",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM runs ORDER BY created_at"
                ).fetchall()
        return [dict(r) for r in rows]

    def list_run_ids(self, status: Optional[str] = None) -> list[str]:
        """Run ids in creation order, optionally filtered by status."""
        return [r["id"] for r in self.list_runs(status)]

    def latest_run_id(self, status: Optional[str] = None) -> Optional[str]:
        """Id of the most recently created run, or None when empty.

        Optionally filtered by status, so callers can ask for the
        latest finished run without scanning the whole list.
        """
        ids = self.list_run_ids(status)
        return ids[-1] if ids else None

    def oldest_run_id(self, status: Optional[str] = None) -> Optional[str]:
        """Id of the earliest created run, or None when empty.

        Optionally filtered by status. Pairs with
        :meth:`latest_run_id` for callers that want the full span of
        runs in the store, for example to show the oldest run still
        waiting on cleanup.
        """
        ids = self.list_run_ids(status)
        return ids[0] if ids else None

    def has_run(self, run_id: str) -> bool:
        """True when a run with this id exists in the store."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        return row is not None

    def count_runs(self) -> int:
        """Total number of runs in the store, across every status."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM runs"
            ).fetchone()[0]

    def count_runs_by_status(self) -> dict[str, int]:
        """Number of runs grouped by status, e.g. {'running': 2}."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM runs GROUP BY status"
            ).fetchall()
        return {r["status"]: r["n"] for r in rows}

    def count_runs_with_status(self, status: str) -> int:
        """Number of runs in one status (0 when none match).

        The single-status form of :meth:`count_runs_by_status`: handy
        for a dashboard badge that only cares about, say, failed runs
        without building the whole grouped dict.
        """
        return self.count_runs_by_status().get(status, 0)

    def has_run_with_status(self, status: str) -> bool:
        """True when at least one run is in ``status``.

        The boolean form of :meth:`count_runs_with_status`: handy for
        a gate that only needs to know whether any failed runs exist
        before deciding to page or retry, without caring how many.
        """
        return self.count_runs_with_status(status) > 0

    def share_runs_with_status(self, status: str) -> float:
        """Share of all runs currently in ``status``.

        The share form of :meth:`count_runs_with_status`: handy for a
        dashboard that wants, say, the fraction of runs that failed
        without building the whole grouped dict first. Returns 0.0
        when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_with_status(status) / total

    def delete_run(self, run_id: str) -> bool:
        """Delete a run and its events, checkpoint, and approvals.

        Returns True when the run existed, False otherwise. Useful for
        pruning finished runs from a long-lived store file.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM events WHERE run_id = ?", (run_id,)
            )
            self._conn.execute(
                "DELETE FROM checkpoints WHERE run_id = ?", (run_id,)
            )
            self._conn.execute(
                "DELETE FROM approvals WHERE run_id = ?", (run_id,)
            )
            cur = self._conn.execute(
                "DELETE FROM runs WHERE id = ?", (run_id,)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def append_event(self, event: Any) -> None:
        """Persist an :class:`engine.Event` (duck-typed: run_id, type, payload, ts)."""
        with self._lock, self._conn:
            seq = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM events WHERE run_id = ?",
                (event.run_id,),
            ).fetchone()[0]
            self._conn.execute(
                "INSERT INTO events (run_id, seq, type, payload, ts)"
                " VALUES (?, ?, ?, ?, ?)",
                (event.run_id, seq, event.type,
                 json.dumps(event.payload), event.ts),
            )

    def get_events(self, run_id: str) -> list[Any]:
        """Return stored events as lightweight namespaces (run_id/type/payload/ts)."""
        from types import SimpleNamespace

        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, type, payload, ts FROM events"
                " WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        return [
            SimpleNamespace(
                run_id=r["run_id"],
                type=r["type"],
                payload=json.loads(r["payload"]),
                ts=r["ts"],
            )
            for r in rows
        ]

    def count_events(self, run_id: str) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()[0]

    def count_all_events(self) -> int:
        """Total number of events stored across every run."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM events"
            ).fetchone()[0]

    def has_events(self, run_id: str) -> bool:
        """True when at least one event is stored for ``run_id``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM events WHERE run_id = ? LIMIT 1", (run_id,)
            ).fetchone()
        return row is not None

    def count_events_by_type(self, run_id: str) -> dict[str, int]:
        """Number of events for ``run_id`` grouped by event type."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT type, COUNT(*) AS n FROM events"
                " WHERE run_id = ? GROUP BY type",
                (run_id,),
            ).fetchall()
        return {r["type"]: r["n"] for r in rows}

    def latest_event_type(self, run_id: str) -> Optional[str]:
        """Type of the most recently stored event for ``run_id``, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT type FROM events WHERE run_id = ?"
                " ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        return row["type"] if row is not None else None

    def distinct_event_types(self, run_id: str) -> list[str]:
        """Sorted distinct event types stored for ``run_id``.

        Handy for a quick summary of what happened in a run without
        loading the full event log or counting each type first.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT type FROM events"
                " WHERE run_id = ? ORDER BY type",
                (run_id,),
            ).fetchall()
        return [r["type"] for r in rows]

    def first_event_type(self, run_id: str) -> Optional[str]:
        """Type of the earliest stored event for ``run_id``, or None.

        Pairs with :meth:`latest_event_type` so a caller can see how a
        run started as well as where it ended up, without loading the
        full event log.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT type FROM events WHERE run_id = ?"
                " ORDER BY seq ASC LIMIT 1",
                (run_id,),
            ).fetchone()
        return row["type"] if row is not None else None

    # ------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------
    def save_checkpoint(self, run_id: str, step_index: int, state: dict) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO checkpoints (run_id, step_index, state, updated_at)"
                " VALUES (?, ?, ?, ?)"
                " ON CONFLICT (run_id) DO UPDATE SET"
                " step_index = excluded.step_index,"
                " state = excluded.state,"
                " updated_at = excluded.updated_at",
                (run_id, step_index, json.dumps(state), time.time()),
            )

    def has_checkpoint(self, run_id: str) -> bool:
        """True when a checkpoint has been saved for this run."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row is not None

    def count_checkpoints(self) -> int:
        """Total number of checkpoints currently saved, across all runs."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM checkpoints"
            ).fetchone()[0]

    def list_checkpoint_run_ids(self) -> list[str]:
        """Sorted run ids that currently have a checkpoint saved."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id FROM checkpoints ORDER BY run_id"
            ).fetchall()
        return [r["run_id"] for r in rows]

    def checkpoint_step(self, run_id: str) -> Optional[int]:
        """Step index of the checkpoint saved for this run, or None.

        Lets a caller ask how far a run got before deciding whether to
        resume from its checkpoint, without loading the full state.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT step_index FROM checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return None if row is None else row["step_index"]

    def delete_checkpoint(self, run_id: str) -> bool:
        """Delete the checkpoint saved for this run, if any.

        Returns True when a checkpoint existed, False otherwise. The
        run itself and its events and approvals are left untouched.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM checkpoints WHERE run_id = ?", (run_id,)
            )
            return cur.rowcount > 0

    def load_checkpoint(self, run_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT step_index, state FROM checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {"step_index": row["step_index"],
                "state": json.loads(row["state"])}

    # ------------------------------------------------------------------
    # approvals (human-in-the-loop)
    # ------------------------------------------------------------------
    def save_approval(
        self,
        run_id: str,
        step_name: str,
        question: str,
        context: Optional[dict] = None,
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO approvals"
                " (run_id, step_name, question, context, status, created_at)"
                " VALUES (?, ?, ?, ?, 'pending', ?)",
                (run_id, step_name, question,
                 json.dumps(context or {}), time.time()),
            )
            return cur.lastrowid

    def pending_approvals(self, run_id: Optional[str] = None) -> list[dict]:
        with self._lock:
            if run_id:
                rows = self._conn.execute(
                    "SELECT * FROM approvals"
                    " WHERE run_id = ? AND status = 'pending'"
                    " ORDER BY created_at",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM approvals WHERE status = 'pending'"
                    " ORDER BY created_at"
                ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["context"] = json.loads(d["context"])
            d["decision"] = json.loads(d["decision"]) if d["decision"] else None
            result.append(d)
        return result

    def count_pending_approvals(self, run_id: Optional[str] = None) -> int:
        """How many approvals are still pending, optionally for one run."""
        with self._lock:
            if run_id:
                return self._conn.execute(
                    "SELECT COUNT(*) FROM approvals"
                    " WHERE run_id = ? AND status = 'pending'",
                    (run_id,),
                ).fetchone()[0]
            return self._conn.execute(
                "SELECT COUNT(*) FROM approvals WHERE status = 'pending'"
            ).fetchone()[0]

    def has_pending_approval(self, run_id: Optional[str] = None) -> bool:
        """Whether any approval is still pending, optionally for one run.

        The boolean form of :meth:`count_pending_approvals`: handy for
        a dashboard badge or a gate check that only needs to know if a
        person still has to act, without caring how many are waiting.
        """
        return self.count_pending_approvals(run_id) > 0

    def has_resolved_approval(self, run_id: Optional[str] = None) -> bool:
        """Whether any approval has been resolved, optionally for one run.

        The boolean form of :meth:`count_resolved_approvals`: the
        resolved counterpart to :meth:`has_pending_approval`, handy
        when a dashboard only needs to know whether review has
        finished for a run, without caring how many were resolved.
        """
        return self.count_resolved_approvals(run_id) > 0

    def count_resolved_approvals(self, run_id: Optional[str] = None) -> int:
        """How many approvals have been resolved, optionally for one run.

        The resolved counterpart to :meth:`count_pending_approvals`:
        together they give a dashboard the full picture of how much
        human review a run needed and how much of it is done.
        """
        with self._lock:
            if run_id:
                return self._conn.execute(
                    "SELECT COUNT(*) FROM approvals"
                    " WHERE run_id = ? AND status = 'resolved'",
                    (run_id,),
                ).fetchone()[0]
            return self._conn.execute(
                "SELECT COUNT(*) FROM approvals WHERE status = 'resolved'"
            ).fetchone()[0]

    def count_approvals(self, run_id: Optional[str] = None) -> int:
        """How many approvals exist in total, optionally for one run.

        The sum of :meth:`count_pending_approvals` and
        :meth:`count_resolved_approvals`: handy when a dashboard
        needs the total review workload a run generated, without
        splitting it by status first.
        """
        return (
            self.count_pending_approvals(run_id)
            + self.count_resolved_approvals(run_id)
        )

    def list_pending_approval_ids(self, run_id: Optional[str] = None) -> list[int]:
        """Ids of approvals still pending, optionally for one run.

        Lets a review queue link straight to each waiting approval
        without loading the full approval rows (context and all) first.
        Order follows :meth:`pending_approvals`: oldest first.
        """
        return [a["id"] for a in self.pending_approvals(run_id)]

    def list_resolved_approval_ids(self, run_id: Optional[str] = None) -> list[int]:
        """Ids of approvals already resolved, optionally for one run.

        The resolved counterpart to :meth:`list_pending_approval_ids`:
        lets an audit view link straight to each decided approval
        without loading the full approval rows first. Oldest first.
        """
        with self._lock:
            if run_id:
                rows = self._conn.execute(
                    "SELECT id FROM approvals"
                    " WHERE run_id = ? AND status = 'resolved'"
                    " ORDER BY id",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id FROM approvals WHERE status = 'resolved'"
                    " ORDER BY id"
                ).fetchall()
        return [r["id"] for r in rows]

    def list_approval_ids(self, run_id: Optional[str] = None) -> list[int]:
        """Ids of all approvals, pending and resolved, optionally for one run.

        The combined counterpart to :meth:`list_pending_approval_ids`
        and :meth:`list_resolved_approval_ids`: lets a review history
        link to every approval a run generated without loading the
        full approval rows first. Oldest first.
        """
        with self._lock:
            if run_id:
                rows = self._conn.execute(
                    "SELECT id FROM approvals"
                    " WHERE run_id = ?"
                    " ORDER BY id",
                    (run_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id FROM approvals ORDER BY id"
                ).fetchall()
        return [r["id"] for r in rows]

    def list_pending_run_ids(self) -> list[str]:
        """Sorted run ids that have at least one approval still pending.

        Handy for a human-in-the-loop dashboard that needs to know which
        runs are waiting on a person, without loading every pending
        approval row first.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_id FROM approvals"
                " WHERE status = 'pending' ORDER BY run_id"
            ).fetchall()
        return [r["run_id"] for r in rows]

    def list_resolved_run_ids(self) -> list[str]:
        """Sorted run ids that have at least one approval already resolved.

        The resolved counterpart to :meth:`list_pending_run_ids`:
        together they let a dashboard separate runs still waiting on a
        person from runs whose review history is complete, without
        loading every approval row first.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_id FROM approvals"
                " WHERE status = 'resolved' ORDER BY run_id"
            ).fetchall()
        return [r["run_id"] for r in rows]

    def list_approval_run_ids(self) -> list[str]:
        """Sorted run ids that have at least one approval, pending or resolved.

        The combined counterpart to :meth:`list_pending_run_ids` and
        :meth:`list_resolved_run_ids`: lets a review overview show
        every run that has ever needed a person, without loading the
        approval rows themselves.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_id FROM approvals ORDER BY run_id"
            ).fetchall()
        return [r["run_id"] for r in rows]

    def count_approval_runs(self) -> int:
        """Count of distinct runs that have at least one approval.

        The count form of :meth:`list_approval_run_ids`: a review
        overview often needs just the headline number of runs that
        have ever needed a person, without loading the ids.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
            ).fetchone()
        return int(row["n"])

    def share_approval_runs(self) -> float:
        """Share of all runs that have at least one approval (0.0 if none).

        The share form of :meth:`count_approval_runs`: a raw count
        does not show whether human review touches most runs or only
        a rare few, and the share makes that comparable across stores
        of different sizes. Returns 0.0 when there are no runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            reviewed = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
            ).fetchone()["n"]
        return int(reviewed) / int(total)

    def count_runs_without_approval(self) -> int:
        """Count of runs that have never needed an approval.

        The complement to :meth:`count_approval_runs`: together they
        split the store into runs a person had to review and runs
        that flowed through untouched, which is the number an
        automation rate is built from.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE id NOT IN"
                " (SELECT DISTINCT run_id FROM approvals)"
            ).fetchone()
        return int(row["n"])

    def share_runs_without_approval(self) -> float:
        """Share of all runs that have never needed an approval (0.0 if none).

        The share form of :meth:`count_runs_without_approval`: a raw
        count does not show whether untouched runs are the norm or
        the exception, and the share makes that comparable across
        stores of different sizes. Returns 0.0 when there are no
        runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            untouched = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE id NOT IN"
                " (SELECT DISTINCT run_id FROM approvals)"
            ).fetchone()["n"]
        return int(untouched) / int(total)

    def count_runs_with_pending_approval(self) -> int:
        """Count of distinct runs with at least one approval still pending.

        The count form of :meth:`list_pending_run_ids`: a review
        queue headline needs how many runs are waiting on a person
        right now, without loading the ids themselves.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
                " WHERE status = 'pending'"
            ).fetchone()
        return int(row["n"])

    def share_runs_with_pending_approval(self) -> float:
        """Share of all runs with at least one approval still pending.

        The share form of :meth:`count_runs_with_pending_approval`:
        a raw waiting count does not show whether the review queue
        touches most runs or only a few, and the share makes that
        comparable across stores of different sizes. Returns 0.0
        when there are no runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            waiting = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
                " WHERE status = 'pending'"
            ).fetchone()["n"]
        return int(waiting) / int(total)

    def count_runs_with_resolved_approval(self) -> int:
        """Count of distinct runs with at least one approval already resolved.

        The count form of :meth:`list_resolved_run_ids`: the resolved
        counterpart to :meth:`count_runs_with_pending_approval`, for a
        review queue headline that needs how many runs have had a
        decision, without loading the ids themselves.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
                " WHERE status = 'resolved'"
            ).fetchone()
        return int(row["n"])

    def share_runs_with_resolved_approval(self) -> float:
        """Share of all runs with at least one approval already resolved.

        The share form of :meth:`count_runs_with_resolved_approval`:
        a raw decided count does not show whether resolved review
        touches most runs or only a few, and the share makes that
        comparable across stores of different sizes. Returns 0.0
        when there are no runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            decided = self._conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS n FROM approvals"
                " WHERE status = 'resolved'"
            ).fetchone()["n"]
        return int(decided) / int(total)

    def share_runs_with_checkpoint(self) -> float:
        """Share of all runs that currently have a checkpoint saved.

        Checkpoints are what make a run resumable after a restart, so
        this share shows how much of the store could actually pick up
        where it left off. Returns 0.0 when there are no runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            saved = self._conn.execute(
                "SELECT COUNT(*) AS n FROM checkpoints"
            ).fetchone()["n"]
        return int(saved) / int(total)

    def count_runs_with_checkpoint(self) -> int:
        """Number of runs that currently have a checkpoint saved.

        The count form of :meth:`share_runs_with_checkpoint`: a share
        shows the resumable fraction, while the raw count is what a
        cleanup or migration job needs to size its work. Returns 0
        when no run has been checkpointed yet.
        """
        with self._lock:
            saved = self._conn.execute(
                "SELECT COUNT(*) AS n FROM checkpoints"
            ).fetchone()["n"]
        return int(saved)

    def count_runs_without_checkpoint(self) -> int:
        """Number of runs that have no checkpoint saved yet.

        The complement of :meth:`count_runs_with_checkpoint`: these are
        the runs that could not resume after a restart, which is the
        list a backfill or cleanup job actually has to work through.
        Returns 0 when every run is checkpointed or the store is empty.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            saved = self._conn.execute(
                "SELECT COUNT(*) AS n FROM checkpoints"
            ).fetchone()["n"]
        return int(total) - int(saved)

    def share_runs_without_checkpoint(self) -> float:
        """Share of all runs that have no checkpoint saved yet.

        The share form of :meth:`count_runs_without_checkpoint`: these
        are the runs that could not resume after a restart, and the
        share shows how exposed the store is overall. Returns 0.0
        when there are no runs yet.
        """
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) AS n FROM runs"
            ).fetchone()["n"]
            if not total:
                return 0.0
            saved = self._conn.execute(
                "SELECT COUNT(*) AS n FROM checkpoints"
            ).fetchone()["n"]
        return (int(total) - int(saved)) / int(total)

    def list_runs_without_checkpoint(self) -> list[str]:
        """Run ids, in creation order, that have no checkpoint saved yet.

        The list form of :meth:`count_runs_without_checkpoint`: a count
        sizes the unresumable backlog, while the actual ids are what a
        backfill or cleanup job needs to work through it.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE id NOT IN"
                " (SELECT run_id FROM checkpoints) ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def list_runs_with_checkpoint(self) -> list[str]:
        """Run ids, in creation order, that have a checkpoint saved.

        The list form of :meth:`count_runs_with_checkpoint`: a count
        sizes the resumable set, while the actual ids are what a
        resume sweep or audit needs to work through it.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE id IN"
                " (SELECT run_id FROM checkpoints) ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def list_runs_without_approval(self) -> list[str]:
        """Run ids, in creation order, that have never needed an approval.

        The list form of :meth:`count_runs_without_approval`: a count
        sizes the untouched set, while the actual ids are what an
        automation audit needs to sample the runs no person reviewed.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE id NOT IN"
                " (SELECT DISTINCT run_id FROM approvals) ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def list_runs_with_approval(self) -> list[str]:
        """Run ids, in creation order, that have needed an approval.

        The complement of :meth:`list_runs_without_approval`: these are
        the runs a person has actually reviewed, which is the set a
        review-coverage audit needs to sample.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE id IN"
                " (SELECT DISTINCT run_id FROM approvals) ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def list_runs_with_pending_approval(self) -> list[str]:
        """Run ids, in creation order, with an approval still pending.

        The list form of :meth:`count_runs_with_pending_approval`: a
        count sizes the waiting backlog, while the actual ids are what
        a reviewer sweep needs to clear it in order.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_id AS id FROM approvals"
                " WHERE status = 'pending' ORDER BY run_id"
            ).fetchall()
        # Preserve run creation order rather than approval order.
        order = {rid: i for i, rid in enumerate(self.list_run_ids())}
        return sorted((r["id"] for r in rows), key=lambda rid: order.get(rid, 0))

    def list_runs_with_resolved_approval(self) -> list[str]:
        """Run ids, in creation order, with an approval already resolved.

        The list form of :meth:`count_runs_with_resolved_approval`: a
        count sizes the decided set, while the actual ids are what a
        decision audit needs to sample the runs a person has ruled on.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_id AS id FROM approvals"
                " WHERE status = 'resolved' ORDER BY run_id"
            ).fetchall()
        # Preserve run creation order rather than approval order.
        order = {rid: i for i, rid in enumerate(self.list_run_ids())}
        return sorted((r["id"] for r in rows), key=lambda rid: order.get(rid, 0))

    def list_runs_with_pending_or_resolved_approval(self) -> list[str]:
        """Run ids, in creation order, with a gate opened at any stage.

        The union of :meth:`list_runs_with_pending_approval` and
        :meth:`list_runs_with_resolved_approval`: every run a reviewer
        has touched or still has to rule on, which is the full review
        workload rather than just the waiting or decided half of it.
        """
        gated = set(self.list_runs_with_pending_approval()) | set(
            self.list_runs_with_resolved_approval()
        )
        return [rid for rid in self.list_run_ids() if rid in gated]

    def list_runs_without_resolved_approval(self) -> list[str]:
        """Run ids, in creation order, with no approval resolved yet.

        The complement of :meth:`list_runs_with_resolved_approval`:
        the decided set shows what an audit can sample, while the
        undecided set is what still needs a reviewer to rule on it,
        including runs that never had a gate opened at all.
        """
        decided = set(self.list_runs_with_resolved_approval())
        return [rid for rid in self.list_run_ids() if rid not in decided]

    def list_runs_without_pending_approval(self) -> list[str]:
        """Run ids, in creation order, with no approval still pending.

        The complement of :meth:`list_runs_with_pending_approval`:
        the pending set is the reviewer backlog, while this set is
        what can move forward without waiting on a gate, including
        runs that never had a gate opened at all.
        """
        waiting = set(self.list_runs_with_pending_approval())
        return [rid for rid in self.list_run_ids() if rid not in waiting]

    def list_runs_with_checkpoint_and_approval(self) -> list[str]:
        """Run ids, in creation order, that are resumable and reviewed.

        The intersection of :meth:`list_runs_with_checkpoint` and
        :meth:`list_runs_with_approval`: these runs can be resumed
        from a saved state and have already been through a human
        gate, which is the set a post-incident audit samples first.
        """
        reviewed = set(self.list_runs_with_approval())
        return [rid for rid in self.list_runs_with_checkpoint() if rid in reviewed]

    def list_runs_with_checkpoint_without_approval(self) -> list[str]:
        """Run ids, in creation order, resumable but never reviewed.

        The complement of :meth:`list_runs_with_checkpoint_and_approval`
        within the checkpointed set: these runs can be resumed from a
        saved state but have never been through a human gate, which is
        the set a resume sweep should flag before it restarts anything.
        """
        reviewed = set(self.list_runs_with_approval())
        return [rid for rid in self.list_runs_with_checkpoint() if rid not in reviewed]

    def list_runs_with_approval_without_checkpoint(self) -> list[str]:
        """Run ids, in creation order, reviewed but not resumable.

        The complement of :meth:`list_runs_with_checkpoint_and_approval`
        within the reviewed set: these runs have been through a human
        gate but have no saved state to resume from, which is the set
        a follow-up sweep checks when a reviewed run needs rerunning
        from scratch instead of resuming.
        """
        checkpointed = set(self.list_runs_with_checkpoint())
        return [rid for rid in self.list_runs_with_approval() if rid not in checkpointed]

    def list_runs_without_checkpoint_or_approval(self) -> list[str]:
        """Run ids, in creation order, with neither a checkpoint nor a gate.

        The complement of the union of :meth:`list_runs_with_checkpoint`
        and :meth:`list_runs_with_approval`: these runs have no saved
        state to resume from and have never been through a human gate,
        which is the set a cleanup sweep checks first when deciding
        whether an untouched run is safe to discard or needs rerunning.
        """
        touched = set(self.list_runs_with_checkpoint()) | set(self.list_runs_with_approval())
        return [rid for rid in self.list_run_ids() if rid not in touched]

    def count_runs_without_checkpoint_or_approval(self) -> int:
        """How many runs have neither a checkpoint nor a gate.

        The count form of :meth:`list_runs_without_checkpoint_or_approval`:
        a cleanup sweep that only needs the size of the untouched set
        can check this instead of materialising the full id list.
        """
        return len(self.list_runs_without_checkpoint_or_approval())

    def count_runs_with_checkpoint_and_approval(self) -> int:
        """How many runs have both a checkpoint and a gate.

        The count form of :meth:`list_runs_with_checkpoint_and_approval`:
        a readiness check that only needs the size of the fully
        instrumented set can use this instead of materialising the
        full id list.
        """
        return len(self.list_runs_with_checkpoint_and_approval())

    def count_runs_with_approval_without_checkpoint(self) -> int:
        """How many runs have a gate but no checkpoint yet.

        The count form of
        :meth:`list_runs_with_approval_without_checkpoint`: a triage
        view that only needs the size of the gated-but-unrecorded set
        can use this instead of materialising the full id list.
        """
        return len(self.list_runs_with_approval_without_checkpoint())

    def count_runs_with_checkpoint_without_approval(self) -> int:
        """How many runs have a checkpoint but no gate yet.

        The count form of
        :meth:`list_runs_with_checkpoint_without_approval`: a resume
        sweep that only needs the size of the resumable-but-unreviewed
        set can use this instead of materialising the full id list.
        """
        return len(self.list_runs_with_checkpoint_without_approval())

    def share_runs_without_checkpoint_or_approval(self) -> float:
        """Share of all runs with neither a checkpoint nor a gate.

        The share form of
        :meth:`count_runs_without_checkpoint_or_approval`: a raw
        untouched count does not show whether untouched runs are the
        norm or the exception, and the share makes that comparable
        across stores of different sizes. Returns 0.0 when there are
        no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_without_checkpoint_or_approval() / total

    def share_runs_with_checkpoint_and_approval(self) -> float:
        """Share of all runs with both a checkpoint and a gate.

        The share form of
        :meth:`count_runs_with_checkpoint_and_approval`: a raw count
        does not show whether fully instrumented runs are common or
        rare, and the share makes that comparable across stores of
        different sizes. Returns 0.0 when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_with_checkpoint_and_approval() / total

    def share_runs_with_checkpoint_without_approval(self) -> float:
        """Share of all runs resumable but never gated.

        The share form of
        :meth:`count_runs_with_checkpoint_without_approval`: the count
        alone does not show whether checkpointed-but-ungated runs are a
        small residue or most of the store, and the share makes that
        comparable across stores of different sizes. Returns 0.0 when
        there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_with_checkpoint_without_approval() / total

    def share_runs_with_approval_without_checkpoint(self) -> float:
        """Share of all runs gated but with no checkpoint saved.

        The share form of
        :meth:`count_runs_with_approval_without_checkpoint`: a gated run
        that cannot resume is a distinct risk from a fully instrumented
        one, and the share shows how much of the store sits in that
        state. Returns 0.0 when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_with_approval_without_checkpoint() / total

    def list_runs_with_checkpoint_or_approval(self) -> list[str]:
        """Run ids, in creation order, resumable or reviewed.

        The union of :meth:`list_runs_with_checkpoint` and
        :meth:`list_runs_with_approval`: these runs have at least one
        of the two safeguards, which is the complement of the
        untouched set a cleanup sweep looks at first.
        """
        touched = set(self.list_runs_with_checkpoint()) | set(self.list_runs_with_approval())
        return [rid for rid in self.list_run_ids() if rid in touched]

    def count_runs_with_checkpoint_or_approval(self) -> int:
        """How many runs have a checkpoint, a gate, or both.

        The count form of :meth:`list_runs_with_checkpoint_or_approval`:
        a coverage check that only needs the size of the safeguarded
        set can use this instead of materialising the full id list.
        """
        return len(self.list_runs_with_checkpoint_or_approval())

    def share_runs_with_checkpoint_or_approval(self) -> float:
        """Share of all runs with a checkpoint, a gate, or both.

        The share form of
        :meth:`count_runs_with_checkpoint_or_approval`: the share shows
        whether safeguarded runs are the norm or the exception, and is
        comparable across stores of different sizes. Returns 0.0 when
        there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_runs_with_checkpoint_or_approval() / total

    def has_run_with_checkpoint_or_approval(self) -> bool:
        """Whether any run has a checkpoint, a gate, or both.

        The boolean form of
        :meth:`list_runs_with_checkpoint_or_approval`: a health check
        that only needs to know the safeguarded set is non-empty can
        use this instead of materialising the full id list.
        """
        return bool(self.list_runs_with_checkpoint_or_approval())

    def has_run_without_checkpoint_or_approval(self) -> bool:
        """Whether any run has neither a checkpoint nor a gate.

        The boolean form of
        :meth:`list_runs_without_checkpoint_or_approval`: the flag a
        cleanup sweep raises when at least one run is still completely
        untouched by either safeguard.
        """
        return bool(self.list_runs_without_checkpoint_or_approval())

    def has_run_with_checkpoint_and_approval(self) -> bool:
        """Whether any run has both a checkpoint and a gate.

        The boolean form of
        :meth:`list_runs_with_checkpoint_and_approval`: a readiness
        check that only needs to know at least one run is fully
        safeguarded can use this instead of materialising the full
        id list.
        """
        return bool(self.list_runs_with_checkpoint_and_approval())

    def has_run_with_approval_without_checkpoint(self) -> bool:
        """Whether any run has a gate but no checkpoint yet.

        The boolean form of
        :meth:`list_runs_with_approval_without_checkpoint`: the flag
        a resume sweep raises when a gated run still has no saved
        state to restart from.
        """
        return bool(self.list_runs_with_approval_without_checkpoint())

    def has_run_with_checkpoint_without_approval(self) -> bool:
        """Whether any run has a checkpoint but no gate yet.

        The boolean form of
        :meth:`list_runs_with_checkpoint_without_approval`: the flag a
        review sweep raises when saved work is still waiting on a
        human gate before it can be resumed safely.
        """
        return bool(self.list_runs_with_checkpoint_without_approval())

    def has_run_with_checkpoint(self) -> bool:
        """Whether any run has a checkpoint saved.

        The boolean form of :meth:`list_runs_with_checkpoint`: a
        resume sweep that only needs to know saved state exists can
        use this instead of materialising the full id list.
        """
        return bool(self.list_runs_with_checkpoint())

    def has_run_with_approval(self) -> bool:
        """Whether any run has a human gate recorded.

        The boolean form of :meth:`list_runs_with_approval`: a review
        sweep that only needs to know gated work exists can use this
        instead of materialising the full id list.
        """
        return bool(self.list_runs_with_approval())

    def has_run_without_checkpoint(self) -> bool:
        """Whether any run still has no checkpoint saved.

        The boolean form of :meth:`list_runs_without_checkpoint`:
        a resume sweep that only needs to know unsaved work exists
        can use this instead of materialising the full id list.
        """
        return bool(self.list_runs_without_checkpoint())

    def has_run_without_approval(self) -> bool:
        """Whether any run still has no human gate recorded.

        The boolean form of :meth:`list_runs_without_approval`: a
        review sweep that only needs to know ungated work exists
        can use this instead of materialising the full id list.
        """
        return bool(self.list_runs_without_approval())

    def has_run_with_pending_approval(self) -> bool:
        """Whether any run has a gate still waiting on a decision.

        The boolean form of :meth:`list_runs_with_pending_approval`:
        a review sweep that only needs to know waiting work exists
        can use this instead of materialising the full id list.
        """
        return bool(self.list_runs_with_pending_approval())

    def has_run_with_resolved_approval(self) -> bool:
        """Whether any run has a gate that has been decided.

        The boolean form of :meth:`list_runs_with_resolved_approval`:
        a history sweep that only needs to know decided work exists
        can use this instead of materialising the full id list.
        """
        return bool(self.list_runs_with_resolved_approval())

    def has_run_without_pending_approval(self) -> bool:
        """Whether any run has no gate still waiting on a decision.

        The boolean form of :meth:`list_runs_without_pending_approval`:
        a sweep that only needs to know settled or ungated work exists
        can use this instead of materialising the full id list.
        """
        return bool(self.list_runs_without_pending_approval())

    def has_run_without_resolved_approval(self) -> bool:
        """Whether any run has no gate that has been decided.

        The boolean form of
        :meth:`list_runs_without_resolved_approval`: a sweep that only
        needs to know undecided work exists can use this instead of
        materialising the full id list.
        """
        return bool(self.list_runs_without_resolved_approval())

    def share_runs_without_pending_approval(self) -> float:
        """Share of all runs with no gate still waiting on a decision.

        The share form of :meth:`list_runs_without_pending_approval`:
        the settled counterpart to
        :meth:`share_runs_with_pending_approval`, showing how much of
        the store is clear of the review queue. Returns 0.0 when
        there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return len(self.list_runs_without_pending_approval()) / total

    def share_runs_without_resolved_approval(self) -> float:
        """Share of all runs with no gate that has been decided.

        The share form of
        :meth:`list_runs_without_resolved_approval`: the undecided
        counterpart to :meth:`share_runs_with_resolved_approval`,
        showing how much of the store has never had a review decision.
        Returns 0.0 when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return len(self.list_runs_without_resolved_approval()) / total

    def count_runs_with_pending_or_resolved_approval(self) -> int:
        """Number of runs that have at least one gate on record.

        The count form of
        :meth:`list_runs_with_pending_or_resolved_approval`: handy
        for a dashboard tally of how many runs have ever entered the
        review queue, whether or not the gate has been decided yet.
        """
        return len(self.list_runs_with_pending_or_resolved_approval())

    def share_runs_with_pending_or_resolved_approval(self) -> float:
        """Share of all runs that have at least one gate on record.

        The share form of
        :meth:`list_runs_with_pending_or_resolved_approval`, showing
        how much of the store has passed through human review at
        some point. Returns 0.0 when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return len(self.list_runs_with_pending_or_resolved_approval()) / total

    def has_run_with_pending_or_resolved_approval(self) -> bool:
        """Whether any run has at least one gate on record.

        The boolean form of
        :meth:`list_runs_with_pending_or_resolved_approval`: a cheap
        way for a dashboard to decide whether the review queue section
        is worth rendering at all.
        """
        return bool(self.list_runs_with_pending_or_resolved_approval())

    def list_runs_without_pending_or_resolved_approval(self) -> list[str]:
        """Run ids, in creation order, that have never entered review.

        The complement of
        :meth:`list_runs_with_pending_or_resolved_approval`: these
        runs have no gate on record at all, pending or decided, so
        they are the set that has run entirely without human review.
        """
        gated = set(self.list_runs_with_pending_or_resolved_approval())
        return [rid for rid in self.list_run_ids() if rid not in gated]

    def count_runs_without_pending_or_resolved_approval(self) -> int:
        """Number of runs that have never entered human review.

        The count form of
        :meth:`list_runs_without_pending_or_resolved_approval`: handy
        for a dashboard tally of how much work has run entirely
        without a gate on record.
        """
        return len(self.list_runs_without_pending_or_resolved_approval())

    def share_runs_without_pending_or_resolved_approval(self) -> float:
        """Share of all runs that have never entered human review.

        The share form of
        :meth:`list_runs_without_pending_or_resolved_approval`,
        showing how much of the store has run ungated. Returns 0.0
        when there are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return len(self.list_runs_without_pending_or_resolved_approval()) / total

    def has_run_without_pending_or_resolved_approval(self) -> bool:
        """Whether any run has never entered human review.

        The boolean form of
        :meth:`list_runs_without_pending_or_resolved_approval`: a
        cheap way to decide whether an ungated-work section is worth
        rendering at all.
        """
        return bool(self.list_runs_without_pending_or_resolved_approval())

    def average_events_per_run(self) -> float:
        """Average number of logged events per run.

        A quick density figure for the store: a high average means
        runs are logging rich traces, while a low one points at runs
        that finished with barely a record. Returns 0.0 when there
        are no runs yet.
        """
        total = self.count_runs()
        if not total:
            return 0.0
        return self.count_all_events() / total

    def median_events_per_run(self) -> float:
        """Median number of logged events per run.

        The typical trace length: where
        :meth:`average_events_per_run` can be pulled up by one run
        with a very long trace, the median shows what an ordinary
        run logs. Returns 0.0 when there are no runs yet.
        """
        ids = self.list_run_ids()
        if not ids:
            return 0.0
        counts = sorted(self.count_events(run_id) for run_id in ids)
        mid = len(counts) // 2
        if len(counts) % 2:
            return float(counts[mid])
        return (counts[mid - 1] + counts[mid]) / 2

    def max_events_per_run(self) -> int:
        """Largest number of logged events in any single run.

        The longest trace in the store: where the median shows the
        typical run, this shows the ceiling, which is what storage
        and replay budgets have to survive. Returns 0 when there
        are no runs yet.
        """
        ids = self.list_run_ids()
        if not ids:
            return 0
        return max(self.count_events(run_id) for run_id in ids)

    def min_events_per_run(self) -> int:
        """Smallest number of logged events in any single run.

        The shortest trace in the store: where the maximum shows
        the ceiling, this shows the floor, which is where runs that
        died before logging anything useful show up. Returns 0
        when there are no runs yet.
        """
        ids = self.list_run_ids()
        if not ids:
            return 0
        return min(self.count_events(run_id) for run_id in ids)

    def resolve_approval(self, approval_id: int, decision: Any) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE approvals SET status = 'resolved', decision = ?,"
                " resolved_at = ? WHERE id = ?",
                (json.dumps(decision), time.time(), approval_id),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
