"""The prediction log: every score the API produces, champion and shadow, in Postgres.

Writes are queued and flushed in batches by one thread, so logging never sits on the
request path. The features the model saw are stored with each row; the end-to-end
parity check and the drift monitor both read them back.

The thread outlives Postgres: it reconnects with a capped backoff for as long as the
database is away (the queue buffers meanwhile), retries a failed batch a few times in one
transaction, and counts what it finally gives up on. It exits only when stopped.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from prometheus_client import Counter, Gauge

log = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 5

WRITTEN = Counter("rtml_predlog_written_total", "Prediction rows written to Postgres")
DROPPED = Counter("rtml_predlog_dropped_total", "Prediction rows lost: queue full, or a write that failed every retry")
QUEUE = Gauge("rtml_predlog_queue", "Prediction rows waiting for the writer")
HEARTBEAT = Gauge("rtml_predlog_writer_heartbeat_timestamp", "Wall clock (Unix seconds) of the writer's last loop pass")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id           bigserial PRIMARY KEY,
  txn_id       text        NOT NULL,
  event_ts     timestamptz NOT NULL,
  scored_at    timestamptz NOT NULL DEFAULT now(),
  role         text        NOT NULL,   -- champion | challenger
  version      text        NOT NULL,
  score        double precision NOT NULL,
  flagged      boolean     NOT NULL,
  threshold    double precision NOT NULL,
  model_ms     double precision NOT NULL,
  fetch_ms     double precision NOT NULL,
  features     jsonb       NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_txn ON predictions (txn_id);
CREATE INDEX IF NOT EXISTS predictions_role_id ON predictions (role, id);
"""


@dataclass(frozen=True)
class Prediction:
    txn_id: str
    event_ts: datetime
    role: str
    version: str
    score: float
    flagged: bool
    threshold: float
    model_ms: float
    fetch_ms: float
    features: dict[str, Any]


def init(dsn: str) -> None:
    with psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S) as conn:
        conn.execute(SCHEMA)


INSERT = (
    "INSERT INTO predictions (txn_id, event_ts, role, version, score, flagged, threshold, model_ms, fetch_ms, features)"
    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
)


def _row(p: Prediction) -> tuple[Any, ...]:
    return (
        p.txn_id,
        p.event_ts,
        p.role,
        p.version,
        p.score,
        p.flagged,
        p.threshold,
        p.model_ms,
        p.fetch_ms,
        json.dumps(p.features),
    )


class Writer:
    def __init__(
        self,
        dsn: str,
        batch: int = 500,
        flush_s: float = 0.2,
        *,
        max_attempts: int = 3,
        backoff_s: float = 0.5,
        backoff_cap_s: float = 5.0,
        connect: Callable[[], psycopg.Connection[Any]] | None = None,
    ) -> None:
        self.dsn = dsn
        self.batch = batch
        self.flush_s = flush_s
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.backoff_cap_s = backoff_cap_s
        self._connect = connect or self._default_connect
        self.q: queue.Queue[Prediction] = queue.Queue(maxsize=100_000)
        self.dropped = 0
        self.written = 0
        self._conn: psycopg.Connection[Any] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="predlog")
        QUEUE.set_function(lambda: self.q.qsize())

    def _default_connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)

    @property
    def alive(self) -> bool:
        """False once the thread has gone: /healthz reports it, because nothing else will."""
        return self._thread.is_alive()

    def start(self) -> None:
        init(self.dsn)
        self._thread.start()

    def put(self, p: Prediction) -> None:
        try:
            self.q.put_nowait(p)
        except queue.Full:
            self._drop(1)

    def _written(self, n: int) -> None:
        self.written += n
        WRITTEN.inc(n)

    def _drop(self, n: int) -> None:
        if n:
            self.dropped += n
            DROPPED.inc(n)

    def _beat(self) -> None:
        HEARTBEAT.set(time.time())

    def _drain(self) -> list[Prediction]:
        items: list[Prediction] = []
        try:
            items.append(self.q.get(timeout=self.flush_s))
            while len(items) < self.batch:
                items.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return items

    def _backoff(self, n: int) -> float:
        return float(min(self.backoff_cap_s, self.backoff_s * 2**n))

    def _sleep(self, seconds: float) -> bool:
        """Wait out a backoff, beating on both sides so a sleeping writer is not mistaken for a hung one.
        True when the writer was stopped meanwhile."""
        self._beat()
        stopped = self._stop.wait(seconds)
        self._beat()
        return stopped

    def _connection(self) -> psycopg.Connection[Any] | None:
        """The open connection. Retries with a capped backoff for as long as the database is
        unreachable; None only when the writer is stopped meanwhile."""
        n = 0
        while self._conn is None:
            try:
                self._conn = self._connect()
            except Exception as e:  # psycopg.Error, OSError: any reason there is no connection
                delay = self._backoff(n)
                n += 1
                log.warning("prediction log: cannot connect (%s); retrying in %.1f s", e, delay)
                if self._sleep(delay):
                    return None
        return self._conn

    def _reset(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                log.debug("closing a broken connection failed", exc_info=True)

    def _flush(self, items: list[Prediction]) -> bool:
        """Write one batch in one transaction (a retry cannot duplicate rows), retrying up to
        ``max_attempts``. False when the writer was stopped while the database was unreachable."""
        try:
            rows = [_row(p) for p in items]
        except Exception:
            log.exception("prediction log: %d rows could not be serialised; dropped", len(items))
            self._drop(len(items))
            return True
        for attempt in range(1, self.max_attempts + 1):
            conn = self._connection()
            if conn is None:
                self._drop(len(items))
                return False
            try:
                with conn.transaction(), conn.cursor() as cur:
                    cur.executemany(INSERT, rows)
            except Exception as e:  # psycopg.Error, or anything the driver raises on a bad row
                log.warning("prediction log: write failed, attempt %d of %d (%s)", attempt, self.max_attempts, e)
                self._reset()
                if attempt < self.max_attempts and self._sleep(self._backoff(attempt - 1)):
                    break
            else:
                self._written(len(items))
                return True
        log.error("prediction log: %d rows dropped after %d failed attempts", len(items), self.max_attempts)
        self._drop(len(items))
        return True

    def _discard(self) -> int:
        n = 0
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return n
            n += 1

    def _run(self) -> None:
        while not (self._stop.is_set() and self.q.empty()):
            try:
                self._beat()
                items = self._drain()
                if items and not self._flush(items):
                    break
            except Exception:  # the writer must outlive any one failure
                log.exception("prediction log: writer loop error")
                self._stop.wait(self.flush_s)
        self._reset()
        self._drop(self._discard())

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
