"""The serving path under failure: the prediction-log writer, shadow scoring, the model registry,
the Redis read and the API's input checks. Nothing here needs Postgres, Redis, MLflow or Kafka."""

from __future__ import annotations

import asyncio
import queue
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import psycopg
import pytest
import redis.exceptions
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException
from prometheus_client import REGISTRY

from rtml.serve import app as app_mod
from rtml.serve import models
from rtml.serve.predlog import Prediction, Writer
from rtml.store import FEATURE_REFS, get_store, redis_connection


def sample(name: str) -> float:
    return REGISTRY.get_sample_value(name) or 0.0


def pred(i: int = 0) -> Prediction:
    return Prediction(f"t{i}", datetime(2026, 1, 1, tzinfo=UTC), "champion", "1", 0.1, False, 0.5, 1.0, 1.0, {"a": 1})


def wait_for(cond: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


class FakeConn:
    """A connection whose writes succeed, or raise while ``fail`` is set."""

    def __init__(self, db: FakeDb) -> None:
        self.db = db
        self.closed = False

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield

    @contextmanager
    def cursor(self) -> Iterator[FakeConn]:
        yield self

    def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
        if self.db.fail_writes or self.db.write_failures > 0:
            self.db.write_failures = max(0, self.db.write_failures - 1)
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        self.db.rows.extend(rows)

    def close(self) -> None:
        self.closed = True


class FakeDb:
    def __init__(
        self,
        connect_failures: int = 0,
        fail_writes: bool = False,
        write_failures: int = 0,
        script: list[bool] | None = None,
    ) -> None:
        self.connect_failures = connect_failures  # leading connects that fail
        self.fail_writes = fail_writes  # every write fails
        self.write_failures = write_failures  # the next N writes fail
        self.script = script or []  # outcomes (True = connects) of the first connects, before the above apply
        self.connects = 0
        self.rows: list[tuple[Any, ...]] = []

    def connect(self) -> Any:
        self.connects += 1
        if self.script:
            if not self.script.pop(0):
                raise psycopg.OperationalError("connection refused")
            return FakeConn(self)
        if self.connect_failures > 0:
            self.connect_failures -= 1
            raise psycopg.OperationalError("connection refused")
        return FakeConn(self)


def writer_on(db: FakeDb, **kw: Any) -> Writer:
    kw = {"flush_s": 0.01, "backoff_s": 0.001, "backoff_cap_s": 0.005, **kw}
    return Writer("postgresql://unused", connect=db.connect, **kw)


@pytest.fixture
def running() -> Iterator[Callable[[Writer], Writer]]:
    started: list[Writer] = []

    def start(w: Writer) -> Writer:
        w._thread.start()  # not start(): that creates the table in a real Postgres
        started.append(w)
        return w

    yield start
    for w in started:
        w.stop()


# --- prediction log ---------------------------------------------------------------------------


def test_writer_survives_a_database_that_is_down_at_start(running: Callable[[Writer], Writer]) -> None:
    db = FakeDb(connect_failures=4)
    w = running(writer_on(db))
    for i in range(3):
        w.put(pred(i))
    assert wait_for(lambda: w.written == 3)
    assert w.alive
    assert db.connects == 5
    assert w.dropped == 0


def test_writer_reconnects_when_the_reconnect_itself_fails(running: Callable[[Writer], Writer]) -> None:
    """The defect: a write error triggered one unguarded reconnect, and a failure there ended the thread."""
    # connect ok, the write fails, then three refused reconnects, then the database is back
    db = FakeDb(script=[True, False, False, False], write_failures=1)
    w = running(writer_on(db))
    w.put(pred(0))
    assert wait_for(lambda: w.written == 1)
    assert w.alive
    assert w.dropped == 0
    assert db.connects == 5
    assert len(db.rows) == 1  # retried in a transaction: written once


def test_failed_batch_is_retried_then_counted_dropped(running: Callable[[Writer], Writer]) -> None:
    db = FakeDb(fail_writes=True)
    before = sample("rtml_predlog_dropped_total")
    w = running(writer_on(db, max_attempts=3))
    for i in range(4):
        w.put(pred(i))
    assert wait_for(lambda: w.dropped == 4)
    assert db.connects == 3  # three attempts, each on a fresh connection
    assert sample("rtml_predlog_dropped_total") - before == 4
    assert w.alive
    # the thread is still there for the next batch
    db.fail_writes = False
    w.put(pred(9))
    assert wait_for(lambda: w.written == 1)


def test_writer_counts_what_it_writes(running: Callable[[Writer], Writer]) -> None:
    before = sample("rtml_predlog_written_total")
    w = running(writer_on(FakeDb()))
    for i in range(7):
        w.put(pred(i))
    assert wait_for(lambda: w.written == 7)
    assert sample("rtml_predlog_written_total") - before == 7


def test_full_queue_counts_a_drop() -> None:
    w = writer_on(FakeDb())
    w.q = queue.Queue(maxsize=2)
    before = sample("rtml_predlog_dropped_total")
    for i in range(5):
        w.put(pred(i))
    assert w.dropped == 3
    assert sample("rtml_predlog_dropped_total") - before == 3
    assert sample("rtml_predlog_queue") == w.q.qsize() == 2


def test_unserialisable_row_is_dropped_and_the_thread_goes_on(running: Callable[[Writer], Writer]) -> None:
    w = running(writer_on(FakeDb()))
    bad = Prediction(
        "bad", datetime(2026, 1, 1, tzinfo=UTC), "champion", "1", 0.1, False, 0.5, 1.0, 1.0, {"a": object()}
    )
    w.put(bad)
    assert wait_for(lambda: w.dropped == 1)
    w.put(pred(1))
    assert wait_for(lambda: w.written == 1)
    assert w.alive


def test_heartbeat_ticks_while_idle(running: Callable[[Writer], Writer]) -> None:
    running(writer_on(FakeDb()))
    t0 = time.time()
    assert wait_for(lambda: sample("rtml_predlog_writer_heartbeat_timestamp") >= t0)
    first = sample("rtml_predlog_writer_heartbeat_timestamp")
    assert wait_for(lambda: sample("rtml_predlog_writer_heartbeat_timestamp") > first)


def test_heartbeat_ticks_while_reconnecting(running: Callable[[Writer], Writer]) -> None:
    db = FakeDb(connect_failures=10_000)
    w = running(writer_on(db))
    w.put(pred(0))
    assert wait_for(lambda: db.connects >= 3)
    first = sample("rtml_predlog_writer_heartbeat_timestamp")
    assert wait_for(lambda: sample("rtml_predlog_writer_heartbeat_timestamp") > first)


def test_writer_exits_on_stop_even_with_the_database_down() -> None:
    db = FakeDb(connect_failures=10_000)
    w = writer_on(db)
    w._thread.start()
    for i in range(3):
        w.put(pred(i))
    assert wait_for(lambda: db.connects >= 2)
    w.stop()
    assert not w.alive
    assert w.dropped == 3  # what was in hand and what was queued, counted


def test_writer_exits_on_stop_after_draining(running: Callable[[Writer], Writer]) -> None:
    w = writer_on(FakeDb())
    w._thread.start()
    for i in range(5):
        w.put(pred(i))
    w.stop()
    assert not w.alive
    assert w.written == 5


# --- the API ----------------------------------------------------------------------------------


class FakeStore:
    def __init__(self, error: Exception | None = None, delay_s: float = 0.0) -> None:
        self.error = error
        self.delay_s = delay_s
        self.calls = 0

    def get_online_features(self, features: list[str], entity_rows: list[dict[str, str]]) -> Any:
        self.calls += 1
        time.sleep(self.delay_s)
        if self.error:
            raise self.error
        row = {r.split(":")[1]: [1.0] for r in features}
        return SimpleNamespace(to_dict=lambda: row)


class FakeModel:
    version = "1"
    threshold = 0.5

    def score_one(self, rec: Any) -> float:
        return 0.1


TXN: dict[str, Any] = {
    "txn_id": "t1",
    "ts": "2026-09-16T10:00:00+00:00",
    "customer_id": "c1",
    "card_id": "k1",
    "device_id": "d1",
    "merchant_category": "grocery",
    "amount": 42.5,
    "country": "US",
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The app without its lifespan (which wants MLflow, Redis and Postgres), a fake store and champion."""
    monkeypatch.setattr(app_mod, "store", FakeStore())
    monkeypatch.setitem(app_mod.registry.models, "champion", FakeModel())
    monkeypatch.setattr(app_mod, "shadow_q", queue.Queue(maxsize=10))
    monkeypatch.setattr(app_mod, "writer", writer_on(FakeDb()))
    yield TestClient(app_mod.app)


def test_valid_score(api: TestClient) -> None:
    r = api.post("/score", json=TXN)
    assert r.status_code == 200, r.text
    assert r.json()["model_version"] == "1"


@pytest.mark.parametrize("amount", [0, -5, -0.01])
def test_non_positive_amount_is_rejected(api: TestClient, amount: float) -> None:
    r = api.post("/score", json={**TXN, "amount": amount})
    assert r.status_code == 422
    assert "amount" in r.text


def test_non_finite_amount_is_rejected(api: TestClient) -> None:
    # NaN and Infinity are not JSON, but Python's encoder emits them and some clients accept them
    r = api.post(
        "/score",
        content=str(TXN).replace("'", '"').replace("42.5", "NaN"),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422


@pytest.mark.parametrize("ts", ["2026-09-16T10:00:00", "2026-09-16 10:00:00", "2026-09-16"])
def test_naive_timestamp_is_rejected(api: TestClient, ts: str) -> None:
    r = api.post("/score", json={**TXN, "ts": ts})
    assert r.status_code == 422
    assert "ts" in r.text


@pytest.mark.parametrize("ts", ["2026-09-16T10:00:00Z", "2026-09-16T10:00:00+00:00", "2026-09-16T12:00:00+02:00"])
def test_aware_timestamp_is_accepted(api: TestClient, ts: str) -> None:
    assert api.post("/score", json={**TXN, "ts": ts}).status_code == 200


def test_the_replay_sends_aware_timestamps(small: tuple[Path, pd.DataFrame, dict[str, pd.DataFrame]]) -> None:
    """The load generator must satisfy the stricter contract: its payloads come from the Parquet file."""
    from rtml.serve.replay import record

    tx = pd.read_parquet(small[0] / "transactions.parquet")
    row = tx.head(1).to_dict(orient="records")[0]
    assert datetime.fromisoformat(record(row)["ts"]).tzinfo is not None


def test_redis_error_answers_503(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    for err in (redis.exceptions.ConnectionError("down"), redis.exceptions.TimeoutError("slow"), TimeoutError()):
        monkeypatch.setattr(app_mod, "store", FakeStore(error=err))
        r = api.post("/score", json=TXN)
        assert r.status_code == 503
        assert r.json()["detail"] == "online store unavailable"
    assert (REGISTRY.get_sample_value("rtml_feature_fetch_errors_total", {"reason": "timeout"}) or 0) >= 2
    assert (REGISTRY.get_sample_value("rtml_feature_fetch_errors_total", {"reason": "error"}) or 0) >= 1


def test_a_slow_redis_does_not_block_other_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """The read runs off the event loop: three stalled reads take one stall, not three, and an
    unrelated request is answered while they wait."""
    monkeypatch.setattr(app_mod, "store", FakeStore(delay_s=0.3))
    monkeypatch.setitem(app_mod.registry.models, "champion", FakeModel())
    monkeypatch.setattr(app_mod, "writer", writer_on(FakeDb()))
    monkeypatch.setattr(app_mod, "shadow_q", queue.Queue(maxsize=10))

    async def run() -> tuple[float, float]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_mod.app), base_url="http://t") as c:
            t0 = time.perf_counter()
            slow = [asyncio.create_task(c.post("/score", json={**TXN, "txn_id": f"t{i}"})) for i in range(3)]
            await asyncio.sleep(0.05)
            await c.get("/metrics")
            fast = time.perf_counter() - t0
            rs = await asyncio.gather(*slow)
            assert [r.status_code for r in rs] == [200, 200, 200]
            return fast, time.perf_counter() - t0

    fast, total = asyncio.run(run())
    assert fast < 0.25, fast  # answered while the reads were still stalled
    assert total < 0.8, total  # in parallel: three sequential stalls would be 0.9 s


def test_a_backlog_of_stalled_reads_is_shed(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_mod, "_fetching", app_mod.FETCH_BACKLOG)
    r = api.post("/score", json=TXN)
    assert r.status_code == 503
    assert r.json()["detail"] == "feature fetch backlog"
    assert app_mod.store.calls == 0


def test_fetch_counter_returns_to_zero_after_errors(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_mod, "store", FakeStore(error=redis.exceptions.ConnectionError("down")))
    api.post("/score", json=TXN)
    api.post("/score", json=TXN)
    assert app_mod._fetching == 0


def test_healthz_is_503_when_the_writer_thread_is_dead(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    w = writer_on(FakeDb())
    monkeypatch.setattr(app_mod, "writer", w)  # never started: the thread is not alive
    r = api.get("/healthz")
    assert r.status_code == 503
    body = r.json()
    assert {"models", "log_dropped", "log_queue"} <= body.keys()  # what the demo reads
    assert body["log_writer_alive"] is False


def test_healthz_is_200_while_the_writer_runs(
    api: TestClient, monkeypatch: pytest.MonkeyPatch, running: Callable[[Writer], Writer]
) -> None:
    w = running(writer_on(FakeDb()))
    monkeypatch.setattr(app_mod, "writer", w)
    r = api.get("/healthz")
    assert r.status_code == 200
    assert r.json()["models"]["champion"] == "1"


def test_writer_metrics_are_exported_by_the_api(api: TestClient) -> None:
    text = api.get("/metrics").text
    for name in (
        "rtml_predlog_written_total",
        "rtml_predlog_dropped_total",
        "rtml_predlog_queue",
        "rtml_predlog_writer_heartbeat_timestamp",
        "rtml_shadow_errors_total",
        "rtml_shadow_backlog",
    ):
        assert f"\n{name} " in "\n" + text, name


# --- shadow scoring ---------------------------------------------------------------------------


def test_one_failing_shadow_item_does_not_end_shadow_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    q: queue.Queue[tuple[dict[str, Any], datetime, str, float]] = queue.Queue()
    monkeypatch.setattr(app_mod, "shadow_q", q)
    done: list[str] = []

    def fake_one(rec: dict[str, Any], ts: datetime, champion_version: str, fetch_ms: float) -> None:
        if rec["txn_id"] == "boom":
            raise ValueError("challenger could not score this row")
        done.append(rec["txn_id"])

    monkeypatch.setattr(app_mod, "_shadow_one", fake_one)
    before = sample("rtml_shadow_errors_total")
    t = threading.Thread(target=app_mod._shadow_loop, daemon=True)
    t.start()
    now = datetime.now(UTC)
    for tid in ("a", "boom", "b", "boom", "c"):
        q.put(({"txn_id": tid}, now, "1", 0.0))
    assert wait_for(lambda: done == ["a", "b", "c"])
    assert t.is_alive()
    assert sample("rtml_shadow_errors_total") - before == 2
    assert wait_for(lambda: sample("rtml_shadow_backlog") == 0)


def test_shadow_one_logs_the_challengers_score(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[Prediction] = []
    monkeypatch.setitem(
        app_mod.registry.models, "challenger", SimpleNamespace(version="2", threshold=0.5, score_one=lambda r: 0.9)
    )
    monkeypatch.setattr(app_mod, "writer", SimpleNamespace(put=got.append))
    app_mod._shadow_one({"txn_id": "x"}, datetime.now(UTC), "1", 0.2)
    assert [(p.role, p.version, p.flagged) for p in got] == [("challenger", "2", True)]
    app_mod._shadow_one({"txn_id": "y"}, datetime.now(UTC), "2", 0.2)  # same version as the champion: skipped
    assert len(got) == 1


# --- the model registry -----------------------------------------------------------------------


def alias_client(behaviour: dict[str, Any]) -> type:
    class Client:
        def __init__(self, *_: Any) -> None: ...

        def get_model_version_by_alias(self, name: str, alias: str) -> Any:
            outcome = behaviour[alias]
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(version=outcome)

    return Client


def registry_with(monkeypatch: pytest.MonkeyPatch, behaviour: dict[str, Any]) -> models.Registry:
    monkeypatch.setattr("mlflow.MlflowClient", alias_client(behaviour))
    monkeypatch.setattr(models, "load", lambda alias, uri: SimpleNamespace(alias=alias, version=str(behaviour[alias])))
    reg = models.Registry()
    reg.models["champion"] = SimpleNamespace(alias="champion", version="1")  # type: ignore[assignment]
    reg.models["challenger"] = SimpleNamespace(alias="challenger", version="2")  # type: ignore[assignment]
    return reg


def test_refresh_clears_an_alias_that_was_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    gone = MlflowException(
        "Registered model alias challenger not found.", error_code=models_error("RESOURCE_DOES_NOT_EXIST")
    )
    reg = registry_with(monkeypatch, {"champion": 1, "challenger": gone})
    reg.refresh()
    assert reg.models["champion"] is not None
    assert reg.models["challenger"] is None


def test_refresh_clears_an_alias_mlflow_3_reports_as_invalid_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    """What the MLflow 3.17 server answers after the demo's promotion removes "challenger"."""
    gone = MlflowException(
        "Registered model alias challenger not found.", error_code=models_error("INVALID_PARAMETER_VALUE")
    )
    reg = registry_with(monkeypatch, {"champion": 2, "challenger": gone})
    reg.refresh()
    assert reg.models["champion"].version == "2"  # type: ignore[union-attr]
    assert reg.models["challenger"] is None


def test_other_invalid_parameter_errors_do_not_clear_an_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    err = MlflowException("Invalid value for name", error_code=models_error("INVALID_PARAMETER_VALUE"))
    reg = registry_with(monkeypatch, {"champion": err, "challenger": 2})
    champion = reg.models["champion"]
    with pytest.raises(MlflowException):
        reg.refresh()
    assert reg.models["champion"] is champion


def test_refresh_keeps_the_models_when_mlflow_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The defect: an outage removed the champion, and every /score answered 503 until MLflow came back."""
    down = MlflowException("API request to http://mlflow:5000 failed with exception HTTPConnectionPool")
    reg = registry_with(monkeypatch, {"champion": down, "challenger": down})
    champion, challenger = reg.models["champion"], reg.models["challenger"]
    with pytest.raises(MlflowException):
        reg.refresh()  # the refresh loop logs it and tries again
    assert reg.models["champion"] is champion
    assert reg.models["challenger"] is challenger


@pytest.mark.parametrize("code", ["INTERNAL_ERROR", "TEMPORARILY_UNAVAILABLE", "PERMISSION_DENIED"])
def test_only_resource_does_not_exist_clears_an_alias(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    err = MlflowException("nope", error_code=models_error(code))
    reg = registry_with(monkeypatch, {"champion": err, "challenger": 2})
    champion = reg.models["champion"]
    with pytest.raises(MlflowException):
        reg.refresh()
    assert reg.models["champion"] is champion


def test_refresh_follows_an_alias_move(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = registry_with(monkeypatch, {"champion": 2, "challenger": 3})
    reg.refresh()
    assert reg.models["champion"].version == "2"  # type: ignore[union-attr]
    assert reg.models["challenger"].version == "3"  # type: ignore[union-attr]


def test_load_returns_none_only_for_a_missing_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    def client(error: Exception) -> type:
        class C:
            def get_model_version_by_alias(self, *_: Any) -> Any:
                raise error

        return C

    monkeypatch.setattr(
        "mlflow.MlflowClient", client(MlflowException("gone", error_code=models_error("RESOURCE_DOES_NOT_EXIST")))
    )
    assert models.load("champion", "http://unused") is None
    monkeypatch.setattr("mlflow.MlflowClient", client(MlflowException("down")))
    with pytest.raises(MlflowException):
        models.load("champion", "http://unused")


def models_error(name: str) -> int:
    from mlflow.protos.databricks_pb2 import ErrorCode

    return int(ErrorCode.Value(name))


# --- the Redis connection ---------------------------------------------------------------------


def test_redis_connection_string_carries_the_timeouts() -> None:
    assert redis_connection("redis:6379", None) == "redis:6379"
    assert redis_connection("redis:6379", 0.5) == "redis:6379,socket_timeout=0.5,socket_connect_timeout=0.5"
    assert (
        redis_connection("redis:6379,socket_timeout=2", 0.5) == "redis:6379,socket_timeout=2,socket_connect_timeout=0.5"
    )


def test_feast_hands_the_timeouts_to_the_redis_client(
    small: tuple[Path, pd.DataFrame, dict[str, pd.DataFrame]],
) -> None:
    store = get_store(small[0], redis="localhost:6379", apply=False, redis_timeout_s=0.25)
    provider = store._get_provider()
    client = provider.online_store._get_client(store.config.online_store)
    kwargs = client.connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == 0.25
    assert kwargs["socket_connect_timeout"] == 0.25


@contextmanager
def silent_server() -> Iterator[int]:
    """A TCP server that accepts and never answers: a Redis that hangs."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    conns: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        srv.settimeout(0.1)
        while not stop.is_set():
            try:
                conns.append(srv.accept()[0])
            except OSError:
                continue

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    try:
        yield int(srv.getsockname()[1])
    finally:
        stop.set()
        t.join()
        for c in conns:
            c.close()
        srv.close()


def test_a_hung_redis_times_out_instead_of_blocking(small: tuple[Path, pd.DataFrame, dict[str, pd.DataFrame]]) -> None:
    with silent_server() as port:
        store = get_store(small[0], redis=f"127.0.0.1:{port}", apply=False, redis_timeout_s=0.2)
        t0 = time.perf_counter()
        with pytest.raises((redis.exceptions.RedisError, TimeoutError)):
            store.get_online_features(features=FEATURE_REFS, entity_rows=[{"customer_id": "c_1", "device_id": "d_1"}])
        # one 0.2 s timeout; with redis-py's default retries the same read took 2.7 s
        assert time.perf_counter() - t0 < 1.0


def test_an_unreachable_redis_fails_fast(small: tuple[Path, pd.DataFrame, dict[str, pd.DataFrame]]) -> None:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    store = get_store(small[0], redis=f"127.0.0.1:{port}", apply=False, redis_timeout_s=0.2)
    with pytest.raises((redis.exceptions.RedisError, ConnectionError, TimeoutError)):
        store.get_online_features(features=FEATURE_REFS, entity_rows=[{"customer_id": "c_1", "device_id": "d_1"}])
