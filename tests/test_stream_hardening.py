"""The stream path under the conditions a restart, a bad record, a late event and a long run create.

No Kafka, Redis or Feast: the consumer, the store and the producer are small fakes.
"""

from __future__ import annotations

import asyncio
import functools
import json
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from confluent_kafka import OFFSET_BEGINNING, TopicPartition
from prometheus_client import REGISTRY

from rtml.features.defs import DAY, HOUR
from rtml.features.online import US, OnlineFeatures, Txn
from rtml.serve import replay as replay_mod
from rtml.stream import processor as proc_mod
from rtml.stream.processor import Processor, PushFailed, push_with_retry

# --- online state ----------------------------------------------------------------------------------------------


def txn(at_s: float, customer: str = "c1", device: str = "d1", card: str = "k1", amount: float = 10.0) -> Txn:
    return Txn(f"t_{customer}_{device}_{at_s}", int(at_s * US), customer, card, device, amount, "NP")


def test_a_late_event_is_counted_with_the_events_before_it_only() -> None:
    state = OnlineFeatures(skew_bug=False)
    h = float(HOUR)
    state.update(txn(1 * h))
    state.update(txn(3 * h))
    late = state.update(txn(2 * h))  # arrives after the event at 3 h
    assert late.customer_velocity["cust_txn_count_7d"] == 2  # the events at 1 h and 2 h, not the one at 3 h
    assert late.customer_velocity["cust_txn_count_1h"] == 2  # [1 h, 2 h] is a closed window
    assert late.customer_device["cd_txn_count_30d"] == 2
    assert late.device_velocity["dev_txn_count_1h"] == 2
    # and a later event sees all three
    after = state.update(txn(4 * h))
    assert after.customer_velocity["cust_txn_count_7d"] == 4


def test_the_buffer_stays_ordered_whatever_order_events_arrive_in() -> None:
    state = OnlineFeatures(skew_bug=False)
    times = [5, 1, 4, 2, 3, 3, 0.5]
    for at in times:
        state.update(txn(at * HOUR))
    events = state._cust["c1"].events
    assert [e.us for e in events] == sorted(e.us for e in events)
    assert len(events) == len(times)


def test_an_event_older_than_the_horizon_does_not_empty_its_own_window() -> None:
    state = OnlineFeatures(skew_bug=False)
    state.update(txn(40 * DAY))
    late = state.update(txn(1 * DAY))  # 39 days late: nothing it needs is left, but it still counts itself
    assert late.customer_velocity["cust_txn_count_7d"] == 1
    assert late.customer_velocity["cust_amount_mean_7d"] == 10.0
    # the event at 40 days is untouched by it
    assert state.update(txn(40 * DAY + 1)).customer_velocity["cust_txn_count_7d"] == 2


def test_a_missing_or_unreadable_event_time_is_refused_not_stored_as_the_year_1677() -> None:
    base = {"txn_id": "t", "customer_id": "c", "card_id": "k", "device_id": "d", "amount": 1.0, "country": "NP"}
    for ts in ("NaT", None, "not a time"):
        with pytest.raises(ValueError):
            Txn.from_record({**base, "ts": ts})


def test_a_sweep_drops_only_entities_quiet_for_longer_than_the_longest_window() -> None:
    state = OnlineFeatures(skew_bug=False, sweep_every=0)
    state.update(txn(0, customer="old", device="d_old"))
    state.update(txn(20 * DAY, customer="mid", device="d_mid"))
    state.update(txn(40 * DAY, customer="new", device="d_new"))
    assert state.tracked() == 9
    # newest event 40 d: "old" (0 d) is 40 d quiet and goes; "mid" (20 d) is 20 d quiet and stays
    assert state.sweep() == 3  # its customer, device and customer-device buffers
    assert state.swept == 3
    assert set(state._cust) == {"mid", "new"}
    assert set(state._dev) == {"d_mid", "d_new"}
    assert state.tracked() == 6


def test_the_sweep_runs_by_itself_and_costs_the_returning_entity_nothing() -> None:
    swept = OnlineFeatures(skew_bug=False, sweep_every=5)
    kept = OnlineFeatures(skew_bug=False, sweep_every=0)
    events = [txn(0, customer=f"gone{i}", device=f"dg{i}") for i in range(3)]
    events += [txn(0, customer="back", device="db")]
    events += [txn(35 * DAY + i, customer="busy", device="dz") for i in range(2)]  # the 5th update sweeps
    events += [txn(36 * DAY, customer="back", device="db")]
    last_a = last_b = None
    for e in events:
        last_a, last_b = swept.update(e), kept.update(e)
    assert swept.swept > 0 and kept.swept == 0
    assert swept.tracked() < kept.tracked()
    assert last_a is not None and last_b is not None
    assert last_a.customer_velocity == last_b.customer_velocity
    assert last_a.customer_device == last_b.customer_device


def test_state_does_not_grow_with_a_stream_of_one_time_entities() -> None:
    state = OnlineFeatures(skew_bug=False, sweep_every=1000)
    for i in range(6000):
        state.update(txn(i * 3600.0, customer=f"c{i}", device=f"d{i}"))  # a new customer every hour, 250 days
    # 30 days of hourly newcomers, one sweep's slack, three buffers each
    assert state.tracked() <= 3 * (30 * 24 + 1000 + 1)
    assert state.swept > 0


# --- the processor ---------------------------------------------------------------------------------------------


def record(i: int, customer: str = "c1") -> dict[str, Any]:
    ts = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(seconds=i)
    return {
        "txn_id": f"t{i}",
        "ts": ts.isoformat(),
        "customer_id": customer,
        "card_id": "k1",
        "device_id": "d1",
        "amount": 5.0,
        "country": "NP",
    }


class Msg:
    def __init__(self, value: bytes | None, offset: int, partition: int = 0) -> None:
        self._value, self._offset, self._partition = value, offset, partition

    def error(self) -> None:
        return None

    def value(self) -> bytes | None:
        return self._value

    def offset(self) -> int:
        return self._offset

    def partition(self) -> int:
        return self._partition

    def topic(self) -> str:
        return "transactions"

    def timestamp(self) -> tuple[int, int]:
        return (1, 1_700_000_000_000)


def good(i: int) -> Msg:
    return Msg(json.dumps(record(i)).encode(), i)


class FakeConsumer:
    def __init__(self, committed: dict[int, int] | None = None) -> None:
        self.committed_offsets = committed or {}
        self.assigned: list[tuple[int, int]] | None = None
        self.commits = 0
        self.closed = False

    def committed(self, partitions: list[Any], timeout: float) -> list[Any]:
        for tp in partitions:
            tp.offset = self.committed_offsets.get(tp.partition, -1001)
        return partitions

    def assign(self, partitions: list[Any]) -> None:
        self.assigned = [(tp.partition, tp.offset) for tp in partitions]


class Store:
    def __init__(self) -> None:
        self.pushed: list[tuple[str, int]] = []

    def push(self, view: str, frame: pd.DataFrame, to: Any = None) -> None:
        self.pushed.append((view, len(frame)))


def sample(name: str) -> float:
    return REGISTRY.get_sample_value(name) or 0.0


def no_sleep(_: float) -> None:
    pass


def processor(store: Any | None = None, builds: list[OnlineFeatures] | None = None) -> Processor:
    def build() -> OnlineFeatures:
        state = OnlineFeatures(skew_bug=False)
        if builds is not None:
            builds.append(state)
        return state

    return Processor(
        store if store is not None else Store(), build, push=functools.partial(push_with_retry, sleep=no_sleep)
    )


def test_every_assignment_starts_at_the_beginning_of_the_topic() -> None:
    p = processor()
    consumer = FakeConsumer(committed={0: 120})
    p.on_assign(consumer, [TopicPartition("transactions", 0), TopicPartition("transactions", 1)])
    assert consumer.assigned == [(0, OFFSET_BEGINNING), (1, OFFSET_BEGINNING)]
    assert p.rebuild_until == {0: 120}  # partition 1 has no commit yet


def test_a_restart_replays_the_topic_and_counts_only_new_events_as_consumed() -> None:
    store = Store()
    p = processor(store)
    p.on_assign(FakeConsumer(committed={0: 120}), [TopicPartition("transactions", 0)])
    consumed, replayed = sample("rtml_stream_events_total"), sample("rtml_stream_replayed_events_total")
    lag_n = sample("rtml_stream_lag_seconds_count")

    # the whole topic, 0..199, comes back; the group had committed up to 120
    assert p.handle([good(i) for i in range(0, 100)]) == 0  # all below the commit: rebuilt, nothing to commit
    assert p.handle([good(i) for i in range(100, 200)]) == 80
    assert p.state.events == 200  # state = the whole topic, as before the restart
    assert sample("rtml_stream_events_total") - consumed == 80
    assert sample("rtml_stream_replayed_events_total") - replayed == 120
    assert sample("rtml_stream_lag_seconds_count") - lag_n == 80  # the rebuild is not a lag of 200 messages
    # every event's rows were still pushed: Feast skips what the store already holds
    assert sum(n for v, n in store.pushed if v == "customer_velocity_push") == 200
    # and the last event's window holds all of it, not just the events after the commit
    rows = p.state.update(Txn.from_record(record(200)))
    assert rows.customer_velocity["cust_txn_count_1h"] == 201


def test_a_rebalance_in_a_running_process_rebuilds_the_state_instead_of_counting_twice() -> None:
    builds: list[OnlineFeatures] = []
    p = processor(builds=builds)
    consumer = FakeConsumer()
    p.on_assign(consumer, [TopicPartition("transactions", 0)])
    p.handle([good(i) for i in range(10)])
    assert p.state.events == 10
    p.on_assign(consumer, [TopicPartition("transactions", 0)])  # the group reassigns the partition
    assert len(builds) == 2 and p.state is builds[1] and p.state.events == 0
    p.handle([good(i) for i in range(10)])
    assert p.state.events == 10


def test_a_malformed_message_is_counted_and_skipped_not_fatal() -> None:
    store = Store()
    p = processor(store)
    p.on_assign(FakeConsumer(), [TopicPartition("transactions", 0)])
    bad_before = sample("rtml_stream_bad_records_total")
    batch = [
        good(0),
        Msg(b"{not json", 1),
        Msg(json.dumps({"txn_id": "x"}).encode(), 2),  # a field missing
        Msg(None, 3),  # a tombstone
        Msg(b"[1, 2]", 4),  # JSON, but not a record
        Msg(json.dumps({**record(5), "ts": "NaT"}).encode(), 5),
        good(6),
    ]
    assert p.handle(batch) == 7  # bad records are consumed too: the commit moves past them
    assert sample("rtml_stream_bad_records_total") - bad_before == 5
    assert p.state.events == 2
    assert ("customer_velocity_push", 2) in store.pushed


def test_a_batch_of_nothing_but_bad_records_pushes_nothing_and_is_still_committed() -> None:
    store = Store()
    p = processor(store)
    p.on_assign(FakeConsumer(), [TopicPartition("transactions", 0)])
    assert p.handle([Msg(b"x", 0), Msg(b"y", 1)]) == 2
    assert store.pushed == []


class Flaky:
    def __init__(self, failures: int) -> None:
        self.failures, self.calls = failures, 0

    def push(self, view: str, frame: pd.DataFrame, to: Any = None) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("redis down")


def test_a_store_that_recovers_is_retried_with_a_growing_pause() -> None:
    store, pauses = Flaky(failures=2), []
    push_with_retry(store, "v", pd.DataFrame(), sleep=pauses.append)
    assert store.calls == 3
    assert pauses == [0.5, 1.0]


def test_a_store_that_stays_down_fails_after_five_attempts() -> None:
    store, pauses = Flaky(failures=99), []
    with pytest.raises(PushFailed, match="5 attempts"):
        push_with_retry(store, "customer_velocity_push", pd.DataFrame(), sleep=pauses.append)
    assert store.calls == 5
    assert pauses == [0.5, 1.0, 2.0, 4.0]


class LoopConsumer(FakeConsumer):
    """Hands out one batch, then (if the loop is still going) asks it to stop."""

    def __init__(self, batch: list[Msg], on_batch_served: Any = None) -> None:
        super().__init__()
        self.batch, self.on_batch_served, self.on_assign_cb = batch, on_batch_served, None

    def subscribe(self, topics: list[str], on_assign: Any) -> None:
        self.on_assign_cb = on_assign
        on_assign(self, [TopicPartition("transactions", 0)])

    def consume(self, num_messages: int, timeout: float) -> list[Msg]:
        assert not self.closed
        if self.batch:
            out, self.batch = self.batch, []
            return out
        assert self.on_batch_served is not None, "the loop went on after the processor should have exited"
        self.on_batch_served()
        return []

    def commit(self, asynchronous: bool) -> None:
        self.commits += 1

    def close(self) -> None:
        self.closed = True


def wire(monkeypatch: pytest.MonkeyPatch, consumer: LoopConsumer, store: Any) -> dict[int, Any]:
    handlers: dict[int, Any] = {}
    monkeypatch.setattr(proc_mod, "Consumer", lambda conf: consumer)
    monkeypatch.setattr(proc_mod, "start_http_server", lambda port: None)
    monkeypatch.setattr(proc_mod, "get_store", lambda apply=False: store)
    monkeypatch.setattr(proc_mod, "build_state", lambda start: OnlineFeatures(skew_bug=False))
    monkeypatch.setattr(proc_mod, "push_with_retry", functools.partial(push_with_retry, sleep=no_sleep))
    monkeypatch.setattr(
        proc_mod, "signal", SimpleNamespace(SIGTERM=15, SIGINT=2, signal=lambda sig, fn: handlers.setdefault(sig, fn))
    )
    return handlers


def test_a_store_that_stays_down_exits_non_zero_without_committing(monkeypatch: pytest.MonkeyPatch) -> None:
    consumer = LoopConsumer([good(i) for i in range(5)])  # a second consume() would fail the test
    wire(monkeypatch, consumer, Flaky(failures=99))
    assert proc_mod.run(pd.Timestamp("2026-01-01", tz="UTC"), "g", 0) == 1
    assert consumer.commits == 0
    assert consumer.closed


def test_a_healthy_run_commits_each_batch_and_exits_zero_on_sigterm(monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store()
    holder: dict[str, Any] = {}
    consumer = LoopConsumer([good(i) for i in range(5)], on_batch_served=lambda: holder["handlers"][15](15, None))
    holder["handlers"] = wire(monkeypatch, consumer, store)
    assert proc_mod.run(pd.Timestamp("2026-01-01", tz="UTC"), "g", 0) == 0
    assert consumer.commits == 1
    assert consumer.closed
    assert ("device_velocity_push", 5) in store.pushed


# --- the replay's publisher ------------------------------------------------------------------------------------


class FakeProducer:
    """Delivers each queued message at the next poll; ``fail`` says which fail, ``left`` what a flush leaves."""

    fail: set[str] = set()  # noqa: RUF012
    left = 0
    refuse: set[str] = set()  # noqa: RUF012

    def __init__(self, conf: dict[str, Any]) -> None:
        self.queue: list[tuple[str, Any]] = []

    def produce(self, topic: str, key: str, value: str, on_delivery: Any) -> None:
        if key in self.refuse:
            raise BufferError("queue full")
        self.queue.append((key, on_delivery))

    def poll(self, timeout: float) -> int:
        queue, self.queue = self.queue, []
        for key, cb in queue:
            cb("broker said no" if key in self.fail else None, None)
        return len(queue)

    def flush(self, timeout: float) -> int:
        self.poll(0)
        return self.left


def rec(i: int) -> dict[str, Any]:
    return {"txn_id": f"t{i}", "customer_id": f"c{i}"}


def test_the_publisher_counts_failed_deliveries_and_what_the_flush_leaves_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(replay_mod, "Producer", FakeProducer)
    monkeypatch.setattr(FakeProducer, "fail", {"c1", "c3"})
    monkeypatch.setattr(FakeProducer, "refuse", {"c4"})
    monkeypatch.setattr(FakeProducer, "left", 3)
    pub = replay_mod.Publisher()
    for i in range(6):
        pub.put(rec(i))
    pub.close()
    assert pub.failed == 3  # two rejected by the broker, one that could not be queued
    assert pub.unflushed == 3  # still queued when the flush gave up: lost


def test_a_clean_publisher_reports_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay_mod, "Producer", FakeProducer)
    monkeypatch.setattr(FakeProducer, "fail", set())
    monkeypatch.setattr(FakeProducer, "refuse", set())
    monkeypatch.setattr(FakeProducer, "left", 0)
    pub = replay_mod.Publisher()
    for i in range(4):
        pub.put(rec(i))
    pub.close()
    assert (pub.failed, pub.unflushed) == (0, 0)


def test_the_replay_result_carries_the_publish_failures_per_level(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePublisher:
        failed, unflushed = 0, 0

        def close(self) -> None:
            self.failed += 4  # failures the final flush reported
            self.unflushed = 3

    level_failures = iter([2, 1])

    async def run_level(
        client: Any, publisher: Any, rows: list[dict[str, Any]], rps: float, api: str
    ) -> dict[str, Any]:
        publisher.failed += next(level_failures)
        return {"sent": len(rows), "ok": len(rows), "errors": 0}

    async def instant(_: float) -> None:
        return None

    monkeypatch.setattr(replay_mod, "Publisher", FakePublisher)
    monkeypatch.setattr(replay_mod, "_run_level", run_level)
    monkeypatch.setattr(replay_mod, "asyncio", SimpleNamespace(sleep=instant))
    ts = pd.date_range("2026-01-02 01:00", periods=10, freq="min", tz="UTC")
    tx = pd.DataFrame({c: [f"{c}{i}" for i in range(10)] for c in replay_mod.RAW_COLS})
    tx["ts"] = ts
    tx["amount"] = 1.0
    levels = [replay_mod.Level(10, 4), replay_mod.Level(10, 4)]
    out, offset = asyncio.run(replay_mod.replay(tx, levels, "http://api", pd.Timestamp("2026-01-02", tz="UTC")))
    assert offset == 8
    assert [lv["publish_failed"] for lv in out] == [2, 1 + 4]
    assert [lv["publish_unflushed"] for lv in out] == [0, 3]
