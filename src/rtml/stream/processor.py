"""The stream processor: transactions from Kafka in, window features into the online store.

On start it rebuilds its window state from the last 30 days of the event log, so the
first value it writes is already right; a processor that starts empty writes counts of
zero for every entity until a month has passed — a skew no test of the stream alone
would show. Then it consumes the topic, updates the state one event at a time, and
pushes each poll's rows to Feast in one batch per feature view.

The state lives in memory, so every partition assignment starts from the beginning of the
topic: the state is the warm start plus the whole topic, after a restart as before one.
Resuming at the committed offset would leave out every event between the start of the
replay and that offset, and every count would be too low from then on. Commits stay: they
mark how far the processor has got, which is what the demo reads as its lag. The rebuild
pushes rows the store already holds, or holds newer ones than: Feast's Redis store skips a
row whose event time is not newer than the stored one (``online_write_batch`` in
``feast/infra/online_stores/redis.py``), so pushing them again changes nothing.

A message that cannot be parsed is counted and skipped; one bad record must not stop the
stream, or with a restart policy it becomes a crash loop on the same offset. A store that
stays down is another matter: the push is retried with backoff and then the processor
exits non-zero without committing, so the restart replays from the beginning.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaError, KafkaException, TopicPartition
from feast.data_source import PushMode
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from rtml.config import DATA, KAFKA_BOOTSTRAP, TXN_TOPIC
from rtml.dataset import day_ts, load
from rtml.features.online import OnlineFeatures, Txn, txns_from_frame
from rtml.store import get_store

log = logging.getLogger("rtml.processor")

GROUP = "rtml-processor"  # the consumer group the demo reads the lag of

EVENTS = Counter("rtml_stream_events_total", "Transactions consumed")
PUSH_S = Histogram(
    "rtml_stream_push_seconds", "Feast push per batch", buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)
)
LAG_S = Histogram(
    "rtml_stream_lag_seconds",
    "From the event being produced to its features being readable online",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5),
)
LAST_EVENT = Gauge("rtml_stream_last_event_timestamp", "Event time of the newest transaction applied")
BAD = Counter("rtml_stream_bad_records_total", "Messages skipped because they could not be parsed")
REPLAYED = Counter(
    "rtml_stream_replayed_events_total",
    "Events re-applied from the start of the topic after a (re)start; not counted in rtml_stream_events_total",
)

PUSH_ATTEMPTS = 5
PUSH_BACKOFF_S = 0.5  # doubles each retry: 0.5, 1, 2, 4 s before the last attempt


def warm_start(state: OnlineFeatures, start: pd.Timestamp, data: Any = DATA) -> int:
    tx = pd.read_parquet(data / "transactions.parquet")
    hist = tx[(tx.ts >= start - pd.Timedelta(days=30)) & (tx.ts < start)]
    for t in txns_from_frame(hist):
        state.update(t)
    return len(hist)


class PushFailed(RuntimeError):
    """The online store refused a push on every attempt."""


def push_with_retry(
    store: Any,
    view: str,
    frame: pd.DataFrame,
    attempts: int = PUSH_ATTEMPTS,
    backoff_s: float = PUSH_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Push one feature view's rows, retrying a failing store with a doubling pause.

    A retry is safe: Feast's Redis store skips a row whose event time is not newer than the
    one it holds (``online_write_batch`` in ``feast/infra/online_stores/redis.py``), so a
    push that half-landed does not apply twice.
    """
    for attempt in range(1, attempts + 1):
        try:
            store.push(view, frame, to=PushMode.ONLINE)
            return
        except Exception as e:
            if attempt == attempts:
                raise PushFailed(f"{view}: {attempts} attempts failed, last: {e!r}") from e
            wait = backoff_s * 2 ** (attempt - 1)
            log.warning("push %s failed (%r), attempt %d of %d, retrying in %.1fs", view, e, attempt, attempts, wait)
            sleep(wait)


def parse(m: Any) -> Txn:
    return Txn.from_record(json.loads(m.value() or b"{}"))


def build_state(start: pd.Timestamp) -> OnlineFeatures:
    state = OnlineFeatures()
    n = warm_start(state, start)
    log.info("warm start: %d events before %s (skew_bug=%s)", n, start, state.skew_bug)
    return state


class Processor:
    """The consume loop's logic, apart from the Kafka client and the metrics server."""

    def __init__(
        self, store: Any, build: Callable[[], OnlineFeatures], push: Callable[..., None] | None = None
    ) -> None:
        self.store = store
        self.push = push if push is not None else push_with_retry
        self._build = build
        self.state = build()
        self._assigned = False
        # Per partition, the offset the group had committed when it was assigned: messages below it
        # are rebuilt state, already served online; they are applied and pushed but not timed or counted.
        self.rebuild_until: dict[int, int] = {}

    def on_assign(self, consumer: Any, partitions: list[Any]) -> None:
        """Start every assigned partition at the beginning of the topic (see the module docstring)."""
        if self._assigned:
            # A rebalance in a running process: the events already applied would be applied twice.
            log.warning("partitions reassigned: rebuilding the state from the warm start")
            self.state = self._build()
        self._assigned = True
        self.rebuild_until = {}
        try:
            asked = [TopicPartition(tp.topic, tp.partition) for tp in partitions]
            for tp in consumer.committed(asked, timeout=10):
                if tp.offset >= 0:
                    self.rebuild_until[tp.partition] = tp.offset
        except KafkaException as e:
            log.warning("could not read the committed offsets (%s): every event is timed as live", e)
        for tp in partitions:
            tp.offset = OFFSET_BEGINNING
        consumer.assign(partitions)
        log.info(
            "assigned %s: replaying from the start, committed offsets %s",
            [tp.partition for tp in partitions],
            self.rebuild_until,
        )

    def handle(self, msgs: list[Any]) -> int:
        """Apply a poll's messages and push their rows; returns how many were new, so worth a commit.

        Raises ``PushFailed`` when the store stays down; nothing of the batch is committed then.
        """
        cust, dev, cd, produced = [], [], [], []
        rebuilt = live = 0
        for m in msgs:
            err = m.error()
            if err is not None:
                if err.code() != KafkaError._PARTITION_EOF:
                    log.error("kafka: %s", err)
                continue
            is_live = m.offset() >= self.rebuild_until.get(m.partition(), 0)
            live += is_live
            try:
                txn = parse(m)
            except Exception:  # anything a malformed message can raise: bad JSON, a missing field, a bad time
                BAD.inc()
                log.warning(
                    "skipping an unparseable message at %s[%d]@%d", m.topic(), m.partition(), m.offset(), exc_info=True
                )
                continue
            rows = self.state.update(txn)
            cust.append(rows.customer_velocity)
            dev.append(rows.device_velocity)
            cd.append(rows.customer_device)
            if is_live:
                produced.append(m.timestamp()[1] / 1000)
            else:
                rebuilt += 1
        if cust:
            t0 = time.perf_counter()
            self.push(self.store, "customer_velocity_push", pd.DataFrame(cust))
            self.push(self.store, "device_velocity_push", pd.DataFrame(dev))
            self.push(self.store, "customer_device_push", pd.DataFrame(cd))
            PUSH_S.observe(time.perf_counter() - t0)
            now = time.time()
            for p in produced:
                LAG_S.observe(max(0.0, now - p))
            EVENTS.inc(len(produced))
            REPLAYED.inc(rebuilt)
            LAST_EVENT.set(self.state.last_us / 1e6)
        return live


def run(start: pd.Timestamp, group: str, metrics_port: int) -> int:
    """Consume until SIGTERM (exit code 0) or until the store stays down (exit code 1)."""
    start_http_server(metrics_port)
    proc = Processor(get_store(apply=False), lambda: build_state(start))
    consumer = Consumer(
        {
            "bootstrap.servers": KAFKA_BOOTSTRAP,
            "group.id": group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe([TXN_TOPIC], on_assign=proc.on_assign)
    stopping = False

    def stop(*_: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code = 0
    try:
        while not stopping:
            msgs = consumer.consume(num_messages=500, timeout=0.05)
            if msgs and proc.handle(msgs):
                consumer.commit(asynchronous=False)
    except PushFailed as e:
        log.error("exiting without committing, so the restart replays this batch: %s", e)
        code = 1
    finally:
        consumer.close()
    return code


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--day", type=int, default=int(os.environ.get("RTML_REPLAY_DAY", "77")), help="replay start day")
    p.add_argument("--group", default=GROUP)
    p.add_argument("--metrics-port", type=int, default=9101)
    a = p.parse_args()
    _, cfg = load(DATA)
    raise SystemExit(run(day_ts(cfg, a.day), a.group, a.metrics_port))


if __name__ == "__main__":
    main()
