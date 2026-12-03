"""The demo's drift watcher: how long it waits is derived from the log lag and the alert chain.

No containers: the replay, the prediction log and Prometheus are replaced by small fakes, and
the chain's intervals are scaled down to fractions of a second.
"""

from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest

from rtml import demo
from rtml.demo import (
    Chain,
    ConsumerLag,
    counter_increase,
    drift_phase,
    prometheus_chain,
    readable,
    seconds,
    wait_until,
    watch_deadline_s,
    with_observed_pass,
)

TINY = Chain(
    monitor_every_s=0.1, monitor_compute_s=0.1, scrape_s=0.05, eval_s=0.05, alert_for_s=0.1, margin_s=0.1
)  # 0.5 s after the log has caught up


class Stack:
    """The replay returns at once; the log then fills ``per_poll`` rows at a time up to ``cap`` rows."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, sent: int, per_poll: int, cap: int | None = None) -> None:
        self.rows = 0
        self.per_poll = per_poll
        self.cap = sent if cap is None else cap
        self.caught_up_at: float | None = None
        self.fire_after_catchup_s: float | None = None
        self.psi = [0.05, 0.31, 0.12]
        self.dropped = [3, 7]
        self.asked: list[list[str]] = []
        self.lags = [0, 340, 120, 0]
        self.pass_s = [0.01]  # the monitor's passes, as Prometheus reports them: well under the chain's allowance
        self.errors = [1.0, 4.0]  # rtml_monitor_errors_total before and after

        class FakeLag:
            def read(inner) -> int:
                return self.lags.pop(0) if len(self.lags) > 1 else self.lags[0]

            def close(inner) -> None:
                pass

        async def replay(*_: Any, **__: Any) -> tuple[list[dict[str, Any]], int]:
            return [{"sent": sent, "ok": sent}], sent

        def logged_rows(ids: list[str]) -> int:
            self.asked.append(ids)
            self.rows = min(self.rows + self.per_poll, self.cap)
            if self.rows >= sent and self.caught_up_at is None:
                self.caught_up_at = time.monotonic()
            return self.rows

        def firing(_: str) -> bool:
            if self.fire_after_catchup_s is None or self.caught_up_at is None:
                return False
            return time.monotonic() - self.caught_up_at >= self.fire_after_catchup_s

        def psi() -> float | None:
            return self.psi.pop(0) if len(self.psi) > 1 else self.psi[0]

        def pass_seconds() -> float | None:
            return self.pass_s.pop(0) if len(self.pass_s) > 1 else self.pass_s[0]

        def errors() -> float | None:
            return self.errors.pop(0) if len(self.errors) > 1 else self.errors[0]

        def health() -> dict[str, Any]:
            return {"log_dropped": self.dropped.pop(0) if len(self.dropped) > 1 else self.dropped[0], "log_queue": 0}

        monkeypatch.setattr(demo, "ConsumerLag", FakeLag)
        monkeypatch.setattr(demo, "replay", replay)
        monkeypatch.setattr(demo, "logged_rows", logged_rows)
        monkeypatch.setattr(demo, "firing", firing)
        monkeypatch.setattr(demo, "behavioural_psi", psi)
        monkeypatch.setattr(demo, "health", health)
        monkeypatch.setattr(demo, "monitor_pass_seconds", pass_seconds)
        monkeypatch.setattr(demo, "monitor_errors", errors)
        monkeypatch.setattr(demo, "POLL_S", 0.01)


# Shuffled on purpose: the replay sends in event-time order, not in frame order.
TX = pd.DataFrame(
    {
        "ts": pd.date_range("2026-01-02", periods=150, freq="s", tz="UTC")[::-1],
        "txn_id": [f"t_{i}" for i in range(150)][::-1],
    }
)
OFFSET = 10


def run_phase() -> dict[str, Any]:
    return asyncio.run(drift_phase(TX, pd.Timestamp("2026-01-01", tz="UTC"), OFFSET, 100, timings=TINY))


def test_the_deadline_is_catchup_plus_every_stage_of_the_chain() -> None:
    # 10 s monitor + 10 s compute + 5 s scrape + 5 s rule evaluation + 15 s `for:` + 15 s margin
    assert Chain().after_catch_up_s() == 60
    assert watch_deadline_s(0, Chain()) == 60
    assert watch_deadline_s(45, Chain()) == 105


def test_the_whole_wait_is_capped() -> None:
    assert watch_deadline_s(demo.LOG_CATCHUP_CAP_S, Chain()) == demo.WATCH_CAP_S
    assert watch_deadline_s(500, Chain()) == demo.WATCH_CAP_S
    assert watch_deadline_s(5, Chain(), cap_s=30) == 30


def test_the_monitors_interval_is_not_a_second_copy() -> None:
    from rtml.monitor import service

    assert Chain().monitor_every_s == service.EVERY_S


def test_seconds_reads_prometheus_durations() -> None:
    assert seconds("5s") == 5
    assert seconds("1m") == 60
    assert seconds("500ms") == 0.5
    with pytest.raises(ValueError, match="soon"):
        seconds("soon")


def test_wait_until_returns_the_wait_or_none() -> None:
    calls = iter([False, False, True])
    waited = asyncio.run(wait_until(lambda: next(calls), timeout_s=5, every_s=0.01))
    assert waited is not None and waited < 1
    assert asyncio.run(wait_until(lambda: False, timeout_s=0.05, every_s=0.01)) is None


def test_prometheus_chain_reads_the_rule_and_scrape_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: str, **_: Any) -> httpx.Response:
        if url.endswith("/api/v1/rules"):
            body: dict[str, Any] = {
                "groups": [
                    {
                        "interval": 30,
                        "rules": [{"name": "Other", "duration": 1}, {"name": "FeatureDrift", "duration": 20}],
                    }
                ]
            }
        else:
            body = {"activeTargets": [{"scrapeInterval": "10s"}, {"scrapeInterval": "5s"}, {}]}
        return httpx.Response(200, json={"data": body})

    monkeypatch.setattr(httpx, "get", get)
    chain = prometheus_chain()
    assert (chain.alert_for_s, chain.eval_s, chain.scrape_s) == (20, 30, 10)


def test_prometheus_chain_falls_back_to_the_shipped_values(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(*_: Any, **__: Any) -> httpx.Response:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "get", get)
    assert prometheus_chain() == Chain()


def test_an_alert_that_fires_after_a_lagging_log_catches_up_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(monkeypatch, sent=100, per_poll=10)  # ten polls to catch up
    stack.fire_after_catchup_s = 0.3  # inside the 0.5 s the chain allows
    info = run_phase()
    assert "alert_at" in info
    watch = info["watch"]
    assert watch["log_rows_written"] == 100
    assert watch["log_catchup_s"] is not None and watch["log_catchup_s"] > 0
    assert watch["watched_s"] < watch["deadline_s"]
    assert watch["peak_behavioural_psi"] == 0.31
    assert watch["predlog_dropped"] == 4
    assert watch["peak_processor_lag_msgs"] == 340
    assert watch["chain"]["alert_for_s"] == TINY.alert_for_s


def test_only_the_replays_own_transactions_count_towards_the_catch_up(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(monkeypatch, sent=100, per_poll=100)
    run_phase()
    # rows 10..109 in event-time order; earlier phases' rows (0..9) and later ones are not asked about
    assert stack.asked
    assert all(ids == [f"t_{i}" for i in range(OFFSET, OFFSET + 100)] for ids in stack.asked)


def test_a_miss_records_what_makes_it_diagnosable(monkeypatch: pytest.MonkeyPatch) -> None:
    Stack(monkeypatch, sent=100, per_poll=100)  # the alert never fires
    info = run_phase()
    assert "alert_at" not in info
    watch = info["watch"]
    # the whole chain was watched after the log caught up, not a fixed time after the replay
    assert watch["watched_s"] >= watch["log_catchup_s"] + TINY.after_catch_up_s() - 0.05
    assert watch["deadline_s"] == pytest.approx(watch["log_catchup_s"] + TINY.after_catch_up_s(), abs=0.2)
    assert watch["peak_behavioural_psi"] == 0.31


def test_a_log_that_never_catches_up_is_waited_for_up_to_its_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Stack(monkeypatch, sent=100, per_poll=10, cap=60)
    monkeypatch.setattr(demo, "LOG_CATCHUP_CAP_S", 0.2)
    info = run_phase()
    watch = info["watch"]
    assert watch["log_catchup_s"] is None
    assert watch["log_rows_written"] == 60
    assert watch["log_rows_expected"] == 100
    assert watch["deadline_s"] == pytest.approx(0.2 + TINY.after_catch_up_s(), abs=0.05)


class FakeKafka:
    """A topic of two partitions: ``committed`` and ``end`` offsets per partition."""

    def __init__(self, committed: list[int], end: list[int], low: int = 0) -> None:
        self.committed_offsets, self.end, self.low = committed, end, low

    def list_topics(self, topic: str, timeout: float) -> Any:
        parts = dict.fromkeys(range(len(self.end)))
        return SimpleNamespace(topics={topic: SimpleNamespace(partitions=parts)})

    def committed(self, partitions: list[Any], timeout: float) -> list[Any]:
        for tp, off in zip(partitions, self.committed_offsets, strict=True):
            tp.offset = off
        return partitions

    def get_watermark_offsets(self, tp: Any, timeout: float) -> tuple[int, int]:
        return self.low, self.end[tp.partition]


def test_consumer_lag_is_the_end_offsets_less_the_committed_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "Consumer", lambda conf: FakeKafka([100, 250], [180, 250]))
    assert ConsumerLag().read() == 80


def test_a_group_with_no_commit_yet_lags_from_the_start_of_the_log(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "Consumer", lambda conf: FakeKafka([-1001, -1001], [30, 20], low=5))
    assert ConsumerLag().read() == 25 + 15


def test_the_compute_allowance_is_twice_the_longest_pass_when_that_is_more() -> None:
    chain = Chain()  # 10 s allowance
    assert with_observed_pass(chain, None) == chain
    assert with_observed_pass(chain, 3.0) == chain  # 2 x 3 s is under the 10 s floor
    slow = with_observed_pass(chain, 8.0)
    assert slow.monitor_compute_s == 16.0
    assert slow.after_catch_up_s() == chain.after_catch_up_s() + 6


def test_a_slow_monitor_lengthens_the_deadline_and_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(monkeypatch, sent=100, per_poll=100)  # the alert never fires
    stack.pass_s = [0.05, 0.4, 0.1]  # peak 0.4 s: 0.8 s allowance against the 0.1 s the chain started with
    watch = run_phase()["watch"]
    assert watch["peak_monitor_pass_s"] == 0.4
    assert watch["chain"]["monitor_compute_s"] == pytest.approx(0.8)
    assert watch["deadline_s"] == pytest.approx(watch["log_catchup_s"] + TINY.after_catch_up_s() + 0.7, abs=0.2)
    assert watch["watched_s"] >= watch["log_catchup_s"] + TINY.after_catch_up_s() + 0.7 - 0.05


def test_a_fast_monitor_leaves_the_deadline_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    Stack(monkeypatch, sent=100, per_poll=100)
    watch = run_phase()["watch"]
    assert watch["peak_monitor_pass_s"] == 0.01
    assert watch["chain"]["monitor_compute_s"] == TINY.monitor_compute_s


def test_the_watch_records_how_many_passes_the_monitor_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    Stack(monkeypatch, sent=100, per_poll=100)
    assert run_phase()["watch"]["monitor_errors"] == 3  # 1 before the replay, 4 after the watch


def test_a_prometheus_that_cannot_be_read_leaves_the_monitor_fields_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    Stack(monkeypatch, sent=100, per_poll=100)

    def down() -> float | None:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(demo, "monitor_pass_seconds", down)
    monkeypatch.setattr(demo, "monitor_errors", down)
    watch = run_phase()["watch"]
    assert watch["peak_monitor_pass_s"] is None
    assert watch["monitor_errors"] is None
    assert watch["chain"]["monitor_compute_s"] == TINY.monitor_compute_s


def test_counter_increase_and_readable() -> None:
    assert counter_increase(2.0, 5.0) == 3
    assert counter_increase(2.0, 2.0) == 0
    assert counter_increase(None, 5.0) is None
    assert counter_increase(2.0, None) is None
    assert counter_increase(40.0, 1.0) is None  # the monitor restarted: the counter began again
    assert readable(lambda: 1.5) == 1.5

    def down() -> float | None:
        raise httpx.ConnectError("down")

    assert readable(down) is None


def test_the_monitors_series_are_queried_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def get(url: str, params: dict[str, str], **_: Any) -> httpx.Response:
        asked.append(params["query"])
        return httpx.Response(200, json={"data": {"result": [{"value": [0, "2.5"]}]}})

    monkeypatch.setattr(httpx, "get", get)
    assert demo.monitor_pass_seconds() == 2.5
    assert demo.monitor_errors() == 2.5
    assert asked == ["max(rtml_monitor_pass_seconds)", "sum(rtml_monitor_errors_total)"]


def test_a_stack_that_has_already_run_a_demo_is_refused_before_any_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(demo, "has_predictions", lambda: True)
    monkeypatch.setattr(demo, "quick", lambda: ran.append("quick"))
    monkeypatch.setattr(demo, "load", lambda *_: ran.append("load"))
    for argv in (["demo"], ["demo", "--quick"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            demo.main()
        assert str(stop.value) == "the stack has already run a demo; run `make down && make up train serve` first"
    assert ran == []


def test_the_smoke_run_still_starts_on_a_fresh_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(demo, "has_predictions", lambda: False)
    monkeypatch.setattr(demo, "quick", lambda: ran.append("quick"))
    monkeypatch.setattr(sys, "argv", ["demo", "--quick"])
    demo.main()
    assert ran == ["quick"]
