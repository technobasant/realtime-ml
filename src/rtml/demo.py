"""The end-to-end run behind ``make demo``, recorded to ``results/live.json``.

1. Replay the start of the shadow day: a warm-up, then three request rates; the champion
   (v1) answers, the challenger (v2) is scored in shadow. Latency per level.
2. End-to-end parity: the features the API served against a point-in-time join.
3. Gate v2 against v1 on the shadow log with matured labels; promote if it passes.
4. Register an equal challenger (v2 retrained with another seed) and replay into the
   drifted day; record when the drift alert fires in Prometheus.
5. Gate the equal challenger; it should be refused.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import httpx
import pandas as pd
import psycopg
from confluent_kafka import Consumer, KafkaException, TopicPartition

from rtml import timeline as tl
from rtml.config import DATA, KAFKA_BOOTSTRAP, MLFLOW_TRACKING_URI, PG_DSN, RESULTS, TXN_TOPIC
from rtml.dataset import day_ts, load
from rtml.experiments.common import environment
from rtml.gate import LATENCY_BUDGET_MS
from rtml.monitor.service import EVERY_S as MONITOR_EVERY_S
from rtml.serve.live import aliases, parity, run_live_gate, shadow_latency
from rtml.serve.replay import Level, replay
from rtml.stream.processor import GROUP as PROCESSOR_GROUP
from rtml.train import Spec, fit, pit_frames, register

API = os.environ.get("RTML_API", "http://localhost:8800")
PROM = os.environ.get("RTML_PROMETHEUS", "http://localhost:9095")
# 500 requests first, reported separately: the first minute of a fresh stack includes the
# processor's consumer-group join and every first-time connection and cache fill.
WARMUP = Level(25, 500)
LEVELS = [Level(25, 2000), Level(50, 3000), Level(100, 4000)]


def max_id() -> int:
    with psycopg.connect(PG_DSN) as conn:
        row = conn.execute("SELECT coalesce(max(id), 0) FROM predictions").fetchone()
    return int(row[0]) if row else 0


def wait_for(pred: Any, timeout_s: float = 120.0, every: float = 2.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return time.monotonic() - t0
        time.sleep(every)
    raise TimeoutError("condition not met")


def api_models() -> dict[str, Any]:
    models: dict[str, Any] = httpx.get(f"{API}/healthz", timeout=5).json()["models"]
    return models


def firing(name: str) -> bool:
    alerts = httpx.get(f"{PROM}/api/v1/alerts", timeout=5).json()["data"]["alerts"]
    return any(a["labels"].get("alertname") == name and a["state"] == "firing" for a in alerts)


# What stands between "the prediction log has the rows" and "FeatureDrift fires". The monitor's
# interval is its own default; Prometheus's scrape interval, rule interval and the alert's
# `for:` are read from the running Prometheus (``prometheus_chain``), and these constants are
# what the stack ships with (ops/prometheus/prometheus.yml, ops/prometheus/alerts.yml) when
# it cannot be asked.
SCRAPE_S = 5.0
EVAL_S = 5.0
ALERT_FOR_S = 15.0
# One monitor pass: 3,000 rows read back, PSI and KS per feature. The floor of the allowance: the watch
# raises it to twice the longest pass Prometheus reports (``rtml_monitor_pass_seconds``) when that is more.
MONITOR_COMPUTE_S = 10.0
WATCH_MARGIN_S = 15.0
LOG_CATCHUP_CAP_S = 120.0  # longest the demo waits for the prediction log to hold every row
WATCH_CAP_S = 180.0  # longest the whole wait after the replay returns, catch-up included
POLL_S = 1.0
ALERT = "FeatureDrift"
PSI_QUERY = 'max(rtml_feature_psi{kind="behavioural"})'  # the FeatureDrift expression, without the threshold
PASS_QUERY = "max(rtml_monitor_pass_seconds)"
ERRORS_QUERY = "sum(rtml_monitor_errors_total)"


@dataclass(frozen=True)
class Chain:
    """The stages after the prediction log holds the rows; any one may be a full interval late."""

    monitor_every_s: float = MONITOR_EVERY_S
    monitor_compute_s: float = MONITOR_COMPUTE_S
    scrape_s: float = SCRAPE_S
    eval_s: float = EVAL_S
    alert_for_s: float = ALERT_FOR_S
    margin_s: float = WATCH_MARGIN_S

    def after_catch_up_s(self) -> float:
        return (
            self.monitor_every_s
            + self.monitor_compute_s
            + self.scrape_s
            + self.eval_s
            + self.alert_for_s
            + self.margin_s
        )


def watch_deadline_s(catchup_s: float, chain: Chain, cap_s: float = WATCH_CAP_S) -> float:
    """Seconds after the replay returns at which to stop watching: catch-up, then the chain."""
    return min(catchup_s + chain.after_catch_up_s(), cap_s)


def with_observed_pass(chain: Chain, peak_pass_s: float | None) -> Chain:
    """The chain with the monitor's compute allowance set to twice the longest pass seen, if that is more."""
    if peak_pass_s is None:
        return chain
    return replace(chain, monitor_compute_s=max(chain.monitor_compute_s, 2 * peak_pass_s))


def seconds(duration: str) -> float:
    """A Prometheus duration such as ``5s`` or ``1m``."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m)", duration.strip())
    if m is None:
        raise ValueError(duration)
    return float(m[1]) * {"ms": 0.001, "s": 1.0, "m": 60.0}[m[2]]


def prometheus_chain() -> Chain:
    """The chain with Prometheus's own scrape interval, rule interval and `for:`, where readable."""
    chain = Chain()
    try:
        groups = httpx.get(f"{PROM}/api/v1/rules", params={"type": "alert"}, timeout=5).json()["data"]["groups"]
        for g in groups:
            for rule in g["rules"]:
                if rule["name"] == ALERT:
                    chain = replace(chain, alert_for_s=float(rule["duration"]), eval_s=float(g["interval"]))
        targets = httpx.get(f"{PROM}/api/v1/targets", params={"state": "active"}, timeout=5).json()["data"]
        scrape = [seconds(t["scrapeInterval"]) for t in targets["activeTargets"] if "scrapeInterval" in t]
        if scrape:
            chain = replace(chain, scrape_s=max(scrape))
    except (httpx.HTTPError, KeyError, ValueError):
        pass
    return chain


def health() -> dict[str, Any]:
    out: dict[str, Any] = httpx.get(f"{API}/healthz", timeout=5).json()
    return out


def logged_rows(txn_ids: list[str]) -> int:
    """Transactions of this replay whose champion row the prediction log has written: what the monitor reads."""
    with psycopg.connect(PG_DSN) as conn:
        row = conn.execute(
            "SELECT count(DISTINCT txn_id) FROM predictions WHERE role = 'champion' AND txn_id = ANY(%s)", (txn_ids,)
        ).fetchone()
    return int(row[0]) if row else 0


def prom_scalar(query: str) -> float | None:
    """The newest scraped value of an instant query, or ``None`` when Prometheus has no series for it."""
    result = httpx.get(f"{PROM}/api/v1/query", params={"query": query}, timeout=5).json()["data"]["result"]
    return float(result[0]["value"][1]) if result else None


def behavioural_psi() -> float | None:
    """The newest scraped value of the expression the alert is built on."""
    return prom_scalar(PSI_QUERY)


def monitor_pass_seconds() -> float | None:
    """How long the drift monitor's last pass took, as scraped."""
    return prom_scalar(PASS_QUERY)


def monitor_errors() -> float | None:
    """Passes the drift monitor has failed so far, as scraped."""
    return prom_scalar(ERRORS_QUERY)


def counter_increase(before: float | None, after: float | None) -> int | None:
    """What a counter rose by between two reads; ``None`` if one is unreadable or it was reset by a restart."""
    if before is None or after is None or after < before:
        return None
    return round(after - before)


def readable(fn: Callable[[], float | None]) -> float | None:
    """``fn()``, or ``None`` when Prometheus cannot be read."""
    try:
        return fn()
    except (httpx.HTTPError, KeyError, ValueError):
        return None


class ConsumerLag:
    """The stream processor's lag: messages on the topic that its consumer group has not committed.

    The features the API serves, and so the features the monitor sees, come from the online store
    the processor fills from this topic: while it lags, a drifted payment is scored on features
    that predate it.
    """

    def __init__(self, group: str = PROCESSOR_GROUP) -> None:
        self.consumer = Consumer({"bootstrap.servers": KAFKA_BOOTSTRAP, "group.id": group, "enable.auto.commit": False})
        parts = self.consumer.list_topics(TXN_TOPIC, timeout=5).topics[TXN_TOPIC].partitions
        self.partitions = [TopicPartition(TXN_TOPIC, p) for p in parts]

    def read(self) -> int:
        lag = 0
        for tp in self.consumer.committed(self.partitions, timeout=5):
            low, high = self.consumer.get_watermark_offsets(tp, timeout=5)
            lag += max(high - (tp.offset if tp.offset >= 0 else low), 0)  # no commit yet: from the start
        return lag

    def close(self) -> None:
        self.consumer.close()


def poll_alert(name: str, out: dict[str, Any], lag: ConsumerLag | None = None) -> None:
    try:
        if firing(name) and "alert_at" not in out:
            out["alert_at"] = time.time()
    except (httpx.HTTPError, KeyError, ValueError):
        pass
    psi_now = readable(behavioural_psi)
    if psi_now is not None and psi_now > out.get("peak_psi", float("-inf")):
        out["peak_psi"] = psi_now
    pass_s = readable(monitor_pass_seconds)
    if pass_s is not None and pass_s > out.get("peak_pass_s", float("-inf")):
        out["peak_pass_s"] = pass_s
    if lag is not None:
        with contextlib.suppress(KafkaException):
            out["peak_lag"] = max(lag.read(), out.get("peak_lag", 0))


async def watch_alert(
    name: str,
    out: dict[str, Any],
    stop: asyncio.Event,
    fired: asyncio.Event | None = None,
    lag: ConsumerLag | None = None,
) -> None:
    """Poll once a second until ``stop``: when the alert fires, the PSI peak and the processor's lag peak."""
    while not stop.is_set():
        await asyncio.to_thread(poll_alert, name, out, lag)
        if "alert_at" in out and fired is not None:
            fired.set()
        await asyncio.sleep(POLL_S)


async def wait_until(pred: Callable[[], bool], timeout_s: float, every_s: float | None = None) -> float | None:
    """Seconds until ``pred`` holds, or ``None`` if it does not within ``timeout_s``."""
    every_s = POLL_S if every_s is None else every_s
    t0 = time.monotonic()
    while True:
        if await asyncio.to_thread(pred):
            return time.monotonic() - t0
        if time.monotonic() - t0 >= timeout_s:
            return None
        await asyncio.sleep(every_s)


async def drift_phase(
    tx: pd.DataFrame, start: pd.Timestamp, offset: int, n: int, timings: Chain | None = None
) -> dict[str, Any]:
    """Replay into the drifted day and watch for the alert.

    The monitor reads the prediction log and the log is written asynchronously, so a slow host
    delays the alert by however far the log lags the sender. After the replay returns the demo
    waits for the log to hold every row, then watches for the rest of the chain.
    """
    chain: Chain = timings if timings is not None else await asyncio.to_thread(prometheus_chain)
    info: dict[str, Any] = {}
    stop, fired = asyncio.Event(), asyncio.Event()
    # This replay's own transactions: rows left in the log's queue from an earlier phase cannot count.
    sent_ids = tx[tx.ts >= start].sort_values("ts")["txn_id"].iloc[offset : offset + n].tolist()
    dropped_before: int | None
    try:
        dropped_before = int((await asyncio.to_thread(health))["log_dropped"])
    except (httpx.HTTPError, KeyError, ValueError):
        dropped_before = None
    lag: ConsumerLag | None
    try:
        lag = await asyncio.to_thread(ConsumerLag)
    except KafkaException:
        lag = None
    errors_before = await asyncio.to_thread(readable, monitor_errors)
    watcher = asyncio.create_task(watch_alert(ALERT, info, stop, fired, lag))
    t0 = time.time()
    res, _ = await replay(tx, [Level(100, n)], API, start, offset)
    returned = time.monotonic()
    target = res[0]["ok"]
    rows = 0

    def caught_up_or_fired() -> bool:
        nonlocal rows
        rows = logged_rows(sent_ids)
        return rows >= target or fired.is_set()  # nothing left to wait for once it has fired

    waited = await wait_until(caught_up_or_fired, LOG_CATCHUP_CAP_S)
    catchup_s = waited if rows >= target else None
    # The deadline follows the monitor's slowest pass seen so far, and is worked out again every poll: the
    # passes after the catch-up are the ones the alert waits for, and one may be slower than any before it.
    basis_s = waited if waited is not None else LOG_CATCHUP_CAP_S
    while True:
        used = with_observed_pass(chain, info.get("peak_pass_s"))
        deadline_s = watch_deadline_s(basis_s, used)
        remaining_s = deadline_s - (time.monotonic() - returned)
        if fired.is_set() or remaining_s <= 0:
            break
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(fired.wait(), timeout=min(remaining_s, POLL_S))
    chain = used
    watched_s = time.monotonic() - returned
    stop.set()
    await watcher
    errors_after = await asyncio.to_thread(readable, monitor_errors)
    if lag is not None:
        lag.close()
    try:
        state = await asyncio.to_thread(health)
        dropped = int(state["log_dropped"]) - dropped_before if dropped_before is not None else None
        queued = int(state["log_queue"])
    except (httpx.HTTPError, KeyError, ValueError):
        dropped, queued = None, None
    info["replay"] = res[0]
    info["replay_started_at"] = t0
    info["watch"] = {
        "log_rows_expected": target,
        "log_rows_written": rows,
        "log_catchup_s": round(catchup_s, 1) if catchup_s is not None else None,
        "deadline_s": round(deadline_s, 1),
        "watched_s": round(watched_s, 1),
        "chain": asdict(chain),  # the monitor's compute allowance is the one the deadline used
        "peak_monitor_pass_s": round(info["peak_pass_s"], 2) if "peak_pass_s" in info else None,
        # As scraped: an error in the last scrape interval is not yet counted.
        "monitor_errors": counter_increase(errors_before, errors_after),
        "peak_behavioural_psi": round(info["peak_psi"], 3) if "peak_psi" in info else None,
        "peak_processor_lag_msgs": info.get("peak_lag"),
        "predlog_dropped": dropped,
        "predlog_queue_at_end": queued,
    }
    return info


def has_predictions() -> bool:
    with psycopg.connect(PG_DSN) as conn:
        row = conn.execute("SELECT EXISTS (SELECT 1 FROM predictions)").fetchone()
    return bool(row and row[0])


def require_fresh_stack() -> None:
    """The gate reads the whole shadow log and the monitor's window holds the newest rows: a second run
    on the same stack would measure the first run's traffic as well."""
    if has_predictions():
        raise SystemExit("the stack has already run a demo; run `make down && make up train serve` first")


def quick() -> None:
    """The CI smoke run: a short replay, parity and a gate decision, with invariants checked."""
    tx, cfg = load(DATA)
    first = max_id()
    levels, _ = asyncio.run(replay(tx, [Level(20, 300), Level(50, 500)], API, day_ts(cfg, tl.SHADOW[0])))
    time.sleep(5)
    par = parity(first)
    dec = run_live_gate(label_delay_days=30, latency_budget_ms=LATENCY_BUDGET_MS, apply=False)
    sent = sum(lv["sent"] for lv in levels)
    errors = sum(lv["errors"] for lv in levels)
    lost = sum(lv.get("publish_failed", 0) + lv.get("publish_unflushed", 0) for lv in levels)
    print(json.dumps({"latency": levels, "parity": par, "gate": dec.reason}, indent=2, default=str))
    assert errors == 0, f"{errors} failed requests"
    assert lost == 0, f"{lost} transactions never reached Kafka"
    assert par["rows"] == sent, f"logged {par['rows']} of {sent}"
    assert dec.n_paired == sent, f"shadow scored {dec.n_paired} of {sent}"
    assert par["row_parity_pct"] > 90, "served features disagree with the point-in-time join"


def main() -> None:
    require_fresh_stack()
    if "--quick" in sys.argv:
        quick()
        return
    tx, cfg = load(DATA)
    out: dict[str, Any] = {"environment": environment(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    start = day_ts(cfg, tl.SHADOW[0])
    out["models_before"] = aliases()
    first = max_id()

    # 1. latency at three request rates, shadow scoring on
    levels, offset = asyncio.run(replay(tx, [WARMUP, *LEVELS], API, start))
    out["warmup"], out["latency"] = levels[0], levels[1:]
    time.sleep(5)

    # 2. end-to-end parity of served features
    out["parity"] = parity(first)

    # 3. gate v2 against v1, promote on a pass
    d1 = run_live_gate(label_delay_days=30, latency_budget_ms=LATENCY_BUDGET_MS, apply=True)
    out["gate_better"] = asdict(d1)
    if d1.promote:
        new = aliases()["champion"]
        out["promotion_pickup_s"] = round(wait_for(lambda: api_models()["champion"] == new), 1)

    # 4. an equal challenger, then the drifted day
    _, (train, valid) = pit_frames(DATA, tl.TRAIN, tl.VALID)
    m = fit(Spec("v2-seed1", "v2", seed=1), train, valid, cfg)
    version = register(m, "challenger", MLFLOW_TRACKING_URI)
    wait_for(lambda: api_models()["challenger"] == version)
    drift_day = cfg.drift_day if cfg.drift_day is not None else tl.SHADOW[0] + 1
    rows_left = int(((tx.ts >= start) & (tx.ts < day_ts(cfg, drift_day))).sum()) - offset
    first_drift = int(((tx.ts >= start) & (tx.ts < day_ts(cfg, drift_day))).sum())
    info = asyncio.run(drift_phase(tx, start, offset, rows_left + 5000))
    # The replay splits at midnight; the second part starts with the first drifted transaction.
    starts = info["replay"].get("parts_started_at") or [info["replay_started_at"] + (first_drift - offset) / 100.0]
    drift_sent_at = starts[-1]
    out["drift"] = {
        "drift_day": cfg.drift_day,
        "inflation": cfg.drift_inflation,
        "alert": "FeatureDrift",
        "fired": "alert_at" in info,
        "seconds_after_first_drifted_txn": round(info["alert_at"] - drift_sent_at, 1) if "alert_at" in info else None,
        "replay": info["replay"],
        "watch": info["watch"],
    }

    # 5. gate the equal challenger
    d2 = run_live_gate(label_delay_days=30, latency_budget_ms=LATENCY_BUDGET_MS, apply=True)
    out["gate_equal"] = asdict(d2)
    out["models_after"] = aliases()
    out["shadow_log_latency"] = shadow_latency()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "live.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ("latency", "parity", "drift")}, indent=2, default=str))
    print("gate (v2 vs v1):", d1.reason)
    print("gate (v2 seed 1 vs v2):", d2.reason)


if __name__ == "__main__":
    main()
