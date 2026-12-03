"""The drift monitor: reads the prediction log on a schedule and exports gauges to Prometheus.

Every ``--every`` seconds it takes the champion's last ``--window`` scored transactions,
rebuilds the model features from what was logged, and compares them with the training
validation window: PSI per feature (against the reference re-weighted to the window's
hours of day, and unweighted for comparison), KS per feature, PSI on the score, the flag
rate as a z-score, and recall on the transactions whose chargebacks have arrived. Prometheus evaluates the
alert rules in ``ops/prometheus/alerts.yml`` against these gauges.

The window is a count of transactions, not a span of time, so a replay that compresses a
day into minutes is monitored the same way as live traffic. It holds only rows scored by the
champion's current version: after a promotion the window of the old version says nothing about
the new one, so the whole pass (feature PSI, score PSI, flag rate, recall) waits until 500 rows
of the new version are logged, and the gauges keep their last values until then.

A pass that fails (the database is down, a row is malformed) is logged and counted in
``rtml_monitor_errors_total``, and the loop carries on. ``rtml_monitor_last_success_timestamp`` is
the wall-clock time of the last pass that finished without error, including one that found too
few rows and so set no gauges; ``rtml_monitor_pass_seconds`` is the duration of that pass.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import psycopg
from prometheus_client import Counter, Gauge, start_http_server

from rtml import timeline as tl
from rtml.config import DATA, PG_DSN
from rtml.dataset import day_slice, labels_as_of, load, pit_join
from rtml.features.defs import MODEL_FEATURES_V2, model_matrix
from rtml.monitor.drift import edges, flag_rate_z, hourly_reference, kind, ks, psi, psi_hour_matched
from rtml.serve.models import Registry
from rtml.store import get_store

log = logging.getLogger("rtml.monitor")

# The compose service runs the defaults; the demo's drift watcher derives its deadline from them.
WINDOW_ROWS = 3000
EVERY_S = 10.0
MIN_ROWS = 500  # rows of the champion's version below which a pass sets nothing

# Only the current champion's rows: after a promotion the old version's rows are not the new one's traffic.
WINDOW_SQL = (
    "SELECT txn_id, score, flagged, features FROM predictions"
    " WHERE role = 'champion' AND version = %s ORDER BY id DESC LIMIT %s"
)

PSI = Gauge("rtml_feature_psi", "PSI against the reference re-weighted to the window's hours", ["feature", "kind"])
RAW_PSI = Gauge("rtml_feature_psi_unmatched", "PSI against the whole-day reference", ["feature"])
KS = Gauge("rtml_feature_ks", "KS statistic of a feature against the reference window", ["feature"])
SCORE_PSI = Gauge("rtml_score_psi", "PSI of the champion's score against the reference window")
FLAG_RATE = Gauge("rtml_flag_rate", "Share of the window flagged by the champion")
FLAG_Z = Gauge("rtml_flag_rate_z", "Flag rate against the reference, as a z-score")
RECALL = Gauge("rtml_labelled_recall", "Champion recall on frauds whose chargebacks have arrived")
LABELLED = Gauge("rtml_labelled_frauds", "Frauds with a chargeback in the window")
WINDOW = Gauge("rtml_monitor_window", "Transactions in the monitored window")
NEWEST = Gauge("rtml_monitor_newest_event_timestamp", "Event time of the newest monitored transaction")
ERRORS = Counter("rtml_monitor_errors_total", "Monitor passes that failed")
LAST_SUCCESS = Gauge("rtml_monitor_last_success_timestamp", "Wall-clock time the last pass finished without error")
PASS_S = Gauge("rtml_monitor_pass_seconds", "Duration of the last pass that finished without error")


def reference() -> pd.DataFrame:
    tx, cfg = load(DATA)
    return pit_join(get_store(apply=False), day_slice(tx, cfg, *tl.VALID))


def fetch_window(version: str, window: int) -> list[tuple[Any, ...]]:
    """The newest ``window`` rows the champion of ``version`` scored."""
    with psycopg.connect(PG_DSN) as conn:
        return conn.execute(WINDOW_SQL, (version, window)).fetchall()


class Monitor:
    """The reference window's statistics, and the pass that compares the prediction log with them."""

    def __init__(
        self,
        ref: pd.DataFrame,
        labels: pd.DataFrame,
        window: int,
        champion: Callable[[], Any],
        fetch: Callable[[str, int], list[tuple[Any, ...]]] = fetch_window,
    ) -> None:
        self.ref = ref
        self.labels = labels
        self.window = window
        self.champion = champion
        self.fetch = fetch
        self.ref_x = model_matrix(ref, MODEL_FEATURES_V2)
        self.cuts = {f: edges(self.ref_x[f].to_numpy()) for f in MODEL_FEATURES_V2}
        ref_hours = self.ref_x["hour_of_day"].to_numpy()
        self.hourly = {
            f: hourly_reference(self.ref_x[f].to_numpy(), ref_hours, self.cuts[f]) for f in MODEL_FEATURES_V2
        }
        self.version, self.ref_score, self.ref_flag = "", np.array([]), 0.0

    def one_pass(self) -> bool:
        """Read the window and set the gauges; ``False`` when there is nothing to compare yet.

        Raises whatever the database or the arithmetic raises: ``step`` decides what to do about it.
        """
        champion = self.champion()
        if champion is None:
            return False
        if champion.version != self.version:
            score = champion.score(self.ref)
            self.ref_score = score
            self.ref_flag = float((score >= champion.threshold).mean())
            self.version = champion.version
        rows = self.fetch(self.version, self.window)
        if len(rows) < MIN_ROWS:
            return False
        feats = pd.DataFrame([r[3] if isinstance(r[3], dict) else json.loads(r[3]) for r in rows])
        x = model_matrix(feats, MODEL_FEATURES_V2)
        hours = x["hour_of_day"].to_numpy()
        for f in MODEL_FEATURES_V2:
            PSI.labels(f, kind(f)).set(psi_hour_matched(self.hourly[f], x[f].to_numpy(), hours, self.cuts[f]))
            RAW_PSI.labels(f).set(psi(self.ref_x[f].to_numpy(), x[f].to_numpy(), cuts=self.cuts[f]))
            KS.labels(f).set(ks(self.ref_x[f].to_numpy(), x[f].to_numpy()))
        scores = np.array([r[1] for r in rows], dtype=np.float64)
        flagged = np.array([r[2] for r in rows], dtype=bool)
        SCORE_PSI.set(psi(self.ref_score, scores))
        FLAG_RATE.set(float(flagged.mean()))
        FLAG_Z.set(flag_rate_z(self.ref_flag, int(flagged.sum()), len(rows)))
        # Labels as the chargeback feed has them at the newest event time in the window. A transaction
        # that is not in the generated data (one sent by hand) has no label: unknown, not fraud.
        now = pd.to_datetime(feats["ts"], utc=True).max()
        ids = [r[0] for r in rows]
        known = labels_as_of(self.labels.reindex(ids), now).to_numpy().astype(bool)
        LABELLED.set(int(known.sum()))
        if known.sum() >= 10:
            RECALL.set(float(flagged[known].mean()))
        WINDOW.set(len(rows))
        NEWEST.set(now.timestamp())
        return True

    def step(self) -> bool:
        """One pass, timed; a failure is logged and counted and the next pass starts clean."""
        t0 = time.perf_counter()
        try:
            self.one_pass()
        except Exception:
            ERRORS.inc()
            log.exception("monitor pass failed")
            return False
        PASS_S.set(time.perf_counter() - t0)
        LAST_SUCCESS.set(time.time())
        return True


def run(window: int, every: float, port: int) -> None:
    start_http_server(port)
    ref = reference()
    tx, _ = load(DATA)
    registry = Registry()
    registry.wait_ready()
    # Follow alias moves: the window is filtered by the champion's version, so a monitor that
    # kept the version it started with would watch the old champion's rows after a promotion.
    registry.start()
    monitor = Monitor(ref, tx.set_index("txn_id")[["chargeback_at"]], window, lambda: registry.models["champion"])
    log.info("reference: %d transactions from days %s", len(ref), tl.VALID)
    while True:
        monitor.step()
        time.sleep(every)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--window", type=int, default=WINDOW_ROWS)
    p.add_argument("--every", type=float, default=EVERY_S)
    p.add_argument("--port", type=int, default=9102)
    a = p.parse_args()
    run(a.window, a.every, a.port)


if __name__ == "__main__":
    main()
