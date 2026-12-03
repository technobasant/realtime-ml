"""The drift monitor's pass: what it reads, what it survives and what it exports.

No Postgres, MLflow or Feast: the log is a fake ``fetch``, the champion a stub and the reference a
generated frame.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import pytest
from prometheus_client import REGISTRY

from rtml.features.defs import CATEGORIES
from rtml.monitor import service
from rtml.monitor.service import MIN_ROWS, Monitor

NOW = pd.Timestamp("2026-03-01 12:00", tz="UTC")
DAY_BEFORE = NOW - pd.Timedelta(days=1)


def frame(n: int, seed: int, start: pd.Timestamp = DAY_BEFORE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ts": [(start + pd.Timedelta(minutes=i)).isoformat() for i in range(n)],
            "amount": rng.lognormal(3, 1, n),
            "merchant_category": rng.choice(CATEGORIES, n),
            "country": rng.choice(["NP", "IN"], n),
            "home_country": "NP",
            "cust_txn_count_1h": rng.poisson(1, n),
            "cust_txn_count_24h": rng.poisson(3, n),
            "cust_amount_sum_24h": rng.lognormal(4, 1, n),
            "cust_txn_count_7d": rng.poisson(9, n),
            "cust_amount_mean_7d": rng.lognormal(3, 0.5, n),
            "cust_last_txn_epoch": (start - pd.Timedelta(hours=2)).timestamp(),
            "cd_txn_count_30d": rng.poisson(5, n),
        }
    )


class Champion:
    threshold = 0.5

    def __init__(self, version: str) -> None:
        self.version = version
        self.scored = 0

    def score(self, df: pd.DataFrame) -> np.ndarray:
        self.scored += 1
        return np.linspace(0, 1, len(df))


def logged(n: int, ids: list[str] | None = None) -> list[tuple[Any, ...]]:
    feats = frame(n, seed=2).to_dict(orient="records")
    ids = ids if ids is not None else [f"t{i}" for i in range(n)]
    return [(ids[i], float(i) / n, i % 7 == 0, feats[i]) for i in range(n)]


def labels(known: list[str]) -> pd.DataFrame:
    """Only the generated transactions are in the label table; ``known`` ones have a chargeback already."""
    ids = [f"t{i}" for i in range(2000)]
    at = pd.Series(pd.NaT, index=ids, dtype="datetime64[ns, UTC]")
    at[known] = DAY_BEFORE
    return pd.DataFrame({"chargeback_at": at})


def monitor(fetch: Any, champion: Champion | None = None, known: list[str] | None = None) -> Monitor:
    champ = champion if champion is not None else Champion("3")
    return Monitor(frame(600, seed=1), labels(known or []), 3000, lambda: champ, fetch)


def gauge(name: str, **labels_: str) -> float | None:
    return REGISTRY.get_sample_value(name, labels_ or None)


def test_a_pass_with_enough_rows_sets_the_gauges() -> None:
    m = monitor(lambda version, window: logged(MIN_ROWS + 100))
    assert m.one_pass() is True
    assert gauge("rtml_monitor_window") == MIN_ROWS + 100
    assert gauge("rtml_feature_psi", feature="amount_log", kind="behavioural") is not None
    assert gauge("rtml_score_psi") is not None
    assert gauge("rtml_flag_rate") == pytest.approx(len([i for i in range(600) if i % 7 == 0]) / 600)


def test_a_transaction_sent_by_hand_has_no_label_and_does_not_stop_the_pass() -> None:
    # the README sends t_demo through /score; it is in the prediction log and not in the generated data
    ids = [f"t{i}" for i in range(MIN_ROWS + 20)]
    ids[3], ids[-1] = "t_demo", "t_demo_2"
    known = [i for i in ids[:60] if i != "t_demo"]
    m = monitor(lambda version, window: logged(MIN_ROWS + 20, ids), known=known)
    assert m.one_pass() is True  # no KeyError
    assert gauge("rtml_labelled_frauds") == len(known)  # the unknown ones count as not fraud, not as an error


def test_too_few_rows_of_the_current_version_wait_and_set_nothing() -> None:
    m = monitor(lambda version, window: logged(MIN_ROWS + 100))
    m.one_pass()
    before = gauge("rtml_monitor_window")
    m.fetch = lambda version, window: logged(MIN_ROWS - 1)
    assert m.one_pass() is False
    assert gauge("rtml_monitor_window") == before  # untouched, not reset


def test_the_window_is_read_for_the_champions_version_and_rescored_when_it_changes() -> None:
    asked: list[tuple[str, int]] = []

    def fetch(version: str, window: int) -> list[tuple[Any, ...]]:
        asked.append((version, window))
        return []

    champ = Champion("3")
    m = monitor(fetch, champ)
    m.one_pass()
    m.one_pass()
    champ.version = "4"  # a promotion
    m.one_pass()
    assert asked == [("3", 3000), ("3", 3000), ("4", 3000)]
    assert champ.scored == 2  # the reference was scored once per version


def test_the_sql_filters_by_version_and_role(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Conn:
        def __enter__(self) -> Conn:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def execute(self, sql: str, params: tuple[Any, ...]) -> Any:
            seen["sql"], seen["params"] = sql, params
            return SimpleNamespace(fetchall=lambda: [])

    monkeypatch.setattr(psycopg, "connect", lambda dsn: Conn())
    assert service.fetch_window("7", 3000) == []
    assert "version = %s" in seen["sql"] and "role = 'champion'" in seen["sql"]
    assert seen["sql"].index("version = %s") < seen["sql"].index("LIMIT %s")
    assert seen["params"] == ("7", 3000)


def test_no_champion_yet_is_a_pass_with_nothing_to_do() -> None:
    m = Monitor(frame(600, seed=1), labels([]), 3000, lambda: None, lambda v, w: pytest.fail("read the log"))
    assert m.one_pass() is False


def test_a_failed_pass_is_counted_and_the_next_one_runs() -> None:
    calls = {"n": 0}

    def fetch(version: str, window: int) -> list[tuple[Any, ...]]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise psycopg.OperationalError("connection refused")
        return logged(MIN_ROWS + 50)

    m = monitor(fetch)
    errors = gauge("rtml_monitor_errors_total") or 0.0
    ok_at = gauge("rtml_monitor_last_success_timestamp") or 0.0
    assert m.step() is False
    assert gauge("rtml_monitor_errors_total") == errors + 1
    assert (gauge("rtml_monitor_last_success_timestamp") or 0.0) == ok_at  # a failure is not a success
    assert m.step() is True  # the loop carries on
    assert gauge("rtml_monitor_errors_total") == errors + 1
    assert (gauge("rtml_monitor_last_success_timestamp") or 0.0) > ok_at
    assert (gauge("rtml_monitor_pass_seconds") or 0.0) > 0


def test_a_malformed_logged_row_is_an_error_not_a_dead_monitor() -> None:
    rows = logged(MIN_ROWS + 10)
    rows[5] = (rows[5][0], rows[5][1], rows[5][2], "{not json")
    m = monitor(lambda version, window: rows)
    errors = gauge("rtml_monitor_errors_total") or 0.0
    assert m.step() is False
    assert gauge("rtml_monitor_errors_total") == errors + 1


def test_a_pass_that_waits_for_rows_counts_as_alive() -> None:
    m = monitor(lambda version, window: logged(5))
    ok_at = gauge("rtml_monitor_last_success_timestamp") or 0.0
    assert m.step() is True
    assert (gauge("rtml_monitor_last_success_timestamp") or 0.0) > ok_at
