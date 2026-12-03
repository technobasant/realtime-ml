# Changelog

## 0.2.0 — 2026-12-03

Serving and operations hardening.

- Prediction log: the writer thread no longer dies. A failed reconnect inside the error path
  used to end it, after which the API kept scoring while the 100,000-row queue filled and then
  dropped. It now connects and reconnects in a loop with a capped (5 s) backoff and a 5 s
  connect timeout, retries a failed batch three times in one transaction (so a retry cannot
  duplicate rows) before counting it dropped, and exits only when stopped. The API exports
  `rtml_predlog_written_total`, `rtml_predlog_dropped_total`, `rtml_predlog_queue` and
  `rtml_predlog_writer_heartbeat_timestamp`.
- `/healthz` returns 503 when the writer thread is not alive (same JSON body, plus
  `log_writer_alive`), so the container health check sees a dead writer.
- Shadow scoring survives a bad item: an exception while scoring or logging the challenger is
  caught per item and counted in `rtml_shadow_errors_total`; before, it ended shadow scoring for
  the life of the process and froze `rtml_shadow_backlog`. The backlog gauge is set on every pass.
- Model registry: an MLflow outage no longer removes the champion. `Registry.refresh` and
  `load` clear an alias only when the registry says it does not exist (`RESOURCE_DOES_NOT_EXIST`,
  or the 3.x server's `INVALID_PARAMETER_VALUE` "alias ... not found"); any other error is raised, the refresh
  loop logs it and the loaded models stay in service. Before, every `/score` answered 503 until
  MLflow returned.
- Redis read: the Feast read runs in a small dedicated thread pool instead of blocking the event
  loop, with a 0.5 s socket and connect timeout (`RTML_REDIS_TIMEOUT_S`) and redis-py's retries
  turned off (a hung Redis took 2.7 s to fail with them at a 0.2 s timeout). A Redis error
  answers 503 and counts in `rtml_feature_fetch_errors_total`; a backlog of stalled reads is
  shed with a 503. `get_store` takes `redis_timeout_s`; only the API sets it.
- API input: `amount` must be above zero and finite, and `ts` must carry a time zone; both answer
  422. Validation errors no longer echo the input back (a NaN in it turned the 422 into a 500).
- Compose: every published port is bound to `127.0.0.1`; `api`, `processor` and `monitor` restart
  `unless-stopped`; the monitor has a healthcheck on its metrics port, so `make serve` waits for it.
- Containers no longer run as root. The MLflow image runs as uid 10001 and owns `/mlartifacts`;
  the app containers run as the host user (`RTML_UID:RTML_GID`, exported by the Makefile), so
  what they write to `data/` and `results/` belongs to whoever ran `make`. An `mlartifacts`
  volume created by an earlier version is root-owned: `make down` (which removes volumes) first.
  `make up` creates `data/` and `results/` before any container starts; on Linux, Docker would
  otherwise create the missing bind-mount source as root.
- Alerts: `TargetDown`, `DriftMonitorStale`, `PredictionLogDropping` and `StreamBadRecords`.
  There is still no Alertmanager: alerts show on Prometheus's `/alerts` page only, as the README
  and the rule file now say.
- CI: `promtool check rules` and `promtool check config`; the end-to-end job asserts that
  Prometheus has `rtml_monitor_window` and lists `FeatureDrift` and `DriftMonitorStale`; actions
  are pinned by commit SHA.
- Re-measured on the live stack (two clean runs, `results/live.json` is the second): client p99
  8–10 ms at 25, 50 and 100/s (was 34–257 ms) with the Redis read off the event loop; server p99
  3.4 ms; parity 99.884% (11 of 9,500 rows); drift alert 33.5 s after the first drifted
  transaction. The first run had one 468 ms client p99 at 50/s with the server's own p99 at
  39 ms, on a host with load average 6–7; MEASUREMENTS reports both.
- The MLflow image installs from `docker/mlflow.lock.txt`, a hash-pinned lock of the server and
  all its dependencies compiled from `docker/mlflow.in`, instead of two top-level pins.

Stream, monitor and demo hardening.

- Stream processor: a restart or rebalance now replays the topic from the beginning to rebuild
  window state (commits kept for lag; Feast skips older rows), instead of resuming at the
  committed offset and undercounting every window from then on.
- Stream processor: a malformed message is counted in `rtml_stream_bad_records_total` and
  skipped; `store.push` is retried with bounded backoff, then the processor exits non-zero
  without committing. Rebuilt events count in `rtml_stream_replayed_events_total`.
- Online features: per-entity buffers are kept in event-time order and windows are bounded
  above by the query time, so out-of-order events no longer corrupt windows; the residual
  effect (Feast skips a late event's older row) is documented in ADR 0003. Quiet entities are
  swept periodically, so memory no longer grows with every entity seen.
- Replay: a delivery callback counts failed messages and the return of `producer.flush(30)` is
  checked; `publish_failed` and `publish_unflushed` are in the result.
- Drift monitor: a failed pass is logged and counted (`rtml_monitor_errors_total`) and the loop
  continues; added `rtml_monitor_last_success_timestamp` and `rtml_monitor_pass_seconds`. The
  window is filtered by the champion's version in SQL, the pass waits for 500 rows of that
  version, and labels are aligned with `reindex`, so a transaction sent by hand no longer stops
  the monitor.
- Drift monitor: the model registry is now refreshed in the background, as in the API. The
  monitor used to keep the champion it started with; with the version filter that meant
  watching v1's pre-promotion rows, and the drift alert did not fire in the first full run.
- Demo: the drift watch deadline is derived from the slowest observed monitor pass
  (`max(MONITOR_COMPUTE_S, 2 x peak)`) and `results/live.json` records the peak pass time and
  monitor errors; the demo refuses to start on a stack that has already run one.

- `make demo`: the drift phase no longer gives up a fixed 40 s after the replay. On a host
  where the API's prediction log runs behind the sender it waited for too little and
  recorded `"fired": false`. It now waits until the log holds the replay's own champion rows,
  then watches until the alert fires or the monitor, Prometheus and `for:` stages have had
  time to finish. The drift section of `results/live.json` gains a `watch` block: log
  catch-up seconds, the deadline used, the peak behavioural PSI and the log's dropped count.

## 0.1.0 — 2026-10

First release.

- A reproducible generator of payments for Lumen & Loom, an online homewares retailer
  (a standard e-commerce scenario): 8,000 customers over 90 days, card-testing bursts,
  account takeovers and lone anomalies, legitimate behaviour that overlaps them,
  chargebacks that arrive a median week late (15% never), and a drift switch.
- Window features implemented twice: SQL window functions in DuckDB for the backfill,
  an incremental per-entity state machine for the stream. A parity test holds them equal
  row for row, and `SKEW_BUG=1` plants a defect it must catch.
- Feast 0.66 with a DuckDB/Parquet offline store and a Redis online store, defined in
  code: three streaming feature views fed by push sources, one daily batch view, and
  point-in-time training joins checked against `merge_asof`. A naive latest-snapshot
  join is kept so its cost can be measured.
- LightGBM training on time-based splits with a label-maturity window, a cost-optimal
  threshold, and MLflow 3.17 tracking and registry (Postgres backend) with `champion`
  and `challenger` aliases.
- A FastAPI scoring service that reads Feast online, answers with the champion, scores
  the challenger in shadow on its own thread and logs every score with its features to
  Postgres.
- A stream processor that warm-starts its windows from the event log, consumes Kafka
  4.3.1 (KRaft) and pushes to Feast.
- A drift monitor exporting hour-matched PSI, KS, score PSI, flag-rate z and labelled
  recall to Prometheus, with alert rules.
- A promotion gate on evalproof 0.1.1: paired bootstrap on per-transaction cost, exact
  McNemar on correct-at-threshold, and a 2 ms model latency budget.
- Offline experiments for leakage, label delay, model quality and calibration, skew,
  drift detection and the gate; `make demo` for the live stack. Results in
  MEASUREMENTS.md.
- CI: ruff, mypy strict, pytest, and the whole stack end to end on the runner.
