# realtime-ml

[![ci](https://github.com/technobasant/realtime-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/technobasant/realtime-ml/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.12-blue)

**A real-time fraud model whose leakage, skew and label delay are measured, not just
avoided.** Payments for Lumen & Loom, an online homewares retailer (a standard
e-commerce scenario), flow through Kafka into a stream processor that keeps window
features in Feast's online store. A FastAPI
service scores each payment with the champion model and the challenger in shadow and logs
both; a gate promotes the challenger only on a statistically significant, paired
improvement. A monitor watches for drift and Prometheus alerts on it.

Most of the ways a model like this fails happen before it is served: a training join that
reads the future, a backfill that computes a feature differently from the stream, labels
that arrive weeks after the transaction, a monitor that cries wolf every evening. Each of
those is built here on purpose, next to the correct version, and the difference is
measured on reproducible generated data with injected fraud patterns and a drift switch.

## What the runs showed

All figures come from [MEASUREMENTS.md](MEASUREMENTS.md), which has the method, the seeds,
the environment and every table.

| Question | Measured |
|---|---|
| What does a naive training join cost? | It **looks better and is far worse**: validation AUC-PR 0.746 against 0.681 for the point-in-time join, then **0.363 against 0.941** on the following two weeks. 100% of its training rows took customer features from after the transaction |
| What do late chargebacks do? | Training on everything with the labels known on the day ruins the threshold, not the ranking: AUC-PR 0.930, but recall 0.81 and 11.8 points of cost saving lost against training on rows matured 14 days. A week after a day's traffic only 52% of its frauds are known; 11% never will be |
| How good is the model? | On two unseen weeks: AUC-PR 0.941, recall 0.954 at precision 0.668 flagging 1.2% of payments, **82.5% of fraud cost saved** (a hand-written rule: 20.7%). Brier 0.0018 — but **under-confident in its top 1%** (a score of 0.42 is fraud 67% of the time): it learned P(chargeback), not P(fraud) |
| Do the two feature implementations agree? | SQL backfill and stream state machine: **100% of 68,273 rows identical**. A planted defect changed 16.8% of one feature and was caught — and left AUC-PR unchanged, so a model-level check would have passed it |
| Do served features match training? | **99.884% of 9,500 live requests** served exactly the point-in-time features; card-testing rows 96.6%, because a day replayed in seven minutes puts burst attempts closer together than the stream's lag |
| How fast is scoring? | Feature fetch plus model, inside the API: **p50 0.55–0.80 ms, p99 3.4 ms** at 25, 50 and 100 requests/s, 0 errors in 9,500. Seen by the client: **p99 8–10 ms**, down from 34–257 ms once the Redis read left the event loop |
| Does the gate promote the right model? | Offline, 68,016 paired shadow transactions: v2 saves **$0.109 per transaction** (95% CI 0.085–0.137, p < 0.001) and is promoted; a reseeded copy (p = 0.35), an underfit model and an oversized one that only beats the weaker champion are refused. Live: v2 promoted at **$0.137** (0.075–0.210, p < 0.001) and served 4 s later; its reseeded twin refused |
| Does drift monitoring work? | **Not well, and that is the finding.** When fraudsters went quiet (recall −3 to −9 points), feature and score PSI never fired on the real change; flag rate at \|z\| > 4 caught 5/5 in a median 48 h with **17% false alarms**; recall on arrived chargebacks caught 3/5, about 300 h late. Live, a 50% price rise fired the alert 33.5 s after the first drifted payment |

Each failure here changed the design; the [failure log](#failure-log) lists what and where.

## Architecture

```mermaid
flowchart LR
  gen["replayer<br/>(generated payments)"] -->|"1 · POST /score"| api
  gen -->|"2 · publish after the decision"| kafka[["Kafka 4.3.1<br/>transactions"]]

  subgraph serve["serving"]
    api["FastAPI<br/>champion answers"]
    shadow["challenger<br/>in shadow"]
    api --> shadow
  end

  kafka --> proc["stream processor<br/>window state, warm-started<br/>from 30 days of log"]
  proc -->|push| redis[("Feast online<br/>Redis")]
  redis -->|online read| api
  api -->|scores + features| log[("prediction log<br/>Postgres")]
  shadow --> log

  subgraph offline["offline"]
    events[("event log<br/>Parquet")] --> sql["SQL backfill<br/>DuckDB windows"]
    sql --> feast[("Feast offline<br/>Parquet + DuckDB")]
    feast -->|point-in-time join| train["LightGBM<br/>train · threshold"]
    train --> mlflow[("MLflow registry<br/>champion · challenger")]
  end
  feast -->|materialise| redis
  mlflow -->|aliases, polled| api

  log --> mon["drift monitor<br/>hour-matched PSI · flag rate<br/>arrived-label recall"]
  mon --> prom["Prometheus<br/>alert rules"]
  log --> gate["gate<br/>evalproof paired tests<br/>+ latency budget"]
  gate -->|move alias| mlflow
```

## Quick start

Needs Docker with about 8 CPUs and 12 GB, `make`, and [uv](https://docs.astral.sh/uv/)
for the offline experiments.

```bash
make up          # build; Kafka, Redis, Postgres, MLflow, Prometheus; data; online store
make train       # v1 → champion, v2 → challenger, in MLflow
make serve       # API on :8800, stream processor, drift monitor
make demo        # replay, latency, parity, gate + promote, drift alert, refuse: ~12 min
make down        # everything, volumes included

make experiments # the offline measurements, no containers: ~10 min
make check       # ruff, mypy --strict, pytest
```

Score one payment by hand:

```bash
curl -s localhost:8800/score -H 'content-type: application/json' -d '{
  "txn_id": "t_demo", "ts": "2026-09-16T10:00:00+00:00", "customer_id": "c_10",
  "card_id": "k_10_0", "device_id": "d_10_0", "merchant_category": "grocery",
  "amount": 42.5, "country": "US"}'
```

### Ports, health and alerts

Every port is published on `127.0.0.1` only: the API on :8800, MLflow on :5050, Prometheus on
:9095, Redis on :6380, Postgres on :5433 and Kafka on :19092 (the broker advertises
`localhost:19092` to host tools, which the loopback binding still serves). Nothing here has
authentication or real credentials, so nothing is offered to the network; to reach a stack
running on another machine, use an SSH tunnel.

No container runs as root. The app containers run as you (the Makefile exports `RTML_UID` and
`RTML_GID`), so files in `data/` and `results/` stay yours; if you call `docker compose` directly
on Linux, export those two first.

`GET /healthz` returns 200 with the model versions and the prediction log's `log_written`,
`log_dropped`, `log_queue` and `log_writer_alive`. It returns **503** (same body) once the log
writer's thread is no longer running: the API would otherwise go on scoring and silently lose
every log row, and the container health check, which calls it, now sees that. The writer
reconnects to Postgres with a capped backoff for as long as the database is away, retries a failed
batch three times in one transaction and then counts it in `rtml_predlog_dropped_total`.
`/score` answers 503 when Redis is unreachable or slow (a 0.5 s socket timeout, no retries) or
when stalled reads have backed up, 422 for an `amount` that is not above zero or a `ts` without a
time zone.

There is **no Alertmanager**: nothing is paged or mailed. Alerts surface on Prometheus's own page,
http://localhost:9095/alerts, and `severity` is only a label.

| Alert | Fires when | Severity |
|---|---|---|
| `FeatureDrift` | a behavioural feature's PSI against the reference is over 0.2 | warn |
| `FlagRateShift` | the champion's flag rate is more than 8 standard errors from its reference | warn |
| `ScoringLatencyHigh` | p99 scoring latency is over 50 ms | page |
| `StreamLagHigh` | p99 time from event to online store is over 1 s | warn |
| `TargetDown` | the API, processor or monitor has not answered a scrape for 30 s | page |
| `DriftMonitorStale` | the monitor has not finished a pass for 60 s (it is wedged, or Postgres or MLflow is gone) | page |
| `PredictionLogDropping` | the prediction log dropped a row in the last 2 minutes | page |
| `StreamBadRecords` | the processor skipped a message it could not parse in the last 5 minutes | warn |

CI runs `promtool check rules` and `promtool check config` on these files, and the end-to-end job
asks Prometheus for `rtml_monitor_window` and for the loaded rules after the smoke run.

## Decisions

| Decision | Why | ADR |
|---|---|---|
| Feast: DuckDB over Parquet offline, Redis online, applied from code | Real PIT joins and materialisation, light enough for one VM; each environment registers its own paths | [1](docs/adr/0001-feast-duckdb-redis.md) |
| Every window feature written twice — SQL and stream — with a parity test | One shared function hides skew instead of testing for it | [2](docs/adr/0002-two-implementations-of-each-feature.md) |
| Score with the state after the previous event; `ttl=0` | The same "as of" online and offline; Feast applies a view's TTL offline but not on Redis reads | [3](docs/adr/0003-window-semantics.md) |
| Train on rows at least 14 days old, with the labels known on the day | Immature labels ruin the threshold; waiting 30 days throws away half the data for nothing | [4](docs/adr/0004-label-maturity.md) |
| Promote only on a significant paired improvement within 2 ms p99 | Shadow traffic is paired; "the higher number wins" promotes noise | [5](docs/adr/0005-promotion-gate.md) |
| Kafka 4.3.1 in KRaft mode, one broker | The log's guarantees are not what is under test here | [6](docs/adr/0006-kafka-kraft.md) |
| Drift: fixed reference, count window, hour-matched PSI, calendar features excluded | The textbook recipe fired on calendars and evenings, not on drift | [7](docs/adr/0007-drift-monitoring.md) |

## Failure log

What went wrong while building this, and what changed because of it.

* **The first generator was too easy.** Fraud never overlapped legitimate behaviour, and
  v2 scored AUC-PR 1.0. Legitimate customers now buy big-ticket items, switch devices and
  travel; fraudsters rotate devices and use the victim's own.
* **Ties at the same timestamp.** Clipping purchase times to the day put thousands of
  purchases at 23:59:56. A SQL `RANGE` window counts ties together and a stream counts them
  in arrival order, so 0.06% of rows disagreed. Timestamps are now unique to the
  microsecond, and the gap is documented (ADR 2).
* **Fraud volume did not scale with customers**, so the small test datasets were 3% fraud.
* **The latency tail was the thread pool.** First live run: 4 ms median, 85 ms p99 at 25
  requests/s. Overlapping requests fought over the GIL, building a one-row DataFrame cost
  more than the model, and LightGBM used four OpenMP threads per prediction. The endpoint
  is now async and inline, request features are built from a dict (a test holds them equal
  to the training transform on every row), prediction uses one thread, and the challenger
  runs on its own thread.
* **The gate refused the better model for the wrong reason.** Its latency check read the
  shadow log, where v2's p99 was 3.9 ms for a 0.16 ms median — contention in the API
  process, not the model; the champion's own p99 on the same server was 2.5 ms. The gate
  now benchmarks the challenger on the serving path. A few hundred calls then proved too
  noisy (2.8 ms p99 for a 0.04 ms model), so it times 3,000 with the collector paused.
* **The load generator was in the measurement.** Publishing to Kafka from the replay's
  event loop put up to a second into client-side latency (p99 826 ms against 57 ms without
  it) while the server's timings stayed flat. The producer now has its own thread.
* **The rest of the client tail was the Redis read.** With the producer moved, the client
  p99 was still 34–257 ms against a server p99 of 4 ms. The Feast read ran on the API's
  event loop, so a request queued behind another's read, and the server's timer starts
  after that wait. The read now runs in its own small thread pool with a 0.5 s timeout:
  client p99 8–10 ms at every rate.
* **The drift alert fired before the drift, twice.** A 3,000-transaction window is seven
  hours of traffic, and hour-of-day PSI against the whole-day reference was 5.1. Excluding
  hour of day moved the false alarm to time since the last purchase (PSI 0.71), which has a
  daily cycle too. PSI is now computed against the reference re-weighted to the window's
  hours, which removes the cycle from every feature at once.
* **MLflow 3.17's server wants psycopg 3** for a `postgresql://` URL; the image installs it.

## Limits

* **Generated data.** The absolute scores describe the generator. The comparisons —
  naive against PIT, mature against immature labels, one monitor against another — are the
  findings; the 0.94 is not.
* **One host.** Every container shares one VM, so the latency figures contain no network
  hops, and the load generator competes with the system for CPU.
* **Two live runs on a busy host.** The latency figures come from two runs with a load
  average of 6–7 on the VM. One was clean; in the other, the 50/s step had a client p99 of
  468 ms, and the server's own p99 rose to 39 ms with it, so the stall was CPU on the host,
  not the path between the timers. A tail figure for a production SLO needs more runs on
  a quiet, dedicated host.
* **End-to-end parity is measured at replay speed.** Seven minutes per day puts a
  card-testing burst's attempts closer together than the stream's lag; at real speed far
  fewer rows would disagree, and that has not been measured.
* **The drift monitors do not catch a tactics change both quickly and quietly** (above).
* **No window is re-expired at read time**; the model is told how stale it is instead
  (ADR 3).
* **One Kafka partition.** Scaling the processor out needs a partitioning scheme that keeps
  customer, device and customer-device state together; it does not exist yet.
* **The latency rule is exercised by unit tests only**: no challenger here breached 2 ms on
  the serving path.
* **No authentication on the API**, and the prediction log stores raw features.

## Roadmap

* Re-expire windows at read time, in the SQL backfill and the API alike, and measure what
  it changes.
* Monitor the flagged slice rather than the whole population, and recalibrate on matured
  labels.
* Partition by customer, with device state in a second keyed stream; then several
  processor instances.
* Find the remaining client-side stalls; measure parity at real speed.
* A Grafana board over the Prometheus metrics.

## Use this in your system

### The problem

Most of the ways a model like this fails happen before it is served: a training join that reads the future, a backfill that computes a feature differently from the stream, labels that arrive weeks after the transaction, a monitor that cries wolf every evening.

### What to copy

| File | What it does | What to change for your system |
|---|---|---|
| [`src/rtml/features/defs.py`](src/rtml/features/defs.py) | The feature contract: names, windows, semantics, and the one request-time transform both paths share | Entities, feature names and window lengths |
| [`src/rtml/features/batch.py`](src/rtml/features/batch.py) | The backfill as SQL window functions (`RANGE BETWEEN ... PRECEDING AND CURRENT ROW`) | Table and column names; keep it in your warehouse's dialect |
| [`src/rtml/features/online.py`](src/rtml/features/online.py) | The stream side: a per-entity event buffer updated one event at a time | Entity keys and buffer lengths |
| [`tests/test_features.py`](tests/test_features.py) | `test_stream_matches_sql` (every row), `test_parity_check_catches_the_planted_bug` (the check can fail), `test_serving_row_equals_training_matrix` | Point the fixtures at your own event log and your own two implementations |
| [`src/rtml/dataset.py`](src/rtml/dataset.py) | `pit_join` and `labels_as_of`: the point-in-time join and the labels known on a given day | The label source and the as-of date. It needs [`src/rtml/store.py`](src/rtml/store.py) and a Feast repo defining `FEATURE_REFS` (here `store.py` is that repo, defined in code). It also imports [`src/rtml/generate.py`](src/rtml/generate.py) (`GenConfig`, `write`), [`src/rtml/features/naive.py`](src/rtml/features/naive.py) (`naive_join`), [`src/rtml/features/batch.py`](src/rtml/features/batch.py), which needs [`defs.py`](src/rtml/features/defs.py) above, and [`src/rtml/config.py`](src/rtml/config.py) (`DATA`, set by `RTML_DATA`): copy them with it, or replace the generator and the Feast repo with your own. Keep the `rtml` package layout, and install `feast[redis,duckdb]` (`store.py` loads its Redis and DuckDB config classes), `pandas` and `numpy` |
| [`src/rtml/metrics.py`](src/rtml/metrics.py) | `case_cost` and `best_threshold`: the threshold chosen on a stated cost | `REVIEW_COST`, which lives in [`src/rtml/config.py`](src/rtml/config.py) (line 22) and is set by the `RTML_REVIEW_COST` environment variable (default 5.0), and the cost of a miss |
| [`src/rtml/gate.py`](src/rtml/gate.py) | Paired comparison with evalproof, a latency benchmark on the serving path, and the promote rule | The cost per decision, the latency budget, the label delay |
| [`src/rtml/monitor/drift.py`](src/rtml/monitor/drift.py) | PSI against a fixed reference re-weighted to the window's hours, KS, flag-rate z | `TRENDING` and `SEASONAL`: the features that move with the calendar in your data |
| [`ops/prometheus/alerts.yml`](ops/prometheus/alerts.yml) | `FeatureDrift`, `FlagRateShift`, `ScoringLatencyHigh` and `StreamLagHigh` rules, and the ones that watch the pipeline itself (`TargetDown`, `DriftMonitorStale`, `PredictionLogDropping`, `StreamBadRecords`), with the reason for each threshold in a comment | Metric names and thresholds |
| [`docs/adr/0002-two-implementations-of-each-feature.md`](docs/adr/0002-two-implementations-of-each-feature.md), [`0004`](docs/adr/0004-label-maturity.md), [`0005`](docs/adr/0005-promotion-gate.md), [`0007`](docs/adr/0007-drift-monitoring.md) | The decision records behind the files above, with context and consequences | Replace the context with yours; keep the structure |

### Decisions to carry over

* **Join features as of the transaction, not as of today.** The naive join reported validation AUC-PR 0.746 against 0.681 for the point-in-time join, then delivered 0.363 against 0.941 on the future weeks. Measured in [MEASUREMENTS.md, Leakage](MEASUREMENTS.md#leakage).
* **Write each window feature twice and compare the features, not the scores.** SQL against stream: 68,273 rows, 100.000% identical. The planted defect gave 83.156% identical, in `dev_distinct_cards_1h` only (16.84% of rows), and the future AUC-PR when served stayed 0.938. Measured in [MEASUREMENTS.md, Skew](MEASUREMENTS.md#skew), decision in [ADR 2](docs/adr/0002-two-implementations-of-each-feature.md).
* **Train on rows old enough for their labels to have arrived.** Training on everything known on the day cost "recall 0.81 and 11.8 points of cost saving lost against the default"; "Waiting 30 days instead of 14 throws away 55% of the rows for no gain." Measured in [MEASUREMENTS.md, Label delay](MEASUREMENTS.md#label-delay), decision in [ADR 4](docs/adr/0004-label-maturity.md).
* **Promote only on a significant paired improvement.** v2 against v1: a saving of $0.109 (0.085 to 0.137), bootstrap p < 0.001, promoted; v1 retrained with another seed: $0.004 (−0.003 to 0.011), p 0.346, refused. Measured in [MEASUREMENTS.md, The promotion gate](MEASUREMENTS.md#the-promotion-gate), decision in [ADR 5](docs/adr/0005-promotion-gate.md).
* **Compare drift against the reference re-weighted to the window's hours.** Against the whole-day reference, hour-of-day PSI was 5.1 on a 3,000-transaction window and the alert fired before a drifted transaction was sent; z > 4 on the flag rate "fired on 17% of drift-free windows". Decision and reasons in [ADR 7](docs/adr/0007-drift-monitoring.md), runs in [MEASUREMENTS.md, Drift](MEASUREMENTS.md#drift).

### What this does not cover

The limits are in [Limits](#limits) above. The ones that matter when you lift the pattern: the data is generated, so the comparisons are the findings and "the 0.94 is not"; one Kafka partition, with no partitioning scheme yet for scaling the processor; the latency rule is exercised by unit tests only; the API has no authentication and the prediction log stores raw features; and none of the label-free drift monitors caught the tactics change both quickly and quietly ([ADR 7](docs/adr/0007-drift-monitoring.md)).

## Repository layout

```
src/rtml/
  generate.py          generated payments (fixed seed), fraud patterns, late labels, drift switch
  features/            defs.py (contract + request transform), batch.py (SQL),
                       online.py (stream state), naive.py (the leaky join)
  store.py             the Feast repository, in code
  dataset.py           build, PIT join, naive join, labels as of a date
  train.py             LightGBM, threshold, MLflow registry
  gate.py              paired comparison with evalproof, latency benchmark
  serve/               app.py (API), models.py, predlog.py, replay.py, live.py, bootstrap.py
  stream/processor.py  Kafka → window state → Feast push
  monitor/             drift.py (PSI, KS, flag-rate z), service.py (Prometheus exporter)
  experiments/         offline.py, drift_eval.py
  demo.py              the live run behind `make demo`
docs/adr/              seven decisions
ops/                   Prometheus config and alert rules, Postgres init
results/               the JSON every number in MEASUREMENTS.md comes from
```

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
