# 3. A transaction is scored with the state after the entity's previous event

Status: accepted · 2026-10

## Context

"Card count in the last hour" is ambiguous until three things are pinned down: whether
the window includes the transaction being scored, when the window is evaluated, and
what happens to an entity that has gone quiet. Get any of them different between
training and serving and the model learns on one feature and is served another.

## Decision

* A stored row is the entity's state **after** an event at time `t`, aggregating its
  events in `[t − W, t]`. The window is closed at `t` online as well: events are kept in
  event-time order, whatever order they arrive in, and an event that arrives late is
  counted with the events before it only, not with the ones that came after it.
* A transaction is scored with the state after the entity's **previous** event. Online
  that is automatic: the payment is authorised before its event reaches the stream.
  Offline the training row asks Feast for features at `t − 1 ms`.
* Windows are not re-expired at read time. A customer whose last purchase was three days
  ago still shows that day's one-hour count. The model is given
  `secs_since_last_cust_txn` to discount stale windows.
* Feature views have `ttl=0`. Feast applies a view's TTL in historical retrieval but its
  Redis store does not enforce it on read, so a TTL would expire features offline that
  are still served online — a skew built into the store. With no TTL both sides return
  the last row whatever its age.
* The daily profile snapshot for day *d* is stamped at midnight and computed from what
  was known before it; a chargeback received during day *d* is visible from *d + 1*.

## Consequences

* Online and offline agree exactly in the replay (100% of rows), and the remaining
  end-to-end disagreement is stream lag, which is measured rather than designed away,
  and the late events described next.
* **A late event leaves a residual the stream cannot undo.** Its own row is computed for
  its own time, and every later row counts it. But Feast's Redis store keeps the row with
  the newest event time and skips an older one, so when an event at 10:00:03 has already
  been written, the late event from 10:00:02 is skipped, and the stored row — computed
  before the late event arrived — does not count it. The served value is one event short
  until that entity's next event, and the point-in-time join, which counts the late event
  in the later row's window, disagrees with what was served. Events can arrive out of
  order in this repository: the replay publishes a transaction after the API has scored
  it, so two requests close in time can reach the topic in either order. The parity
  figures in MEASUREMENTS do not separate this from stream lag.
* Restarting the processor does not change any of this: it rebuilds its state from the
  warm start and the whole topic (ADR 6), and rows it pushes again are skipped by the same
  rule.
* Re-expiring at read time would be more intuitive and would need the same logic in
  the SQL backfill and the API; it is on the roadmap, not in 0.1.0.
