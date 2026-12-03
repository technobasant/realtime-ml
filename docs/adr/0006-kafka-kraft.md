# 6. Apache Kafka in KRaft mode, one broker

Status: accepted · 2026-10

## Context

Transactions travel from the payment flow to the stream processor through a log. The
guarantees this repository measures are about features, not about the log, so one
broker is enough; the question was which.

## Decision

Apache Kafka 4.3.1 (`apache/kafka`), one combined broker and controller, 512 MB heap,
one partition keyed by customer. The same image the streaming-platform repository runs
as a three-node cluster.

## Why not Redpanda

Lighter, and protocol-compatible. It would have been a fine choice here; Kafka won on
consistency with the rest of the portfolio and on licence (Redpanda's core is BSL).

## Consequences

One partition keeps a total order, so the processor applies events in the order they
were produced. That is not always event-time order: the replay produces a transaction
after the API has scored it, so concurrent requests can arrive out of order, and the
online state sorts them (ADR 3 says what is left over).

The processor keeps its window state in memory, so every start, and every rebalance, reads
the topic from the beginning: the state is the 30-day warm start plus the whole topic.
Resuming at the committed offset would leave out everything between the start of the
replay and that offset, and every count would be too low from then on. The group still
commits, because the committed offset is how the demo reads the processor's lag; the
price is that a restart costs a pass over the whole topic. A message that cannot be
parsed is counted (`rtml_stream_bad_records_total`) and skipped. A store that stays down
makes the processor exit non-zero without committing, so the restart policy replays.
Scaling out would need a partition key that keeps every entity's events
together — customer, device and the customer-device pair cannot all share one key —
which is a real design problem left for the roadmap.
