# Full-chip ready MIX handoff on A2/A3

2026-12-22. Keep the shared dequeue helper and the one-successor limit.

## Question

The first ready, full-chip, full-lane MIX spans multiple scheduler owners.
It stays queued until the owners commit the resource offer. The last publisher
can dequeue one eligible successor while the gate is closed. Both sites call
`pop_reserved_mix`. Can a cheaper handoff reduce latency without slowing
ordinary MIX dispatch or attention workloads?

## Experiment

Use the local deferred-dequeue candidate on top of
[PR #3172](https://github.com/hw-native-sys/simpler/pull/3172) at `acb742af9` as
the control. Compare each variant with that control on the same A3 device for
each workload. Keep the host, binding, AICore image and workload fixed. Use
three scheduler owners and 24 clusters. Each process runs ten warmups followed
by 100 to 200 measured calls. Reverse process order across runs.

The columns below show the change in mean Level-0 Effective time in
microseconds. Negative values are faster. Each 16-task graph writes disjoint
results with all three lanes active. Only the first graph requests sync start.

| Change from the control | 16 sync MIX24 | 16 ordinary MIX24 | Batch PA |
| ----------------------- | ------------: | ----------------: | -------: |
| Call the batch pop function directly on handoff | -2.11 | +2.34 | +8.48 |
| Align the wave service entry to 64 bytes | -0.18 | +0.37 | Unmeasured |
| Leave the successor queued until it commits | -0.41 | +1.10 | Unmeasured |
| Advance the exclusive consumer cursor without a CAS | -0.96 | +1.57 | +31.67 |
| Direct call and 64-byte scheduler loop alignment | +0.93 | +1.75 | +38.93 |

The direct call won all four sync runs. It also increased ordinary MIX latency
in both orders. A second comparison confirmed both directions at -2.22 and
+1.60 microseconds. The ordinary dispatch instruction sequence stayed the same
but code addresses changed. The alignment experiment moved other functions
too. These results do not isolate the cost of a single function call.

## Decision

Preserve the first cohort's reservation until commit. A handoff requires
all owners to finish publishing, a published full-lane successor, and no
competing work in the sync AIC, sync AIV, early sync or dependency-only
queues. The successor obtains fresh slots and reopens the gate after publication.

Reconsider if a real workload frequently hands off full-chip successors and
the improvement survives an ordinary MIX and application-level comparison.
Include a control with the same generated code layout when attributing a gain to
the call sequence.
