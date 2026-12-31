# Query-only Program completion with ordinary RTS arguments

**Date**: 2026-12-30
**Verdict**: query-only retirement and zero-timeout Event synchronization rejected

## Question

Can an owned Program keep ordinary RTS Host argument delivery and only query
its original completion Events, removing both the second Stream synchronization
and per-run success-record transfers?

## What was tried

The A5 comparison used main `18431ce77`, two cards, B8 per card, 128K context,
two alternating slots, online Calendar PGO, fresh orchestration each round and
DFX disabled. Ordinary and resident L3 each ran ABBA. Each process warmed ten
rounds and contributed nine steady observations; the final drain was separate.
All eight runs passed the same numerical reference. The candidate removed the
4-byte status clear, 272-byte success readback and private launch-packet upload,
and used recorded-status queries without SDK Event synchronization.

## Result

Deleting the transfers did not eliminate the alternating launch stall.
The slower physical slot spent a median 7.3–7.5 ms in RTS launch, while main
took about 60–65 microseconds on either slot. Both-card early submission fell
from 18/18 to 10/18 observations in each L3 mode.

| Metric, microseconds | Ordinary main / query-only | Resident main / query-only |
| -------------------- | -------------------------: | -------------------------: |
| Complete Host feedback P95 | 107.92 / 644.22 | 80.13 / 1153.42 |
| Same-card Device gap P95 | 85.34 / 666.57 | 84.74 / 739.23 |

A diagnostic candidate synchronized the same Event after its query reported
COMPLETE. In one ordinary L3 run, the slow-slot RTS median became 63.615
microseconds and both-card early submission was 9/9. This identifies a useful SDK
retirement operation; it does not prove the exact internal SDK lock or allocator
responsible.

A subsequent full ABBA with ready-Event synchronization passed all eight
numerical checks and restored both-card early submission to 18/18 in each mode.
Resident Device-gap P95 was 85.98 microseconds on main and 85.82 on the candidate.
However, resident Host feedback still regressed: mean 78.35 to 88.64 microseconds,
P95 83.45 to 104.10. Thus removing the millisecond stall alone did not meet the
performance requirement. Ordinary main also varied between its two passes;
pooled ordinary results could not establish unchanged Host latency.

Separate A3 and A5 SDK checks recorded A before a Notify wait and B after it on
one Stream. They verified A COMPLETE and B NOT_READY. Synchronizing A with the
6,000 ms budget returned successfully in 27 and 19 microseconds respectively,
before the Notify was released. Thus this operation did not wait for the later
successor on the tested SDKs. Both tests checked cleanup and Reset results.

Using `aclrtSynchronizeEventWithTimeout(event, 0)` was also tested. The installed
CANN 9.3 packages returned 107000 for both pending and complete Events. Zero is
not a usable nonblocking-retirement timeout on these installations and must not
be translated into a successful observation or a pending result.

## Why not

A recorded-status query alone did not provide the SDK progress needed to retain
main's launch latency in this workload. Private launch packets would introduce
another upload mechanism. The measured remedy instead used the original Event
boundary and ordinary RTS arguments. Its remaining Host overhead requires a
separate comparison; SDK-resource retirement is not free merely because the
Device record is already complete.

CANN's 8.2 troubleshooting guide distinguishes a completed Device record from
Host-side processing. Its asynchronous-copy example warns against freeing pinned
Host storage after Query alone, before Event destruction. The documented remedies
are Stream synchronization or destroying the Event before freeing the storage.
This is background for the ownership distinction, not a specification of every
EventSync operation in the tested 9.3 installations.

These experiments do not establish complete coverage of non-aborting internal
errors. Actual AICPU nonzero returns in the associated fault tests caused Context
abort, including a separately tested positive return of 1. Failures that never
reach an ABI return or an SDK observation remain outside the zero-status-transfer
contract.

## When to reconsider

Reconsider query-only retirement if an SDK provides and documents an equivalent
nonblocking task-resource retirement operation, or a paired workload comparison
shows the original query path no longer stalls. Requalify the actual installed
SDK; header wording about a zero timeout is insufficient.

## References

- [Program completion and recovery PR](https://github.com/hw-native-sys/simpler/pull/4115).
- [Completion and SDK error contract](../design/run-completion-fence.md#sdk-error-observation).
- [CANN 8.2 asynchronous-copy/query lifetime example](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha001/maintenref/troubleshooting/troubleshooting_0120.html).
