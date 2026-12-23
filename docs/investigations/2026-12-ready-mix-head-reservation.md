# Reserving a published ready MIX queue cell on A2/A3

2026-12-22. The cell reservation prototype is dropped.

## Question

Can owners avoid a global gate on small ready sync-start tasks by briefly
reserving the queue head? Mixed workloads need both local placements and
whole-cohort placement across scheduler owners.

## What was tried

Compare two prototypes on [PR #3172](https://github.com/hw-native-sys/simpler/pull/3172)
at `acb742af9`. One acquires the shared request gate before dequeue. The other
takes a published MIX cell by changing its sequence, keeps the dequeue position
fixed, and either restores the cell or advances the cursor after acquiring local
resources or the shared gate. Both allow one handoff after a full-chip publication.

Submit 16 independent MIX tasks with a manual scope, disjoint outputs and all three
lanes active per cluster. Use 24 clusters and three scheduler owners. Keep the host,
binding and AICore images fixed. On the A3, reverse the three-arm order across
two rounds of 100 measured calls after ten warmups per process. Check outputs
outside the timing window. Each workload uses one device.

## Result

L0 Effective is the window from the first orchestration or scheduler start to
the last end. Times are in microseconds.

| Blocks per task | PR mean | Gate before dequeue | Cell reservation |
| --------------- | ------: | ------------------: | ---------------: |
| 4 | 32.074 | 32.964 | 32.903 |
| 8 | 59.205 | 58.560 | 58.317 |
| 24 | 189.515 | 186.402 | 188.028 |

## Decision and reconsideration

A separate A3 control kept the original first pop with a bitmap for cluster
selection and handed off one full-chip successor after publication. In two
reversed groups of 100 calls per variant, the 16-task MIX24 mean was
192.453 µs versus 192.464 µs for the PR. Combining handoff with selection
before dequeue reached 187.125 µs, but P95 rose from 196.600 to 205.940 µs
in that batch. Handoff alone did not recover the mean gain.

At four blocks, the cell version still raised P95 from 32.920 to 36.380.
At 24 blocks it lost 1.626 microseconds against the gate variant. Its small
eight-block improvement did not justify a second state transition protocol
for the queue cell. Revisit if a workload frequently leaves an entire
cohort runnable on a peer while the first consumer has too few slots.
Measure both the probability of that event and its effect on the final
publication before changing the shared queue.
