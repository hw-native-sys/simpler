# Prefetching all arguments in a staged A5 MIX window

Investigated on 2026-12-25 for [#3934](https://github.com/hw-native-sys/simpler/issues/3934).
Prefetching every staged call after START recovered part of the cost. We
dropped this approach because the 12-call chain still had a longer graph
span than the 13-call chain in all 102 pairs on each revision. On
`650a0773c`, its device wall time was longer in only 29 of those pairs.

## What was tested

The issue reproducer runs a chain of 32-block MIX tasks with synchronized
starts. Each task depends on its predecessor. Each trial used the same
Ascend 950DT and CANN 9.3.0-beta.1, with 12 warmup pairs and 102 measured
pairs alternating the order of the two lengths. Each run checked all 96
lanes' endpoint tags and ordering. The two lengths retained 11 and 12
completion barriers respectively.

In a separate diagnostic build, each lane recorded its selected path at
retirement. On `650a0773c`, all 96 lanes staged the cached 12-call chain
and none staged 13 calls. On `e7bb3cfde`, the same cached graphs used the
RTS packet path on all 96 lanes. For the GM comparison on that revision,
we disabled packet Calendar selection in the test build and moved the
reproducer's cache key to `rt_set_outer_calendar_hash(n)` in orchestration.
The ordinary control bypassed only `percounter_stage_launch_window`.

## Results

Medians in µs. The graph span runs from the first task's earliest timestamp
to the last task's latest timestamp. Device wall time uses the AICPU
`chip.run.runner_run.device_wall` interval, which includes preparation
outside those timestamps.

| GM Calendar | Binding | Graph 12 | Graph 13 | Device 12 | Device 13 |
| ----------- | ------- | -------: | -------: | --------: | --------: |
| `650a0773c` | Staged | 12.661 | 6.926 | 29.340 | 25.975 |
| | Staged with full prefetch | 7.709 | 6.715 | 24.358 | 25.179 |
| | Full prefetch and AIV arrival at the preceding exit | 7.887 | 6.623 | 24.408 | 25.560 |
| | Ordinary | 5.115 | 6.476 | 24.758 | 25.527 |
| `e7bb3cfde` | Staged | 20.792 | 9.788 | 38.119 | 29.073 |
| | Staged with full prefetch | 14.454 | 9.854 | 32.227 | 29.537 |
| | Full prefetch and AIV arrival at the preceding exit | 14.495 | 9.888 | 31.702 | 29.143 |
| | Ordinary | 7.288 | 9.868 | 27.829 | 29.720 |

## Decision

The prototype saved each dispatch's prefetch word during binding and
prefetched the whole window after START. Reading argument lines before
START can fetch stale data, as described in [#3688](https://github.com/hw-native-sys/simpler/pull/3688).
Moving eligible AIV arrivals to the preceding output fence gave no further
graph improvement. The measurements isolate the cost to the staged path
but leave the remaining cost within that path unexplained.

Ordinary binding eliminated the graph span inversion in both trials and improved
device wall time relative to the original staged path. Revisit staging
if a design can overlap argument preparation with binding while respecting
START and matching ordinary binding on both measurements.
