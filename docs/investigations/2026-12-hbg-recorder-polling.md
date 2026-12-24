# Bounded polling between HBG Graph recordings

Investigated on 2026-12-23 for [issue #3917](https://github.com/hw-native-sys/simpler/issues/3917).
The first CPU replay favored parking on a condition variable. The A5
device test below uses the original workload's compiler settings and
per-rank CPU assignment.

## What was tested

EP8 submitted 87 Graph shells per bind, with 12 distinct bodies to record.
The submitting thread spent about 33 µs handing off recordings and less
than 1 µs waiting at the end. Could a worker take the next job without
another wakeup?

After completing a job, one worker at most polled an atomic flag outside
the pool mutex. On an empty-to-nonempty transition the producer set the
flag if a poller was present. Otherwise it notified a sleeping worker.
The poller took the lock again before checking the queue or sleeping.
Each trial used the same runtime with Config reuse and the same generated
orchestration library built with GCC 12.3 and `-Os`.

Eight processes on an A5 host ran the DSpark EP8 orchestration with
batch size 8 per rank, four speculative positions and 128K context.
Each process had 12 CPU cores. A HostApi test double supplied device
addresses and notification slots. The test covered Host bind only.
Each process synchronized before timing, warmed up for 10 calls and
measured 70. The control ran before and after each sweep. The second
sweep reversed the poll counts.

## Initial CPU replay

Times are mean `host_orch` durations in µs. The slowest rank is the
maximum of eight durations per step, averaged over steps. Tracing enabled
both bind breakdown and Host phase records. With both disabled, two
monotonic timestamps bracketed the same work.

| Poll iterations | Traced mean | Traced slowest rank | Untraced mean | Untraced slowest rank |
| --------------: | ----------: | ------------------: | ------------: | --------------------: |
| 0 | 486.66 | 515.67 | 429.68 | 455.05 |
| 4096 | 493.84 | 527.96 | 422.38 | 447.46 |
| 32768 | 497.81 | 528.44 | 421.92 | 450.26 |
| 131072 | 483.12 | 517.56 | 416.36 | 448.27 |

At the longest poll interval, aggregate user CPU time per untraced
trial rose from 0.695 to 0.815 seconds, including startup and warmup.
The untraced mean fell by 13.32 µs. None of the intervals lowered the
traced slowest-rank mean.

## A5 with per-rank CPU affinity

The frozen EP8 orchestration library was built with `-O3`. With this
setting, local allocation and a 3 ms delay between CPU replays, the effect
of polling depended on placement. Four trials per configuration each
measured 60 iterations across eight processes after 10 warmups. With a
shared 96-CPU mask, polling increased the mean from 412.17 to 422.23 µs.
With disjoint 12-core groups it reduced the mean from 355.00 to 347.56 µs.

We ran four separate eight-device jobs with the same affinity groups,
local allocation, 10 warmups and 10 measured steps. Each ran the same
generated orchestration library, kernels and inputs. We disabled detailed
collection and timed the same Host orchestration interval in both builds.
Each job contributed 80 rank measurements. For all 20 steps, the digests
of nine Host outputs, the accepted counts and the state progression of
all 64 requests matched the reference. The fixture did not supply full
golden outputs for elementwise comparison.

| Order | Poll iterations | Mean µs | Slowest rank µs | CPU ms/step | Steps/s |
| ----: | --------------: | ------: | --------------: | ----------: | ------: |
| 1 | 0 | 391.41 | 425.99 | 101.74 | 101.53 |
| 2 | 131072 | 367.78 | 381.74 | 105.88 | 97.88 |
| 3 | 131072 | 450.83 | 511.74 | 110.50 | 95.85 |
| 4 | 0 | 390.13 | 410.47 | 105.62 | 98.40 |

CPU time sums the controller and its children across the timed window.
With polling, the combined mean increased from 390.77 to 409.30 µs and
the slowest-rank mean from 418.23 to 446.74 µs. The first comparison
improved, but reversing the order reversed the latency result. Throughput
was lower with polling in both comparisons. The jobs ran at different
times on a shared host, so the difference between the two polling runs
cannot be attributed to the poller alone.

We kept the condition variable. Reconsider a bounded poll if repeated
device comparisons under controlled CPU contention reduce the slowest
rank's latency without sacrificing throughput.
