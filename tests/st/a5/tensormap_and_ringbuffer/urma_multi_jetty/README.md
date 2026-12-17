# URMA multi-jetty acceptance

These two-rank A5 TMR and HBG cases create a PER_PEER domain with
`workspace_engines={"urma": UrmaConfig(jetties_per_aiv=J)}`. They compare
`J=1` and `J=2` while retaining the provider's default queue depths.

A workspace submission builds a fresh session. Each request starts at jetty
zero and distributes its chunks of at most 256 MiB across the AIV's queue
group in round-robin order. Reusing a native session preserves its position
in that group across submissions.

The transfer task builds a native PTO session and records its `qpIdxBase`,
actual queue rows, SQ heads, submitted WQE counts and per-queue completion
targets. The `reused_small` case submits five one-chunk PUTs through that
session. Three must use jetty zero and two must use jetty one. In
`two_senders_small`, each sender reuses its own session for four PUTs per
wave, two per jetty. The other cases submit each request through the
workspace. A dependent observer reads the same queues' SQ/CQ tails after
the transfer retires. The test checks the posted and completed counter
deltas for every queue.
PUT cases read the peer's receive region back with a dependent GET. Every
case compares the complete result and a downstream vector consumer's output.
Input values differ between 256 MiB chunks and between logical data slots.

## Cases

| Class | Coverage |
| ----- | -------- |
| `TestUrmaMultiJettyBoundaries` | GET and PUT at 256 MiB minus 32 KiB and exactly 256 MiB on one and two jetties. Daily includes `get_exact_j2`. |
| `TestUrmaMultiJettySmallRequests` | `small_get` and `small_put` restart at jetty zero for every request. `reused_small` checks round-robin progression across requests and a dependent GET readback. |
| `TestUrmaMultiJettySenders` | Two simultaneous SPMD AIV owners with disjoint two-jetty groups |
| `TestUrmaMultiJettyDepth` | Explicit SQ depth request of 1024; actual SQ/CQ capacities are recorded for both jetties |
| `TestUrmaMultiJettyQueueWrap` | Repeated tasks cross the actual SQ/CQ capacity of jetty zero while jetty one stays unused |
| `TestHbgUrmaQueues` | Daily includes the five 32 KiB PUTs in `reused_small`, GETs below and at 256 MiB, one 32 MiB workspace PUT and 64 completion conditions |
| `TestUrmaMultiJettyLargeGets` (skipped) | GET at 256 MiB and 512 MiB each with a 32 KiB tail on one and two jetties |
| `TestUrmaMultiJettyTiming` (skipped) | Single-sender GET at 512 MiB plus 32 KiB, 21 waves per jetty count and queue budget |
| `TestHbgUrmaLargeGets` (skipped) | The HBG `above` GET at 256 MiB plus 32 KiB |

GET and PUT requests over 256 MiB are temporarily skipped pending
[#3085](https://github.com/hw-native-sys/simpler/issues/3085).
The limit applies to each logical request. In
[job 151467753733](https://github.com/hw-native-sys/simpler/actions/runs/49232432644/job/151467753733),
the GET just above 256 MiB completed before the next 32 MiB PUT and readback
case timed out. The cause of that timeout remains open. In the six-case HBG reproducer,
`exact_after_recreate` repeats the 256 MiB GET in a fresh domain in place of
`above`. This keeps `put_32mib` in the fifth domain after four teardowns.
`TestUrmaMultiJettyLargePuts` covers the multi-WQE boundaries, timing and
two senders. `TestHbgUrmaLargePuts` covers two senders and `uneven_put`.
The standalone runner also omits the skipped cases.

The queue-wrap case launches a full AIV cohort and selects the same two
physical senders in each wave by their native queue group. Each sender posts
32 small requests per wave for 1025 waves. The two senders together use at
most 64 completion slots per TMR task without relying on target merging.
Each sender posts 32800 requests, enough to cross the default depth of 32768.
The test checks the actual depths returned by the provider and requires a
measured wrap. Cross-task counters must continue from the last observation
of the same row. This case does not claim hardware wrap coverage for every jetty.
Deterministic C++ tests cover counter wrap, exhausted capacity, delayed queue
completion and partial failures without deliberately poisoning a shared device.

## Running

Compile outside the device allocation and select one case per submission.
This example exercises the HBG round-robin check.

```bash
node=tests/st/a5/host_build_graph/urma_queues/test_urma_queues.py::TestHbgUrmaQueues
.venv/bin/python -m simpler_setup.tools.scene_test_compile "$node" --platform a5 --manual include --require-pto-isa &&
task-submit --device auto --device-num 2 --timeout 1800 --max-time 1800 \
  --run "bash .claude/skills/onboard-arch-precheck/check.sh a5 && \
    PYTEST_ADDOPTS=-s .venv/bin/python -m pytest $node --case reused_small \
    --platform a5 --manual include --device \$TASK_DEVICE --require-pto-isa --pto-session-timeout 1200 -v -s"
```

`PYTEST_ADDOPTS=-s` also exposes queue records from the scheduled pytest children.

Both pytest and the standalone scripts require `--manual only` or
`--manual include` for these regressions. To reproduce the six-domain
sequence, pass the following options in one invocation of
`test_urma_queues.py` on two allocated A5 devices. The cases share one
Worker and run in declaration order. Running the whole class also
selects three additional cases before `put_32mib`.

```text
--manual only --case reused_small --case below --case exact --case exact_after_recreate --case put_32mib --case full_64_conditions
```

The timing cases remain skipped even with `--manual include`. For comparison
of historical runs, check the workload, device order, ISA pin and CANN installation.
The `equal_sq_capacity` cases request SQ depth 2048 for one jetty and 1024
for two jetties, holding the sender group's aggregate SQ capacity constant.
The provider's requested depth and actual hardware entry count can differ.
Compare the reported aggregate SQ capacities across submissions. CQ capacity
is reported separately.

## Evidence and timing interpretation

Each case prints one `URMA_MULTI_JETTY` JSON record containing:

- First-wave per-sender queue rows and real submitted/completed increments.
- Actual SQ/CQ depths, workspace bytes, queue-context row count, and the
  observed sender group's SQ/CQ payload bytes (64 bytes per entry).
- Cross-task reuse observations and queue rows that crossed their capacities.
- Median elapsed time from request submission to the dependent observer's
  start, with the first wave omitted when additional waves exist.

The elapsed interval includes runtime completion observation and dispatch of
the observer. It is not exact NIC latency. `observed_bytes_per_us` uses that
same interval and counts repeated requests within the producer task. The
workspace byte count covers metadata and workspace-owned backing; the sender
SQ/CQ payload count covers only that sender group's send queues. Neither is
total domain/device memory usage: HCCL receive resources and other senders'
queues are additional. Capture device memory before/after domain creation
when comparing total resource cost. Multi-jetty does not imply multi-rail,
and no throughput gain is required for correctness.
