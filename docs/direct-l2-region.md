# Cross-host L3 to L2 Regions over Direct MPI

An L3 orchestrator on host A can drive a running L2 chip task on host B.
For example, B already holds input tensors for three steps. A selects each
tensor by name, writes a small step header, publishes a ready counter and
waits for the chip to finish. B keeps the full results. A can read a sample
when it needs one.

## Choose where the bytes live

| Argument to the payload API | Write into the Region | Read out of the Region |
| --------------------------- | --------------------- | ---------------------- |
| A contiguous buffer on A | MPI carries bytes to B, then B copies to HBM | B copies from HBM, then MPI returns bytes to A |
| A reference from `region.host_buffer(name)` | B copies its own buffer to HBM | B copies HBM into its own writable buffer |

The argument selects the path on every call. Headers, samples and counters
can share the existing MPI job with descriptor-only transfers. Applications
that already distribute tensors can use their own distribution mechanism
and publish the resulting storage on B. The framework requires no new socket,
listener, data-service thread or transport configuration.

```text
A / L3 orchestrator       B / L2 command loop           B / NPU
     | OPEN -------------------->| allocate payload + counters |
     |<------- GM bases ---------|                             |
     | LOOKUP("input") --------->| find pinned view            |
     |<------- scoped ref -------|                             |
     | submit task ------------->| start once ---------------->|
     | UPLOAD(ref, range) ------>| local H2D ----------------->|
     |<------- copy done --------|                             |
     | WRITE(step header) ------>| local H2D ----------------->|
     | NOTIFY(ready, step) ----->| publish ------------------->| compute
     | TEST(done, step) -------->| sample <--------------------| signal
     |<------- observed ---------|                             |
     | DOWNLOAD(ref, range) ---->| local D2H <-----------------|
     |<------- copy done --------|                             |
     | repeat, then send STOP -->| drain the task ------------>|
     | CLOSE ------------------->| release storage             |
```

## Use the two ends

On B, run the registration code in the L2 process before its command loop
starts. This can be part of application rank setup or a static topology's
startup hook, using `ctx.inner_worker`. Use storage local to that process.

```python
source = bytearray(b"abcd")
destination = bytearray(4)
worker.register_region_host_buffer("input", source)
worker.register_region_host_buffer("output", destination, writable=True)
```

The application owns both objects. The executor holds a contiguous byte view
until shutdown. Before the command loop starts, the Worker owns the views.
Initialization rollback or closing an unstarted Worker drops them. After
handoff, the executor retains the views if Region release is unconfirmed.
Names are unique within this executor and contain 1 to 128
UTF-8 bytes without NUL. Publishing allows upload. Download requires explicit
write permission and writable storage. Use ordinary byte or numeric arrays.
A read-only input may require a temporary copy on B. The application must
finish producing input before upload and may consume output after download
completes. Use different buffers for overlapping steps or coordinate reuse
with the application. A reference provides no lock against local writers.

On A, the following fragment assumes a task that reads four bytes at offset 0,
writes four at offset 4, then sets the completion counter. Both offsets are
relative to the Region payload. Counter offsets refer to a separate area.

```python
region = orch.create_worker_chip_region(worker_id=0, payload_bytes=8, counter_bytes=128)
src = region.host_buffer("input")
dst = region.host_buffer("output")
ready, done = region.counter(0), region.counter(64)
args = TaskArgs()
for value in region.descriptor_scalars():
    args.add_scalar(value)
orch.submit_next_level(chip, args, cfg, worker=0)

region.payload_write(0, src)
ready.notify(1, NotifyOp.Set)
done.wait(1, WaitCmp.GE, timeout=10)
region.payload_read(4, dst)
sample = bytearray(1)
region.payload_read(4, sample)
region.free()
```

A named transfer starts at byte zero of the published buffer. The optional
`nbytes` selects a prefix and defaults to the entire view. Publish a slice
on B for a different start. The Host virtual address stays on B. The
[existing six scalars](l3-l2-orch-comm.md#2-region-descriptor) include
device addresses for the task on B. Never dereference these addresses on A.

## Protocol and lifecycle

- Use matching builds in a trusted Direct MPI job. Only an immediate
  cross-host L3 to L2 primitive uses this route. The same-node import path,
  forwarded mappings and SPSC queue planning are unchanged. A controller
  without application code on B can still use inline bytes and counters.
- Allocation uses the existing Region registry and transaction sequence.
  The L2 associates the session nonce and transaction with one pair of
  disjoint allocations. A named reference has a separate, borrowed lifetime
  from an owned remote device allocation. It cannot free an application
  buffer. The client checks Region identity and bounds. L2 checks the live
  transaction, buffer ID, generation, access and both byte ranges.
- The hub serializes one outstanding exchange per route and rejects a
  concurrent request. The scheduler owns MPI progress. Request and reply
  use the existing command tags, with distinct frame types 18 and 19.
  Source, worker, session, sequence and flags are checked before a Region
  reply can wake its caller. Task completions retain their own queue.
  A thread without an orchestration or control context cannot issue a
  payload or counter operation. This refusal leaves the Region usable.
  If the Host or shared-memory budget cannot be determined, MPI task
  staging admits only the active task.
- The little-endian body starts with a one-byte operation, eight-byte
  registry nonce and 64-bit transaction. A named copy adds five 64-bit fields
  for buffer ID, generation, Host offset, payload offset and size. This is
  57 bytes before the SLR3 header. Inline calls split data into at most
  1 MiB per request or reply. Each chunk is synchronous. An interrupted
  multi-chunk transfer may have changed a prefix. Publish ready only after
  the full call succeeds.
- L2 services requests while idle and between bounded task waits. Allocation
  and release require an idle task. A synchronous ACL copy occupies the
  command loop until that copy completes. Counters use owner-side Host access
  when available and ACL copies otherwise. Use a single writer per counter.
  A wait on A repeats short tests. Its comparison deadline is checked between
  samples, and each in-flight exchange has the MPI session timeout.
- A Region exchange failure identifies the worker, operation and allocation
  (session nonce and transaction) independently of the diagnostic text.
  If a single L2 enters release-only drain, its completion identifies the
  route for that run. All Direct Regions on that route become unusable.
  If several routes drain, the Worker blocks new work without attributing
  the first error to a specific route.
- A comparison timeout is retryable. A missing exchange reply or invalid
  correlation fails the transport. Never replay an uncertain notification.
  After task failure the draining endpoint accepts release only after
  confirmed retirement of staged work. Send the task's own stop signal
  before freeing a persistent Region. A confirmed cleanup failure allows
  the registry to sweep outstanding allocations. The native ledger only
  retries safe steps. An unconfirmed reply blocks replay and leaves cleanup
  debt visible.

## Run the two-host example

Use the [stream example](../examples/workers/l3/worker_chip_orch_comm_stream/mpi_region.py)
from its directory with a matching runtime, compiler and MPI installation.
Install `mpi4py>=3.1` and `pytest>=6.0` on both hosts. Both ranks and
`--prepare` import the stream test module for its kernel builder and layout.
Prepare the binary on rank 0 before reserving the device. Arrange one rank
per host with the same source tree and working directory. Set `TASK_DEVICE`
on rank 1 to the device assigned by the job scheduler. Supply the actual
deployment addresses in rank order. For A5, replace `a2a3` with `a5`.

```bash
python mpi_region.py --platform a2a3 --prepare
mpiexec -n 2 -hosts "$HOST_A,$HOST_B" python mpi_region.py \
    --platform a2a3 --host "$HOST_A" --chip-host "$HOST_B" --output result.json
```

The example uses the internal rank bootstrap for an explicit two-rank job.
It rejects two ranks on the same host. One chip run processes three rounds
of 16,384 float32 values. B verifies every output and A checks a sample for
each step. Rank 0 writes the result only after both ranks reach the barrier.
This is a functional test. It does not measure throughput or model latency.
