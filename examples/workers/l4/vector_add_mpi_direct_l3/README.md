# L4 direct MPI L3 vector add

[The application](main.py) creates one L4 Worker on the first machine.
[The shared placement helper](../two_host.py) declares one L3 on each host
and one L2 per selected card. `Worker.init()` launches their Direct MPI
ranks and joins the application as rank 0.

```text
L4 (machine A, rank 0)
|-- L3 (machine A) -> L2 per local card
`-- L3 (machine B) -> L2 per remote card
```

L4 registers one chip program for all L2 workers and one Python orchestration
for all L3 workers with `kind="orch", level=3`. Each task passes the program
with `args.add_handle(chip_handle)`. The receiving L3 reads `args.handle(0)`
and submits it to its first L2. The task carries the L2 worker ID separately
from the program and tensor arguments.

L4 calls `remote_malloc()` on each L3 to allocate two inputs and one output
in the L3 process. It fills the buffers with `remote_copy_to()` and passes
`RemoteTensorRef` views to the owning L3. L4 checks both results with `remote_copy_from()` and calls
`remote_free()` for every allocation, including on failure.

The run also creates a communication domain across the selected devices.
The vector data stays in [L3-owned Host buffers](../../../../docs/direct-mpi/buffers.md#resident-remote-buffers).

## Prerequisites

- Use Linux and the same MPICH build on both machines. The Simpler extension
  and `mpi4py` must link to the same MPI library. Activate the environment
  that provides `mpirun` before starting the application.
- The Worker uses one command line on both machines. Pass an absolute path
  to `--python` that exists on both. Each machine's wrapper loads CANN,
  enters its local checkout, and starts Python from that checkout's venv.

```bash
cat > /tmp/simpler-mpi-python <<'EOF'
#!/usr/bin/env bash
source /usr/local/Ascend/cann/set_env.sh
cd /path/to/this/machines/simpler
exec /path/to/this/machines/simpler/.venv/bin/python "$@"
EOF
chmod +x /tmp/simpler-mpi-python
```

## Run on the L4 parent

`192.0.2.10` / `192.0.2.20` are documentation placeholders. Hosts must be
numeric IPv4 addresses. Run on the local host.

```bash
source .venv/bin/activate
python -m examples.workers.l4.vector_add_mpi_direct_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --python /tmp/simpler-mpi-python \
  --local-devices 0,1 --remote-devices 0,1
```

A successful run prints `vector_add_mpi_direct_l3 passed` after the Worker
closes. The Network1 test also checks the job, session, role, worker ID,
shutdown observation and final cleanup result of every L4, L3 and L2 rank.
A missing final report fails the test even if the computation succeeded.

## A5 declarative compute tests

The A5 cases use the tensor-map and ring-buffer runtime without a global
communication domain. The A5Sim compute tests run on one host by default.
The Network1 tests use two hosts and one A5 device per host.

| Case | Controller host | Peer host |
| ---- | --------------- | --------- |
| `two-l3` | L4, L3 and its L2 | L3 and its L2 |
| `one-l3` | L4, L3 and its first L2 | The same L3's second L2 |

On the controller, prepare the callable, inputs and expected results before
allocating either device. Use the same checkout and cache for execution.

```bash
source .venv/bin/activate
python -m examples.workers.l4.vector_add_mpi_direct_l3.prepare
```

On A5 hosts with IPoURMA interfaces, Simpler filters these interfaces
during MPI initialization. To select a specific reachable interface, set
`UCX_NET_DEVICES` in the controller and rank environments.

The Network1 test reads the prepared data and requires a cache hit. Select
one parameter of `test_network1_declarative_l4_compute` per device allocation.
The two rounds reuse Host Buffers on both routes. Each L3 checks its own
rank and uses an intermediate owned by the expected L2 to compute
`(lhs + rhs) + rhs`. The controller checks the returned bytes and the final
cleanup report from every rank.

## Running it in CI

The network1 job's `network1-stage` action writes the per-machine launcher on both
machines at one shared path and exports it as `NETWORK1_MPI_PYTHON`; the
`test_vector_add_mpi_direct_l3.py` wrapper reads it together with `NETWORK1_LOCAL_IP`
and the standard network1 fixtures. The workflow installs and verifies the
same MPICH and mpi4py versions on both machines before allocating devices.
It passes `--require-direct-mpi` so skipped MPI cases fail the job.

## Transport and failure handling

The root Worker owns an internal supervisor. It prepares the ranks, waits
for startup and coordinates shutdown. Requests, replies, health checks and
lifecycle frames use separate MPI tags. Idle executors and controller progress
can each occupy a CPU core while polling.

The controller detects a missing heartbeat after `health_timeout_s`, including
while idle. Omitting `--health-timeout` uses the session timeout. To allow
long commands while detecting a missing heartbeat sooner, pass
`--session-timeout 120 --health-timeout 10`. Healthy heartbeats do not extend
the command deadline or the close budget.

A fatal MPI progress error can abort the job. When the supervisor broadcasts
a coordinated failure, rank 0 wakes pending operations and lets the supervisor
wait for cleanup reports up to the job's cleanup deadline.

A missing heartbeat suggests a loss of progress. Confirm cleanup independently
before reusing devices and communication resources.

Normal close stops task admission, sends lifecycle `SHUTDOWN` to each idle
executor, then drains MPI sends. Native `Worker.close()` releases the Python
GIL so progress can release outbound byte credit during teardown. Python
still enforces init-owner thread affinity and serializes close attempts.

### Per-rank close reports

Each L3 or L2 reports `command=observed` only after validating its own `SHUTDOWN`
frame. It reports `cleanup=succeeded` or `failed` after the command loop's
buffer release, heartbeat channel close, and local `Worker.close()` attempt.
Command-processing errors remain fatal runtime errors and do not by themselves
make the release result `failed`. Buffer-release errors are collected separately,
so they remain visible even when a command also fails; the original command
exception still propagates as a job failure.
The L4 Worker reports its own close separately. Its `command=not_observed`
means close started locally, without an incoming shutdown command. An L4
report does not acknowledge any L3's shutdown or release.

Reports go directly to a separate TCP listener in the internal supervisor,
using the startup host and a port carried in the inline runtime manifest.
All MPI hosts must be able to reach that listener. No shared filesystem or
rank-0 gather is required, and task frames continue to use Direct MPI.
The listener uses the existing startup token for authentication. Each rank
sends at most two records, with a one-second total socket budget per record;
an unavailable report channel leaves the corresponding observation unknown.
Report delivery is acknowledged only after the receiver accepts the record.

Schema 1 includes `job_id`, `session_id`, MPI `rank`, `worker_id` (`null` for
L4), `role`, `sequence`, `command`, `cleanup`, and `failures`. Sequence 1
records close entry and has no release result; sequence 2 records the local
release result and repeats the command observation, so it remains usable if
the first record is missing. A report is limited to 32 KiB of JSON, with at
most eight failure details of 512 UTF-8 bytes each. The length-prefixed TCP
envelope, including authentication, is bounded by the 64 KiB startup codec.
Exact repeats are idempotent. Older sequences, conflicting repeats, unknown
versions, wrong identities, extra fields, and incomplete records are rejected
without overwriting accepted observations.

The supervisor emits one JSON line per expected rank under
`mpi_direct_cleanup` at shutdown. Sequence 0 means no record arrived.
Sequence 1 with `cleanup=unknown` means the rank started close without
confirming local release. Sequence 2 with `cleanup=succeeded` confirms that
the reporting rank's local close operations completed successfully.
Process exit and external resource recovery require separate verification.

### Job failure handling

The internal supervisor owns the launcher process group. A rank failure,
invalid frame or shared credit timeout fails the MPI world. A network
partition can surface as an MPI error or a session or heartbeat timeout.
When startup fails, all ranks share one `session_timeout_s` budget for
closing their workers and hooks. The first startup error is preserved.
A crash or hung rank can leave a partial or missing cleanup record.
