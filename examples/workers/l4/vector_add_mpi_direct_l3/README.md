# L4 direct MPI L3 vector add

This example launches one static MPI world across two machines. Rank 0 owns
L4, each machine has an L3 rank, and each selected card has its own L2 rank.
L4 sends SLR3 frames directly to both L3 ranks, which in turn dispatch to
their L2 ranks over Direct MPI.

```text
L4 (rank 0)
├── Direct MPI → L3 (machine A) → Direct MPI → per-card L2 ranks
└── Direct MPI → L3 (machine B) → Direct MPI → per-card L2 ranks
```

L4 calls `remote_malloc()` on each L3 to allocate two inputs and one output
in the L3 process. It fills the buffers with `remote_copy_to()` and passes
`RemoteTensorRef` views to the owning L3. Each L3 dispatches vector addition
to its first L2. L4 checks both results with `remote_copy_from()` and calls
`remote_free()` for every allocation, including on failure.

The run also creates a communication domain across the selected devices.
The vector data stays in [L3-owned Host buffers](../../../../docs/direct-mpi/buffers.md#resident-remote-buffers).
Use `--no-direct-l2` to run the same computation with L2 workers forked
by each L3 rank.

## Prerequisites beyond the sibling example

- `mpirun`/`mpiexec` and `mpi4py` must be installed on **both** machines and
  built against the **same** MPI implementation.
- `mpirun` executes one identical command line on both machines, so `--python`
  must name an interpreter path valid on BOTH. Point it at a per-machine
  launcher script installed at one shared absolute path; each machine's copy
  sources CANN, enters that machine's checkout, and execs its `.venv` Python:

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
numeric IPs; the local host is where ranks 0 and 1 run:

```bash
source .venv/bin/activate
python -m examples.workers.l4.vector_add_mpi_direct_l3.main \
  --local-host 192.0.2.10 --remote-host 192.0.2.20 \
  --python /tmp/simpler-mpi-python \
  --local-devices 0,1 --remote-devices 0,1 \
  --mpirun-path "$(command -v mpiexec)" \
  --launcher-family mpich
```

Success requires the process to return status 0 after printing:

```text
vector_add_mpi_direct_l3 passed
vector_add_mpi_direct_l3 cleanup reports passed
```

Any failed vector validation exits non-zero.
After the launcher succeeds, the example checks every expected L4/L3/L2 rank's
job/session and worker/role identity, final sequence, shutdown observation,
and successful local release result. A missing remote report fails the example
even when its workload and launcher exit succeeded.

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

The MPI path carries the current SLR3 wire protocol through the existing
`RemoteL3Transport` interface. MPI tags separate requests, replies, health,
and lifecycle frames. Python checks tags and frame limits against the native
extension before ranks enter MPI. The supervisor passes one inline manifest
to every rank and releases the startup gate after the ranks have prepared their
workers. L3 ranks fork local chip workers before the gate when using
`--no-direct-l2`. Launch through the example CLI above or
`simpler.mpi_direct_supervisor`.
Configure the L4 controller's children as L3 executor ranks. In the default
topology, each L3's `device_ids` expands to one MPI rank per card. An optional
`device_ips` list places each card on the given host, with `null` selecting
the L3's host. An L3 can also pair `subworker_ids` with `subworker_ips`,
one address per Python SubWorker. An omitted IP list, a `null` entry, or
a loopback address selects the L3's own host. Use `num_sub_workers` alone
for an automatically numbered pool. Explicit IDs belong to the L3 and
stay fixed when MPI ranks are grouped by host.

MPI calls use `MPI_THREAD_SERIALIZED`. Controller progress and executor
receive loops poll without sleeping on the task path; an idle rank can
therefore occupy a CPU core. Startup retries and periodic heartbeats may
block because they do not delay task dispatch. The controller detects a
missing heartbeat after `health_timeout_s`, including while no task is active.
Omitting this optional topology field or setting it to `null` uses
`session_timeout_s` as the health timeout. `heartbeat_interval_s` must be shorter
than the effective health timeout. The example's `--health-timeout` option sets
this field independently of `--session-timeout`; for example, use
`--session-timeout 120 --health-timeout 10` for commands that may take longer
than the missing-heartbeat detection window. Healthy long-running commands
continue while heartbeats arrive, but heartbeats do not extend command deadlines.
The Worker's `remote_session_timeout_s` can further limit the command timeout.
Changing the health timeout does not change the existing close wait budget.
A fatal MPI progress error can abort the job. When the supervisor broadcasts
a coordinated failure, rank 0 wakes pending operations and lets the supervisor
wait for cleanup reports up to the job's cleanup deadline.

A missing heartbeat indicates suspected loss of progress, not proof that an
executor has exited or released its device and communication resources. Resource
reuse requires independent cleanup confirmation.

Normal close stops task admission, sends lifecycle `SHUTDOWN` to each idle
executor, then drains MPI sends. Native `Worker.close()` releases the Python
GIL so progress can release outbound byte credit during teardown. Python
still enforces init-owner thread affinity and serializes close attempts.

### Per-rank close reports

Each L3 reports `command=observed` only after validating its own `SHUTDOWN`
frame. It reports `cleanup=succeeded` or `failed` after the command loop's
buffer release, heartbeat channel close, and local `Worker.close()` attempt.
Command-processing errors remain fatal runtime errors and do not by themselves
make the release result `failed`. Buffer-release errors are collected separately,
so they remain visible even when a command also fails; the original command
exception still propagates as a job failure.
The L4 context reports its own close separately; its `command=not_observed`
means close started locally, without an incoming shutdown command. An L4
report does not acknowledge any L3's shutdown or release.

Reports go directly to a separate TCP listener in the external supervisor,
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

`run_supervisor(..., cleanup_reports=reports)` fills the supplied dictionary
with immutable `MpiDirectCleanupReport` values keyed by MPI rank on return or
exception. Every expected rank has a row: sequence 0 means nothing arrived,
and sequence 1 with `cleanup=unknown` means close entry arrived without its
release result. The supervisor also emits one JSON line per rank under the
`mpi_direct_cleanup` key when the job ends. These are in-memory observations
and output summaries, not a persistent recovery journal.

`cleanup=succeeded` means the reporting process's local close operations
returned successfully. It does not prove process exit or that every external
resource disappeared. Rank reports cannot contain a process-exit claim;
the supervisor summary labels that separate observation `process_exit=unknown`.
The launcher's return code remains the job's return code, not a per-rank exit
status. Ordinary L3 release errors, and L4 release errors after shutdown has
been sent to all routes, are reported and return nonzero without an immediate
MPI Abort; fatal communication failures still abort the world.
A crash, Abort, or a close that hangs may leave only a command observation or
no report at all. Independent shutdown deadlines, persistent report storage,
output backpressure, and residual-resource recovery belong to the subsequent
work tracked by #2659.

### Job failure handling

The supervisor owns the launcher process group; the launcher owns the MPI
world. A rank failure, invalid frame, or shared credit/health timeout fails
the whole world. Fatal runtime errors call `MPI_Abort`. A controller crash relies
on the launcher's rank-failure cleanup. A network partition is detected through
MPI errors or the finite session/heartbeat deadline.
The supervisor runs on Python's main thread. On `SIGTERM` or `SIGHUP` it
terminates the launcher's process group and restores the caller's signal
handlers after cleanup. Each startup peer has one absolute read deadline,
capped at five seconds and the remaining startup budget; fragmented messages
cannot extend it. Unauthenticated connections are ignored, while authenticated
rank or state inconsistencies fail startup immediately. When a rank reports a
startup error, the supervisor gives all ranks one shared `session_timeout_s`
budget to close their workers and hooks before it terminates the job. The first
startup error is preserved. The sender and the receiving rank both enforce
the 64-archive limit before encoding or installing startup artifacts.
MPI launcher's rank variables take priority over an inherited `SLURM_PROCID`,
which is only a fallback.
MPICH and Open MPI command construction is covered by unit tests. The CPU
integration test exercises a real three-rank roundtrip, kills rank 0, and stops
an executor while the controller is idle to check that no rank survives;
launcher cleanup is verified with MPICH 4.1.3.
Open MPI cleanup and cross-host partitions still require validation in the
deployment environment.
