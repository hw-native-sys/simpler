# WSE simulation

For orchestration-defined groups and reusable in-kernel `group.sync()`, see
[in-kernel groups](groups-and-peer-dma.md). For DMA between Cores on one Device,
see [DMA sources and completion](sram.md#asynchronous-dma-pushes-and-gm-prefetches).

`wsesim` is a peer platform of `a2a3sim` and `a5sim`. It implements
`host_build_graph` on the Host and a homogeneous Core/PE executor on the CPU.
There is no AICPU component or WSE-specific Python binding. Applications use the
ordinary `Worker`, `Buffer`, `TaskArgs`, `CallConfig` and `RunHandle` interfaces.

The Host joins all Core executor and PE worker threads, checks their return codes and verifies the
completed task count against the graph. The native call keeps its completion
status through finalization. After the threads finish and the host joins
them, a late peer cancellation has no effect on the result or on a subsequent
poll. A successor may reuse the execution slot after
physical retirement, while each outstanding call keeps the context open for
late observation and output delivery. WSE does not publish a separate AICPU
result record. The scheduler and Group services keep their own execution
identity for graph validation and coordination.

See [single-Device collectives](collectives.md) for static SRAM layouts and per-stage notifications.
To share completed `TSTORE` writes across Cores and tasks in one Device Run,
see [Core-local byte notifications](collectives.md#core-local-byte-notifications-after-tstore).

## Build and test

From the repository root, use a project-local virtual environment and the same
build tools as the other simulator targets. Host/PE runtimes use the ordinary
Host C++ compiler with C++17. User simulation kernels use the existing GCC 15
toolchain shared by all simulator platforms.

```sh
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install 'scikit-build-core>=0.10.0' 'nanobind>=2.0.0,<3' 'cmake>=3.20'
pip install --no-build-isolation --config-settings=build.targets=build_package_wsesim -e '.[test]'
python -m pytest examples tests/st --platform wsesim --device 0 --max-parallel 1 \
  --pto-session-timeout 1200 --require-pto-isa --manual exclude
```

Default installation discovers WSE alongside A3/A5 when the Host compilers are available.
`build_package_sim` explicitly builds all supported simulators, including WSE. Individual
platform jobs use their own `build_package_<platform>` target. The WSE job needs
only WSE runtime binaries; foreign kernel images used for rejection tests do not
require loading the foreign runtime.
A5-only changes do not select the WSE scene job. Shared unit-test and lint jobs
retain coverage across platforms.

The installed wheel includes WSE sources, configuration and headers under
`simpler_setup/_assets`, as it does for the other platforms. The platform compiler
uses `simpler_setup.environment.PROJECT_ROOT` to locate them.

WSE kernel callers explicitly pass `core_type=""`; a homogeneous PE has no
AIC/AIV compiler-role macro. The common compiler forwards this value unchanged.
The kernel ELF declares `wsesim` as its simulator family and uses PTO-ISA's
LINX CPU instruction set. The cache key includes compiler flags and kernel headers.

## Device configuration and memory

The device model is defined by
[`platform/config/default_simulation.json`](../platform/config/default_simulation.json).
One L2 Worker runs one Device with 120 Cores (0–119) and four PEs per Core.
Each Core has 100 MiB of Local SRAM, including a 256 KiB runtime reservation.
The Device owns 64 GiB of GM, a 512 KiB Kernel Sync region and a separate
512 KiB Calendar Sync region. Each Core's four PEs share one DMA engine.

Every launch on this configuration starts 120 independent Core executors and
480 PE workers. Idle Cores run no kernels. For example, the
[120-Block test](../../../tests/st/wse/host_build_graph/calendar/test_calendar.py)
covers all 120 Cores, binding them in the order 90–119 and then 0–89. No
Cores are idle.
Qwen TP36 uses a smaller subset of the same Device.

The model is fixed at build time. Alternate test models select
`SIMPLER_WSE_CONFIG_FILE` in an isolated build, as described in
[WSE test configurations](../../../tests/st/wse/configs/README.md).

At L2 the Host selects the initialized Device with
`memory = worker.device_memory()`, then queries `memory.get_base_addr(coreid=...)`
or `memory.get_base_addr(memory="global")`. At L3 the selector requires a child rank.
A kernel obtains its synchronization region from its execution context with
`get_kernel_sync_region(args)`. See [device memory layout and ownership](sram.md).

## Execution

SS (SuperScalar) is WSE's single-Core unit of computation. Each Block runs
one SS kernel entry, which can perform matrix operations, vector operations,
or both. An SPMD launch runs the same SS program with a distinct `block_id`
for each Block. A Graph expresses dependencies between these launches.

Every run uses all configured Cores. A task's logical Block count comes from
`CoreTaskArgs.launch_spec.block_num()`, independently of the device width.
Host submission supplies a Core ID for every Block. Cores with no work are
idle. Each Core executes one Block at a time in calendar order. A task completes
once all of its Blocks have finished.

By default a Block runs on one to four distinct local PEs. Each PE reads its physical
coordinates with `get_core_id()` and `get_pe_id()`. WSE
orchestration specifies Block placement and may provide per-Block arguments. The
Python caller still uses ordinary `worker.submit(...)` or `worker.run(...)`.
See [Block deployment](deployment.md).

At bind, the Host builds a calendar for each Core from ordinary tasks and the
bound Graph invocations. Each kernel Block occupies one row on its assigned
Core. Among Blocks with the same earliest start, the Host favors the longest
remaining dependency path, then the lower task and Block IDs. The functional
simulator assigns each row a unit cost. Graph enter and exit nodes carry
dependencies and occupy zero rows. A task completion dependency waits for
every producer Block. A [data-driven output](sram.md#data-driven-kernel-outputs)
allows an ordinary reader to start once that output has arrived, even if
the writer is still computing.

The WSE planner adapts the Host scheduling policy from
[A5 HBG #3262](https://github.com/hw-native-sys/simpler/pull/3262).
Each distinct Graph recording supplies one template in the scheduler image.
Invocations share that template and bind their own Tensor and scalar arguments.
The Host can reuse recorder storage as soon as the templates own their bytes.
During admission, the runtime resolves each Block's arguments into Core SRAM.
Only the executor advances the Core cursor and checks predecessor signals.
For `MULTI_THREAD` it wakes the participating PE workers and waits for all of
them to return. For `SINGLE_THREAD` it invokes the kernel once on the executor
thread. The two modes can alternate in one Graph on the same Core.

Tensor access sets from all Blocks participate in dependency construction,
including native Graph recording, rebinding and replay. Application Tensor
storage is predeclared; no dynamic `TensorCreateInfo` output allocation is
needed. The vector example demonstrates a four-task DAG with fixed intermediate
views. Tests cover predicates, cross-Core access, counter publication and Graph replay.

## Operations and diagnostics

Compile SS kernels with `KernelCompiler("wsesim")` and include `<pto/pto-inst.hpp>` for LINX instructions.
The loader checks the platform marker and the kernel mode. The default
`MULTI_THREAD` path requires the LINX entry; `SINGLE_THREAD` uses the kernel body directly.
Rebuild older WSE kernel images with the pinned PTO-ISA headers.
The multi-thread entry binds LINX's PE index to the physical PE selected for that Block.
Private Tile arithmetic and memory instructions execute on that thread. Use WSE
synchronization SRAM for communication between PEs. LINX Core4 collectives and
SharedTile are outside this backend's supported scope.

With `CallConfig.output_prefix`, WSE emits `calendar.json`, `wse_events.jsonl`
and `wse_sram.json`. Read `cores[core]` in `calendar.json` for the ordered
Blocks. Each row includes the task, Block, planned tick, mode, ordered
`thread_pes`, and `waits` (direct producer task IDs). A list `[3, 2]`
maps ranks 0 and 1 to PE 3 and PE 2. A `SINGLE_THREAD` row has an empty
list and one call. The top-level `waits` table gives the task dependency graph.
Ticks describe order, not hardware cycles. In `wse_events.jsonl` executor
events have a null `pe`, and `seq` orders all streams. Dependency capture also emits `deps.json`.
At chip level 2 or higher, `chip_swimlane_records.json` includes `core_timing`
indexed by Core. `startup_ns` is executor entry through the start gate;
`wall_ns` runs from that gate through the end of scheduling. `worker_wait_ns`
includes `wake_ns`, the interval from the last worker return to the executor
resuming. `worker_rounds` excludes skipped and single-thread calls. These are
host clock observations, not device latency predictions.
`wse_prepare_error.txt` records a run-admission failure, including runtime SRAM
capacity exhaustion, before the execution start gate opens. Device PMU, scope
statistics and argument dumping are unsupported.

See [wsesim memory capture and visualization](sram.md#trace-application-and-runtime-memory-in-wsesim)
for Application traffic and Runtime SRAM access. See [sync SRAM capture](sync-capture.md)
for application synchronization, calendar words and the corresponding PE swimlane.

### Collect DFX from a run

The WSE test runner and the Qwen decode example accept three independent switches. All default to off.

| Switch | Measurements | Output |
| ------ | ------------ | ------ |
| `--enable-chip-swimlane [0–4]` | Single-thread and multi-thread kernel execution and the selected depth of calendar scheduling. Passing the switch alone selects 4. | `merged_swimlane.json` |
| `--enable-memory-trace` | PTO and C++ accesses to local SRAM, remote SRAM and GM, Host copies, DMA payloads, Runtime deployments and PE accesses to reserved SRAM. | The same Perfetto trace and `wse_memory_report.html` |
| `--enable-sync-trace` | PE kernel loads, stores and atomics in application sync SRAM, plus startup, Block and Group barrier rounds. | The same Perfetto trace |

For example, run the cross-core exchange with all three enabled.

```sh
python -m pytest tests/st/wse/host_build_graph/memory_access/test_memory_access.py \
    --platform wsesim --manual include --device 0 --enable-chip-swimlane 2 --enable-memory-trace --enable-sync-trace
```

Memory and Sync use the AArch64 DynamoRIO SDK. Set `DYNAMORIO_ROOT` to the installed SDK or put its
`bin64/drrun` on PATH. The runner builds the client and prints the artifact directory. A chip-only run
uses the runtime recorder directly. Inspect tasks and physical PE tracks in Perfetto after the run.
Calendar predecessor checks follow the chip level. The Sync switch records startup barriers and synchronization inside kernels.
Memory and Sync can also run on their own. The corresponding tracks then contain only their observations.

Small recordings show individual operations. For large recordings the default view groups observations by
PE invocation, access path, operation, direction and target window. Select a marker to see its count, bytes
and address bounds. The bounds can include untouched gaps. Each marker is placed at the first observation.
For large chip timelines, repeated scheduler phases retain their count, total measured duration and last timestamp.
Repeated calendar loads of the same value and target are counted per word and PE invocation. All kernel
boundaries and dependency arrows remain individually accessible. The raw stream retains exact accesses for offline task-level inspection. See [the memory capture guide](sram.md#trace-application-and-runtime-memory-in-wsesim).

### PE swimlane

Set `CallConfig.enable_chip_swimlane` to the desired collection level and give
`output_prefix` a separate directory for each run. The level controls the
samples taken by the simulator. Use the integer `1` for execution only. The
Python boolean `True` selects level 4.

| Level | Observation | Question it answers |
| ----- | ----------- | ------------------- |
| 1 | Entry and return of each kernel invocation on an executor or PE | Which thread ran the Block, and when? |
| 2 | Level 1 plus Core readiness, dispatch, Group startup, worker returns, row retirement, task completion and predicate skips | What gated this Block? |
| 3 | Level 2 plus measured row reads, predecessor checks, blocked waits, argument preparation and row retirement | Where did the simulator spend its scheduling time? |
| 4 | Same samples as level 3 in wsesim | Use the common four-level configuration. |

Convert the raw file offline and open the resulting `merged_swimlane.json` in Perfetto.

```bash
python -m simpler_setup.tools.swimlane_converter path/to/chip_swimlane_records.json
```

Perfetto displays each level in its own process group. L1 contains kernel
execution, L2 shows each calendar row from scheduling through completion,
and L3 contains the measured scheduler phases. Tracks are grouped by Core, with the Executor
before the physical PEs. L1 shows an Executor only on Cores that ran a single-thread kernel.
L2 and L3 retain every Core's Executor for scheduling. Select a kernel
to see its task, Block, `core_id` and `pe_id`. A skipped Block has a marker at level 2. The timeline
uses the simulator monotonic clock and includes Host scheduling. The converter
requires `metadata.wse_swimlane_version` to be `3`. Use `--wse-level 1` to
render the L1 tracks from a higher-level capture.

On the L2 PE track, `Kernel running` uses the same entry and return timestamps
as L1. `Completion` measures the elapsed time from kernel return until the
worker reports its return. The Core executor retires the row after the last
return. A producer with consumers but no enclosing interval
(for example, a control task) supplies a point for its outgoing arrows.

At level 2, Task dependency arrows start at `TASK_DONE`.
For independent start they end at `READY` on the Core executor. For
synchronized start they end at `INPUTS_READY` on each participating PE.
The last participant publishes `GROUP_START_READY`, which flows to each
PE's `READY` event. This separates time waiting for the last participant
from time taken to resume after release. At level 3, the executor detail
track shows predecessor checks and waits; PE detail tracks show Group waits.

For `DATA_DRIVEN` inputs, L2 adds a **Tensor arrivals** track on the
receiving Core. A **Tensor ready** marker timestamps the runtime publishing
a satisfied byte threshold, which can precede producer completion. Each
**Tensor dependency** arrow ends at the reader's `READY` or `INPUTS_READY`
event. The interval includes any remaining predecessors and time behind
earlier calendar rows.

Follow **Tensor contribution** arrows into a marker to identify the
individual writes. **DMA last write** uses the engine's timestamp just
before crediting the last chunk. Ticket completion can be later.
**TSTORE write** marks the issuing PE after the synchronous store succeeds
and before the byte counter is updated. The issuing Core, PE, Task, Block,
`output_slot`, byte offset and byte count identify each contribution.
The arrival sequence, destination Core, counter ID and target identify
its receiver. Level 1 projections omit these markers and arrows.

In the raw recording, managed DMA submissions carry `output_slot` and
`output_offset` alongside `task_id` and `block_idx`. The DMA `slot` field
identifies the physical engine slot. Pair a submission with its completion
by issuing Core and request ID within one dispatch. Synchronous writes
use `tstore_records` and have no ticket. Both paths join an output by
producer Task, Block and argument slot. Private counters and AUTO copies
have no managed Tensor attribution.

The recording's `tensor_arrivals` entries identify a threshold by receiver
Core, counter ID and cumulative byte target within one dispatch. Inspect
`outputs` for the contributing Tasks, Blocks, argument slots and bytes.
Two 1,024-byte outputs sharing a 2,048-byte threshold produce one marker
and one arrow per reader. Logical readers include rows that inherit a
previous check on the same Core. Outputs without readers have no arrows.
A later round on the same counter has a new target and its own marker.

Startup and shutdown diagnostics remain available in `wse_events.jsonl`.
The simulator records the monotonic time when it starts the PEs as
`pe_start_ns` in that file, `calendar.json` and `chip_swimlane_records.json`.
When local submissions share a capture directory, each retained PE recording
has its own filename. The merged trace lists each filename and start time in
`metadata.recordings`. Two recordings can have the same start time.

## Implementation boundary

WSE implements the existing runtime C ABI in its own Host sources. The explicit
`host_runner`, `runtime_api`, `run_context` and
`launch_transaction` files own WSE execution and memory lifetime. The WSE
Graph submit units retain complete Block access sets while reusing unchanged
common HBG declarations and other graph algorithms.

WSE compiles the A5 PMU, profiling-copy and compiler-info sources into its own
runtime. Its headers also reference shared argument and mailbox definitions.
Include dependencies and the runtime source stamp invalidate caches when shared
inputs change.

The WSE backend exports `requires_aicpu_executor()` with a zero result. A backend
without this optional query retains the existing mandatory AICPU path.

Shared platform integration is limited to registering `wsesim`, selecting its
compiler inputs, and accepting a runtime without an AICPU binary. Other platform
Worker paths, public data layouts, allocation error handling and cache-input
scope remain unchanged.

## Limits

This is CPU functional simulation, not instruction timing, physical register
allocation or hardware execution. Communication engines, execution-fault
recovery and forced kernel interruption are outside this backend. The supported
user path is direct L2 WSE execution with `host_build_graph`. Supply local device Tensor views from the owning Worker for kernel arguments.
