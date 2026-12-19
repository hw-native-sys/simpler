# Fixed device memory

WSE establishes its memory windows when the Worker initializes. The platform
provides one local application window per Core, a shared sync SRAM window on
each Device, and an optional global memory (GM) window. Addresses and lengths belong to the
device context and stay valid until it closes.

The simulation configures each Core's total SRAM capacity and runtime
reservation in bytes. In the simulated address space each Core occupies one
contiguous block, starting with Core 0. Its application area starts at the
beginning of the block and its private runtime area occupies the tail.
A Core's block starts after the **full capacities** of preceding Cores.
Applications query each window so their layouts also work on platforms that
map the windows at different device addresses.

The WSE spec sets `hardware.devices_per_gm_domain` to four. In a local L3
Worker, each consecutive group of four Device IDs shares one GM domain.
Devices 0–3 address domain 0, Devices 4–7 address domain 1, and so on.
An L3 Worker may start any subset in any order. Each domain belongs to that
Worker. Its lowest participating Device ID accounts for the full GM capacity
in `committed_device_memory`. The spec sets the capacity of **one domain** with
`hardware.global_memory_bytes`. Zero disables its window. Each standalone L2
Worker and each new L3 Worker initializes its own storage.

During local L3 startup the parent creates a private directory and passes its
path and the physical Device list to each child. After fork, the WSE runtime
uses its compiled spec to reserve one agreed address space for the participating
domains. A child maps only its home GM and same-domain application SRAM/Kernel Sync;
foreign domains remain inaccessible reservation holes. GM domains occupy distinct
offsets in the group's sparse backing file. An `address-space` agreement records
the common base, extent and model/topology fingerprint. An occupied address or
incompatible model fails attachment without replacing unrelated mappings.
The parent retains the directory through
Worker execution for lazily created collective control and failure records,
then removes it after child teardown. Startup rollback also removes it after
reaping the children. Their GM mappings remain valid
until their native contexts are destroyed, including across device
finalization and reinitialization on the same context. A child that cannot
attach fails Worker initialization and reports its Device and the reason.

Host copies can populate both local and global windows. Moving data from
global memory to a Core during execution requires a separate transfer.

The fixed device specification sets two capacities, `hardware.kernel_sync_sram_bytes`
and `hardware.calendar_sync_sram_bytes`. Each executing Core receives the same
kernel base and extent in its GlobalContext. The Host planner assigns dependency
words from the start of the calendar region. Its tail holds one DMA completion
word per submission slot, separately from application notification words. The platform initializes the memory when
creating the Worker. Kernel words persist between submissions until their owners
reset them at a safe synchronization point.

See [same-domain SRAM addressing](sram-domain.md) for active Device mappings and reserved slots,
physical Device selectors, allocation, input binding and lifetime rules.

## Worker usage

```python
import torch
from simpler import Worker
from simpler.task_interface import DataType

worker = Worker(level=2, platform="wsesim", runtime="host_build_graph", device_id=0)
worker.init()
try:
    memory = worker.device_memory()
    core3 = memory.get_base_addr(coreid=3)
    data = torch.arange(16, dtype=torch.float32)
    address = core3 + 128
    worker.copy_to(address, data)
    tensor = address.tensor(shapes=(16,), dtype=DataType.FLOAT32)

    global_memory = memory.get_base_addr(memory="global")
    worker.copy_to(global_memory + 128, data)
finally:
    worker.close()
```

`get_base_addr(coreid=0)` also selects local SRAM. The explicit form is
`get_base_addr(memory="local", coreid=0)`. Global memory takes no Core ID. When global memory is disabled, querying it reports that
the window is unavailable.

At L3, select a child explicitly with `worker.device_memory(worker_id=...)`.
The rank indexes the configured Device list. For `device_ids=[3, 1]`,
child 0 is Device 3 and child 1 is Device 1. Both addresses refer to the same
KV bytes in domain 0, and Device 1 accounts for its capacity.

```python
kv_offset = 4096
producer_kv = worker.device_memory(worker_id=0).get_base_addr(memory="global") + kv_offset
consumer_kv = worker.device_memory(worker_id=1).get_base_addr(memory="global") + kv_offset
```

Build the producer's Tensor argument from `producer_kv` and the consumer's
from `consumer_kv`. Each handle belongs to its child process. Order the
consumer submission after producer completion when it needs the updated KV.
For `device_ids=[3, 4]`, these queries select different home GM domains.
Device 4 cannot read GM 0 without an explicit grant. Bind an existing source
range through CommDomain before the root orchestration submits its first task:

```python
# Host preparation: reserve and populate an exclusive page in child 0's home GM.
source = (worker.device_memory(worker_id=0).get_base_addr(memory="global") + 4096).tensor(
    shapes=(1024,), dtype=DataType.INT32,
)

def root(orch, _args, _config):
    grant = orch.allocate_domain(
        name="kv", members=[0, 1],
        bindings={"kv": {"source": source, "reader_ranks": [1]}},
    )
    kv = grant.member(1).buffers["kv"].tensor(shapes=(1024,), dtype=DataType.INT32)
    args = TaskArgs()
    args.add_tensor(kv, TensorArgType.INPUT)
    # Add the consumer's other operands before this single root's submission.
    orch.submit_next_level(read_handle, args, worker=1)
```

The grant maps the actual existing pages read-only, without clearing, copying
or charging GM capacity again. Source and extent must be page-aligned; callers
reserve exclusive complete pages instead of rounding a small payload outward.
Only selected reader ranks receive a Buffer. Local import addresses may differ,
but dependency inference uses the original storage identity and byte origin.
Mapping permits access; producer completion still orders when data can be read.
Bind every candidate of an indirect address table and keep its domain alive
through the last consumer. A raw scalar pointer does not declare a dependency.

`retain_after_run=True` permits exact-configuration reuse. Release immediately
rejects new views/submissions and revokes mappings only after accepted readers
drain. Source GM remains valid. A grant does not enable remote SRAM, Kernel Sync,
Group synchronization or cross-Device DMA. `rt_global_tensor` resolves only
home GM even while a foreign grant is active. Native Block admission rejects
writable operands backed by imported read-only pages before launching kernels.
The ordinary Host-copy API accepts the granted member Buffer; this binding mode
does not allocate symmetric communication contexts or workspaces.

Capture records distinguish each grant's source domain, original byte origin,
mapping identity, permission and map/unmap times. Access offsets name the source
storage; `mapping_offset` is relative to the imported range. Retired mappings
remain in report history, and multiple aliases never add physical GM capacity.

Address arithmetic and copy offsets are in bytes. A derived address retains
its original window identity and available length. Copies must fit in that
window, including when the adjacent address belongs to another Core.
Application copies cannot write the runtime reservation. Layouts that need
object-level overlap checks must also track the offset and length of each
object placed within a window.

### Initialize local SRAM before submission

A local L3 `wsesim` Worker running `host_build_graph` can prepare static inputs
in `simpler.wse.SramBinding`. Enter the context inside program preparation.
Exiting it validates the entire batch and performs synchronous Host copies.
The resulting binding is ready for one native `submit` per launch.

This example uses an existing allocation on child 0, Core 3 and a registered
reader. Its native argument and the upload name the same four bytes.

```python
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

with SramBinding(worker) as binding:
    address = allocation + 12
    field = binding.view(address.tensor((4,), DataType.UINT8), child=0, core=3, address=address)
    binding.write(field, b"data")


def root(orch, _args, _config):
    args = TaskArgs()
    args.add_tensor(field.tensor, TensorArgType.INPUT)
    orch.submit_next_level(read_handle, args, worker=field.child)


run = binding.launch(worker, root)
run.wait()
binding.close()
```

- `view` returns an `SramOperand` preserving the original Tensor. It checks allocation, access,
  session and Core. `device` is the physical Device. `base` includes the
  view offset once. `offset` is relative to the Core application window.
  `nbytes` counts logical bytes and `span` includes stride gaps.
- Omit `address` to borrow and protect a live input. Native `bind_input`
  reserves borrowed root ranges for the Worker's lifetime. For a writable
  view pass the original `FixedMemoryAddress` at the exact first byte.
  Use `protect` for live data and `runtime_write` for actual output regions.
  Use `retain` for indirect operands. It pins them before the root callback
  on each launch. The application still orders producers and consumers.
- `write` takes packed bytes and `zero` clears the target. Both require an
  exact contiguous slice. Split strided targets into contiguous rows.
  Initialization cannot overlap another initialization, protected ranges
  or runtime writes. Root writes must also avoid live suballocations and
  their alignment padding. A failed transfer stops the batch and may leave
  earlier writes visible. Prepare the entire batch again.
- Register cleanup only for resources owned by this binding, for example
  `binding.callback(memory.free_local, [scratch])`. The binding runs callbacks
  in reverse order on preparation failure, confirmed submission failure,
  close or replacement. Borrowed allocations remain the caller's responsibility.

All programs using this Worker must participate in the same exclusion scheme.
Use `with simpler.wse.exclusive(worker):` for other operations such as freeing
memory or closing the Worker. Complete any native work inside that context.
Direct concurrent access bypasses this protection. Build a batch on one
thread. Launch, wait and close can run on different threads.

Keep the binding alive and call `close()` to discard it, including when
abandoning a prepared launch. After a successful wait, the same binding
can replay with unchanged allocations, contents and layout. Starting another
binding or exclusive operation after confirmed cleanup retires the old
binding and prevents replay. A timeout leaves the original binding active.
Wait on the same handle again. `done` alone does not authorize reuse.
The completion callback can receive `RunReclamationUnconfirmed` while the
caller sees only the original error. If binding cleanup or the next WSE
operation reports unconfirmed cleanup, preserve the resources and call
`worker.close()` directly for teardown. This also applies when submission
failed before returning a handle.

## Asynchronous DMA pulls and pushes

At Worker initialization wsesim starts one DMA thread per configured Core.
All four PEs submit to their Core's engine. Each PE owns two descriptor slots
in the Core's runtime reserve. The SRAM report lists each pool as
`dma_descriptors` and gives the offset and size of the completion slots
in `sync_memory`. Engines sleep while idle and are joined before the Worker
releases its memory.

A kernel includes `wse/dma.h`. Exactly one endpoint must be in the issuing
Core's application SRAM. The same `DmaTransfer{dst, src, ...}` describes both
directions. The runtime resolves both addresses against the admitted windows.

| Issuer | Source | Destination | Operation |
| ------ | ------ | ----------- | --------- |
| Producer | Local SRAM | Peer SRAM | Push |
| Consumer | Peer SRAM | Local SRAM | Pull |
| Consumer | Home GM | Local SRAM | Prefetch |

A peer may be on the same Device or another Device in the same physical GM
domain. SRAM copies go directly between Cores. Kernel sync SRAM, runtime
reserve and foreign-domain SRAM are excluded. Mapped foreign GM remains
accessible to direct `TLOAD` only. Trace records identify the issuer and both
endpoints, with offsets relative to their respective windows. Export Push
recordings with the matching simulator tools. A reader that assumes every
destination is local can reject the capture or mislabel the write. Keep the
raw recording to re-export it with a reader that uses the recorded destination.

Bind the actual source and destination Tensors and preserve their lifetimes.
With a push, the producer owns the event and must wait for completion before
signalling a consumer on another Device. The optional notification word belongs
to the issuing Device's application sync SRAM. There is no implicit group barrier.
Releasing the event frees only a submission slot.

This example reads three 64-byte rows starting 256 bytes apart into three
adjacent local rows.

```cpp
wse::DmaTransfer copy{dst, src, 3, 64, 256, 64};
auto event = wse::dma_submit(args, copy);
// The issuing PE can compute on other data here.
wse::dma_wait(args, event);
wse::dma_release(args, event);
```

Use one row for a contiguous transfer. All strides are in bytes between row
starts. Destination rows must be disjoint. The runtime checks both windows
before accepting a request. Each event identifies one transfer, and later
requests can finish first. Retain the event until every user is done with it.
Trying to submit with both of the issuing PE's slots occupied reports an error.

The producer must publish source readiness before submission and keep the source
stable until completion. For consumption by another PE, set `notify_address`
to an aligned application sync word and `notify_value` to its expected value.
The engine publishes it with release ordering after all destination rows are
visible. The consumer can acquire that word and load its local Tile. Reuse the
destination only after its consumers have finished. The completion notification
and destination lifetime are separate.

The [DMA exchange scene](../../../tests/st/wse/host_build_graph/dma/test_dma_exchange.py)
exercises two PEs on Core 6 reading Core 2. Chip swimlane capture shows the
submitting PE and the executing DMA. Memory capture records the transferred
rows and the subsequent local Tile reads separately. These CPU timestamps
describe the observed run; chip bandwidth and latency require a timing model.

To capture a home-GM prefetch, run the [KV page scene](../../../tests/st/wse/host_build_graph/shared_gm/test_shared_gm.py)
with `--dma-prefetch` under the [access capture launcher](#trace-application-memory-in-wsesim) in `--mode all`.
Device 4, Core 2, PE 2 submits a 4 KiB DMA from GM 1 and issues a direct `TLOAD`
of the same page. After `dma_wait`, it loads the staged page from local SRAM.
The scene checks both outputs against the original KV values. In the report,
the DMA and direct `TLOAD` each account for one 4 KiB GM read.

## Lifetime

The Worker owns the fixed windows. `malloc` and `free` are unsupported on
this platform. Window identity and the existing run-borrowing rules protect
in-flight device work. Closing the Worker invalidates its addresses after
execution drains. Device contexts have independent windows and ownership
registries. The kernel and calendar sync areas are zero on Worker initialization and
persist across submissions. Kernels may reuse their offsets after consumers
finish, or after an explicit acknowledgment. Once the preceding execution
drains, the Host binds a calendar word to its current value plus the number
of required publications. Every participating PE compares against that bound
target, including when the 32-bit count wraps.

## Runtime reservation

Each Core stores its own `core_control` record. An idle Core needs only this
record, which holds the four PE calendar cursors. A Core with work also stores
its Block records in `block_queue`, the per-PE row indices in `pe_calendar`, the `local_task` record
for each distinct task it executes, and that task's `dependencies`. Each Block's
Tensor and scalar descriptors reside with the Core that executes it. Task
records contain references to their predecessors' completion signals.

Calendar completion and Block joins use words in the chip-shared
runtime sync range. Participating PEs independently read or update their
assigned words. Runtime `sync_start`, in-kernel Block barriers and explicit
Device Groups share a reusable per-member epoch protocol; callers do not allocate
a sync word per barrier round. The start cohort includes all selected PEs across
the task's placed Blocks and does not consume a public Group ID. Kernel authors can publish a value in the application sync
range with a release store, observe it with an acquire load, or use an atomic
read-modify-write for multiple producers. Use a payload's local or global
address separately from its synchronization address.

Every Core executing a kernel holds a `region_map` of the fixed SRAM windows
and the `allocations` admitted for this run's Tensor arguments. A kernel can
resolve an address in another Core's admitted window, including an address
passed as a scalar. Preparing these lookup tables does not copy Tensor data.

Set `CallConfig.output_prefix` to obtain `wse_sram.json`. In `sections`, each
entry gives its `name`, numeric `kind`, owning Core, address and byte length.
In `cores`, compare each `runtime_used` with its `reserve`. The valid runtime
address interval is `[runtime_base, runtime_base + reserve)`.
The `sync_memory` entry gives the chip-wide base and capacity, application
size, runtime offset and size, and each allocated calendar word's offset,
width, initial value, target and role. `global_memory` gives the Device's mapped GM
base and domain capacity. The simulator reserves
virtual memory at init and the OS backs pages as they are touched. The
committed-memory count describes modeled capacity, and `application_used`
includes the whole registered local application window. Tracking written bytes
requires observing individual transfers and stores.

As an example, place one SS on Core 6, its synchronized Group on Cores 2 and
6, and a final SS on Core 3. Each of the three participating Cores holds its
own task records. The startup barrier tracks the selected PEs on Cores 2 and 6.
Adding SS tasks on Core 6 grows Core 6's task state. Core 0 remains at its fixed
control-record size. The same rules apply when the caller assigns work to Core 0.

Admission checks each Core against its own reservation before GO. On overflow,
`wse_prepare_error.txt` identifies the Core and section, the requested bytes,
remaining bytes and configured reservation. Releasing the rejected run's state
allows a later valid submission on the same Worker.

All runs use the configured Core count. Tensor ownership remains fixed when
task placement changes.

## Trace application memory in wsesim

The optional Linux AArch64 collector measures application memory for a standalone
Worker or the local Device children of one L3 Worker. It resolves each executed CPU ELF operand against
the Worker's configured windows. An access to the issuing Core's SRAM is local,
an access to another Core's SRAM is remote, and the Device's GM window has
its own category. Host copies are recorded after a successful transfer.

With the AArch64 DynamoRIO SDK installed, use the same run switches as other WSE cases.
The runner builds the client, compiles PE kernels with their ordinary PTO calls instrumented,
and exports both artifacts from a single execution. Select `--enable-memory-trace` alone for
a memory trace or include a swimlane level for calendar execution. For example:

```bash
python -m pytest tests/st/wse/host_build_graph/memory_access/test_memory_access.py \
    --platform wsesim --manual include --device 0 --enable-memory-trace --enable-chip-swimlane 2
```

| Output | How to use it |
| ------ | ------------- |
| `memory_access_records.jsonl` and `memory_accesses.json` | Raw records and decoded Tile, scalar and DMA accesses give the physical issuer, target window, byte ranges and traffic. The decoded data can be consumed independently. |
| `merged_swimlane.json` | Open in Perfetto. Inspect PE instructions on the issuing kernel lane and DMA requests on the Core’s DMA lane. Swimlane and access records use the same capture ID and monotonic clock. |
| `wse_memory_report.html` | Open locally. Filter replay by access path, adjust playback speed, and inspect the full window or zoom in on touched offsets. Earlier writes stay visible in the placement view. Compare measured remote traffic with declared expectations. |

For a large run, pass `--decode summary` to the launcher, or run
`python -m simpler_setup.tools.wse.memory_capture --decode summary "$run_dir"`
on an existing recording. Both paths validate the same records and footer as
the default `--decode events`. The summary discards individual events after
validation and writes `memory_summary.json`. With `--tile-detail operands`, the
summary tracks the disjoint address ranges of each active Tile. Repeated accesses
to the same range add to the measured byte count without growing that range set.
The summary reports measured read/write bytes
by issuer class and access path, PE invocation count and kernel sync access count.
A disabled sync collector gives `null`, an enabled collector with zero accesses
gives `0`, and Tile-only capture gives `null` for measured PE bytes. L3 summaries
retain these fields per Device. Correlating individual events with the swimlane
requires decoding events.

Record all calendar tasks in one launch. To inspect a task, use its ID from
the recorded calendar and export a view offline. The example exports task 1.

```bash
python -m simpler_setup.tools.wse.memory_capture --task 1 "$run_dir"
view="${run_dir}-task-1"
```

The decoder verifies every raw record and writes whole-run totals to
`$run_dir/memory_summary.json`. The new sibling directory contains
`memory_accesses.json` with that task's PE traffic and kernel sync accesses,
all recorded Host transfers, and `projected_tasks` identifying the selection.
The PE timeline and capture ID are shared across views. Run the command with a
different ID for a separate view, or repeat `--task` in one command for a joint
view at `$run_dir-tasks`. Use `--output-dir` to choose a different fresh
destination. DMA completions carry no task ID, so recordings containing them
require a whole-run export. Use that export to check whole-run expected byte
counts and synchronization protocols.

For a single Device, generate its Perfetto trace and memory replay in the view
root. The HTML replay requires an all-access capture.

```bash
python -m simpler_setup.tools.swimlane_converter "$view/chip_swimlane_records.json"
python -m simpler_setup.tools.wse.memory_report "$view"
```

For a local L3 Worker, the view root reports SRAM and shared GM traffic. Each
`rankN/dN` directory contains one dispatch's execution records. Run the
converter on each file to generate `merged_swimlane.json` beside it. The
converter finds the view's decoded memory file two levels up and overlays the
events for that Device and dispatch. Host transfers have process-wide scope.
The detailed root report requires the default all-access capture with measured operands.

```bash
for records in "$view"/rank*/d*/chip_swimlane_records.json; do
    python -m simpler_setup.tools.swimlane_converter "$records"
done
python -m simpler_setup.tools.wse.memory_report "$view"
```

Use `--decode none` during launch to keep the raw streams and defer decoding.
A successful workload with complete stream envelopes writes `wse_capture_run.json`
with its capture ID and sync setting. Failed or interrupted launches keep a pending
marker and the decoder rejects their records. Earlier captures without a receipt can
still be decoded. Receipt checks establish run identity, while decoding validates
each record and reconciles the counters. A successful launch can be decoded again
if a later export fails.

The single-device report opens with the Host and the captured memory windows in a fixed grid.
Selecting a read or write draws an arrow in the direction the data moves. A local access
highlights its Core. The adjacent event details show the issuing PE, byte ranges and matched
kernel interval, with a link to the Perfetto trace from the same capture.
The overlap counter uses measured PTO call and DMA engine intervals in the selected
view. **Jump to peak** selects the first maximum and lists its participants.
Each call or request counts once on the half-open interval from begin to end,
including a transfer with several windows, two endpoints or disjoint rows.
Scalar accesses and Host copies have a single recording timestamp and contribute
no duration. A completed write appears in the placement view at the end of its
interval. The peak describes overlapping simulator operations; bus utilization
requires a timed interconnect model.

To inspect one PE within the exported task, run
`python -m simpler_setup.tools.wse.memory_report "$view" --core 6 --pe 3`.
Open `$view/wse_memory_report-core6-pe3.html` to replay that PE's accesses and
sync words alongside the recorded Host transfers. Placement reflects the writes
in this display. The underlying event file and Perfetto trace still cover the
exported task. For DMA, apply the Core/PE filter to the whole-run report to
inspect requests submitted by that PE.

For DMA, the collector observes a completed engine request. Its source read and destination write
share a request ID and completion timestamp. Row ranges exclude stride gaps, and transferred bytes
include every row. A home-GM source contributes to its GM domain's read traffic. A source in
another Core's SRAM contributes to remote reads. A push contributes a local read and a remote write.
The replay shows each DMA request from its measured engine start through completion and highlights the exact row ranges in both windows.
For an example with two issuers and a strided request, run
`tests.st.wse.host_build_graph.dma.test_dma_exchange` under the same launcher with `--sync`.
The swimlane can link a DMA notification to a PE's measured acquire when the PE observed a
value transition and the word has a unique publisher in the capture.

The example submits an SS on Core 2 and a synchronized Group on Cores 2 and 6.
Core 6 / PE 3 reads X on Core 2 with a 32-byte TLOAD and a 4-byte scalar
read. Core 2 / PE 2 writes the other Core's output with a strided TSTORE and
a scalar write. Both remote totals are 36 B. Check the measured byte ranges,
the untouched eight-byte gap and the issuing PE tracks with the workload's
acceptance commands.

```bash
python -m tests.st.wse.host_build_graph.memory_access.test_memory_access --verify-capture "$run_dir"
python -m tests.st.wse.host_build_graph.memory_access.test_memory_access --verify-operations "$run_dir"
```

For shared GM, capture both Devices in the same L3 run. This workload
writes a KV page through Device 0 and reads it through Device 1. For this
low-level launcher, set `DYNAMORIO_ROOT` to the unpacked AArch64 SDK and build
the client from the repository root:

```bash
cmake -S src/wse/platform/sim/memory_trace -B build/wse-memory-client \
    -DDynamoRIO_DIR="$DYNAMORIO_ROOT/cmake"
cmake --build build/wse-memory-client
run_dir=build/shared-gm-kv
case_module=tests.st.wse.host_build_graph.shared_gm.test_shared_gm
python -m simpler_setup.tools.wse.memory_capture \
    --drrun "$DYNAMORIO_ROOT/bin64/drrun" \
    --client build/wse-memory-client/libwse_memory_trace.so "$run_dir" -- \
    "$VIRTUAL_ENV/bin/python" -m "$case_module" "$run_dir" --devices 0 1
python -m simpler_setup.tools.wse.memory_report "$run_dir"
python -m "$case_module" "$run_dir" --devices 0 1 --verify-report
```

Open `wse_memory_report.html` for each domain's capacity, declared objects
and measured reads and writes by Host, PE or DMA engine. DMA traffic retains its requesting PE.
The SRAM table identifies the physical target Device and Core separately from
the issuer. A Device 3 read of Device 0 SRAM therefore appears alongside Device 4
GM reads without increasing GM traffic. Measured bytes count repeated accesses,
while touched ranges show their union. `wse_gm_layout.json` records these tables
under `sram_traffic` and `domains`. Declare the KV once with its
`gm_domain_id`, offset and length. Capacity and occupied ranges are counted
once per domain, while traffic includes each executed read or write.
Repeat with `--devices 3 4` in a fresh directory. In that run Device 4,
Core 2, PE 2 reads two distinct KV pages from offset 4096 in the same kernel.
Expect a 4096-byte `TLOAD` in GM 0 and another in GM 1, with 128 GiB total
capacity. For `--devices 1 3` the consumer reads one shared page, with 64 GiB
total capacity. Attribute traffic to the domain that owns the accessed
address and to the Device, Core and PE that issued it.

Use `--mode remote` for inter-Core SRAM and peer-domain GM reads and writes. Use `--mode all` to
include local, global and Host traffic and see how storage was populated.
The collector groups LINX `TLOAD`, `TSTORE`, `MGATHER` and `MSCATTER` transfers.
Masked and atomic indexed operations retain their instruction names, such as
`MGATHER_MASK` and `MSCATTER_ADD`. Other executed window accesses appear under **C++**.
Offline tools can also read `TSTORE_FP` from older WSE captures.

`--tile-detail semantic` (default) reports one Perfetto slice per selected
call. Each window and direction has an independent measured byte count and
a union of the byte ranges touched. An indexed read that visits one address
three times counts all three reads. An atomic scatter can have read and
write groups in the same slice. The JSON's `pto_call` joins those groups.
`operands` also keeps individual machine accesses with PC and timestamp.
`tile_only` reports footprints without measured totals or ordinary PE accesses.
The LINX collector derives these ranges from executed memory operands, including active lanes
of masked operations. Times and byte totals
refer to the instrumented CPU ELF execution.

For a workload that exercises dense, indexed and atomic transfers, replace the example
module in the capture command with
`tests.st.wse.host_build_graph.memory_access.test_mixed_access`.
Run its `--verify-capture` option against the output directory to check
local, remote and global attribution, repeated indices and ordinary traffic.

The caller can supply `memory_annotations.json` beside the capture. Each
region specifies `name`, `kind` (weight, activation, kv_cache or runtime_sync),
`memory` (local or global), byte `offset` and `bytes`; local regions include
`core_id`. Use `host_origin` for objects initially on the Host.
Optional `expected_remote_read_bytes` and `expected_remote_write_bytes` specify
application expectations. Without annotations, access classification and
measurement use the recorded windows directly.

The native collector handles scalar and NEON operands, atomic operations and
supported predicated SVE loads and stores. Unknown operand semantics, faults in
a PE kernel and incomplete raw records invalidate the capture. Private runtime
SRAM, PE temporaries and Host RAM outside the application windows are outside
its coverage. The observed order alone does not establish data readiness.
