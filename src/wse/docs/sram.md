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
uses its compiled spec to map the participating GM domains at distinct offsets
in the group's sparse backing file. The parent removes
the directory after all children have attached. Their mappings remain valid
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
For `device_ids=[3, 4]`, the same Host queries select GM 0 and GM 1.
Every child maps both domains during Worker startup. A deployment identifies a
KV page by its physical GM domain, byte offset, shape and element type. A WSE
Host orchestration resolves that location in the executing Device's address
space and passes it to the kernel as an ordinary Tensor.

```cpp
// On Device 4, read one 4 KiB page from Device 3's home GM.
uint32_t shape[] = {1024};
auto kv = rt_global_tensor(0, 4096, shape, 1, DataType::INT32);
task.add_input(kv);
```

The PE can issue a normal `TLOAD` from this input and another from the same
offset in its home GM. An inactive domain or a Tensor extending past its
domain's capacity fails during orchestration. Mapping establishes
addressability. For HBG dependency inference on overlapping ranges, resolve
one Tensor for the allocation and derive its views from that Tensor so they
share a buffer identity. The example waits for both producers to finish before
submitting the consumer.

Address arithmetic and copy offsets are in bytes. A derived address retains
its original window identity and available length. Copies must fit in that
window, including when the adjacent address belongs to another Core.
Application copies cannot write the runtime reservation. Layouts that need
object-level overlap checks must also track the offset and length of each
object placed within a window.

## Asynchronous DMA reads into local SRAM

At Worker initialization wsesim starts one DMA thread per configured Core.
All four PEs submit to their Core's engine. Each PE owns two descriptor slots
in the Core's runtime reserve. The SRAM report lists each pool as
`dma_descriptors` and gives the offset and size of the completion slots
in `sync_memory`. Engines sleep while idle and are joined before the Worker
releases its memory.

A kernel includes `wse/dma.h`. The source can be its Device's home GM or
another Core's application SRAM on the same Device. The destination is the
issuing Core's application SRAM. On Device 4, for example, a PE can prefetch
a KV page from GM 1. A DMA request using mapped GM 0 as its source is rejected
at submission. That page remains accessible to a direct `TLOAD`.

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

Calendar completion, Block joins and Group arrivals use words in the chip-shared
runtime sync range. Participating PEs independently read or update their
assigned words. Kernel authors can publish a value in the application sync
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
own task records. The Group arrival word belongs to chip-shared sync SRAM.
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

Build the client with the DynamoRIO SDK. Start a workload with the capture
launcher so it compiles the PE kernels with WSE instruction probes. An existing kernel
ELF needs to be rebuilt to expose those probes. The workload uses the ordinary
PTO calls and sets `enable_chip_swimlane` to its desired level for the same
submission. Use a fresh output directory.

```bash
cmake -S src/wse/platform/sim/memory_trace -B build/wse-memory-client \
    -DDynamoRIO_DIR="$DYNAMORIO_ROOT/cmake"
cmake --build build/wse-memory-client
run_dir=build/ss-group-memory
python -m simpler_setup.tools.wse.memory_capture --mode all \
    --drrun "$DYNAMORIO_ROOT/bin64/drrun" \
    --client build/wse-memory-client/libwse_memory_trace.so "$run_dir" -- \
    "$VIRTUAL_ENV/bin/python" -m tests.st.wse.host_build_graph.memory_access.test_memory_access "$run_dir"
python -m simpler_setup.tools.swimlane_converter "$run_dir/chip_swimlane_records.json"
python -m simpler_setup.tools.wse.memory_report "$run_dir"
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

Choose a fresh output directory and use task IDs from the recorded calendar
to export an offline replay. This command selects tasks 1 and 9.

```bash
python -m simpler_setup.tools.wse.memory_capture --task 1 --task 9 --output-dir "$view" "$run_dir"
```

The decoder verifies every raw record, writes whole-recording byte totals to
`$run_dir/memory_summary.json`, and exports the selected PE events, kernel sync
accesses and all captured Host transfers to `$view/memory_accesses.json`.
The view links to the original execution records and preserves the full calendar
and capture ID. `selected_tasks` records the acquisition filter when present.
`projected_tasks` lists the offline selection. A DMA completion without task
identity makes the task projection fail.

For a single Device, generate its Perfetto trace and memory replay in the view
root. The HTML replay requires an all-access capture.

```bash
python -m simpler_setup.tools.swimlane_converter "$view/chip_swimlane_records.json"
python -m simpler_setup.tools.wse.memory_report "$view"
```

For a local L3 Worker, the view root contains the shared GM report. Each
`rankN/dN` directory contains one dispatch's execution records. Run the
converter on each file to generate `merged_swimlane.json` beside it. The
converter finds the view's decoded memory file two levels up and overlays the
events for that Device and dispatch. Host transfers have process-wide scope.
The root GM report requires `--mode all` with measured operands.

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

For a large recording, export one PE's view with
`python -m simpler_setup.tools.wse.memory_report "$run_dir" --task 1 --core 2 --pe 3 -o "$run_dir/task1-core2-pe3.html"`.
The options select the displayed PE accesses and synchronization words after validation.
Host transfers remain visible as deployment context. Placement shows writes from those
displayed records. The capture-wide traffic totals, checks and original Perfetto trace
remain available. A Core/PE filter includes requests that PE submitted to DMA.
With a task filter, requests without a measured task identity stay out of the replay.

Pass `--task ID` to the **capture launcher** to record PE memory operands and synchronization
for specific calendar tasks. Repeat the option to select multiple IDs. Task IDs belong to the
submission's calendar and can repeat across submissions. In `--mode all`, Host transfers still
cover the whole device run. The launcher rejects requested IDs that never execute. The
`selected_tasks` field in the resolved capture and Perfetto memory metadata identifies the scope
of measured traffic; the PE execution tracks retain the full calendar. Comparisons against
whole-run expected byte counts and synchronization protocols require an unfiltered capture.
Task-filtered capture rejects DMA completions because they do not carry a task ID.

For DMA, the collector observes a completed engine request. Its source read and destination write
share a request ID and completion timestamp. Row ranges exclude stride gaps, and transferred bytes
include every row. A home-GM source contributes to its GM domain's read traffic. A source in
another Core's SRAM contributes to remote reads. The destination write is local in both cases.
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
writes a KV page through Device 0 and reads it through Device 1:

```bash
run_dir=build/shared-gm-kv
case_module=tests.st.wse.host_build_graph.shared_gm.test_shared_gm
python -m simpler_setup.tools.wse.memory_capture --mode all \
    --drrun "$DYNAMORIO_ROOT/bin64/drrun" \
    --client build/wse-memory-client/libwse_memory_trace.so "$run_dir" -- \
    "$VIRTUAL_ENV/bin/python" -m "$case_module" "$run_dir" --devices 0 1
python -m simpler_setup.tools.wse.memory_report "$run_dir"
python -m "$case_module" "$run_dir" --devices 0 1 --verify-report
```

Open `wse_memory_report.html` for each domain's capacity, declared objects
and measured reads and writes by Host, PE or DMA engine. DMA traffic retains its requesting PE.
`wse_gm_layout.json` contains the same figures. Declare the KV once with its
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
The collector groups five public PTO calls: `TLOAD`, `TSTORE`, `TSTORE_FP`,
`MGATHER` and `MSCATTER`. All CPU-supported overloads use the same boundary.
`TSTORE_FP` keeps its public name even though it dispatches the `TSTORE`
implementation. Other PTO APIs currently have no dedicated instruction
group. Their executed window accesses, like accesses from ordinary C++,
appear under **C++** unless a supported inner call owns them. An API that
only returns an event can produce zero data traffic.

`--tile-detail semantic` (default) reports one Perfetto slice per selected
call. Each window and direction has an independent measured byte count and
a union of the byte ranges touched. An indexed read that visits one address
three times counts all three reads. An atomic scatter can have read and
write groups in the same slice. The JSON's `pto_call` joins those groups.
`operands` also keeps individual machine accesses with PC and timestamp.
`tile_only` reports footprints without measured totals or ordinary PE accesses.
For a simple ND transfer it can use the declared footprint; for indexed or
other unrepresented layouts it derives the footprint from executed addresses.
The encoded footprint source distinguishes these cases. Times and byte totals
refer to the instrumented CPU ELF execution.

For a workload that exercises all five operations, replace the example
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
