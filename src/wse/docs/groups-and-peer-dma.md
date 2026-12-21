# In-kernel groups and peer SRAM DMA

The default Device has 144 Cores. Explicit Groups can span these Cores,
and a Block group covers the participating PEs of one Block. DMA can use
home GM and other Cores' application SRAM. Cross-Device Groups and peer
SRAM examples in this document require the
[shared-domain test model](../../../tests/st/wse/configs/README.md).
Group synchronization does not move payload data or make peer SRAM addressable.

## Eight IDs per Device and membership

`wse/group.h` defines `WSE_GROUP_COUNT` as **8 per physical Device**.
D0, D1, D2 and D3 each own independent IDs **0 through 7**. A same-domain
cross-Device Group reserves its ID on every participating physical Device and
points those leases at one shared barrier instance. Independent local Groups and
Groups on disjoint Device sets may use the same ID concurrently. Group resources
are scoped to the Worker session and actual configured GM domain; child indexes
never select a physical domain. Cross-domain Group membership is rejected even
when an application has mapped another domain's GM.

Orchestration defines an ordered list of `(device_id, core_id, pe_id)` members.
The position determines `Group::rank()`; `size()` counts participating PEs.
Physical device IDs must not be confused with child worker indexes. Declaration
order is preserved even when the Worker's configured device list is reversed.
All selected members must execute the same sequence of barriers.

A `BlockGroup` covers the current Block's selected PEs on one Core and uses no
Device Group ID. Its rank follows the explicit PE list order. Four independent
cross-Core PE lanes consume four Device Group IDs; two such lane families consume all
eight. A barrier containing every selected PE across several Cores can use one ID.
Those semantics are different: independent lanes are never silently merged into
one wider barrier, and there are no hidden extra per-PE system group IDs.

IDs are leased to a collective invocation through physical completion and cleanup.
Only then may an ID be reused with different members. Epochs and repeated handle
initialization do not allocate or free IDs. Invalid IDs and live conflicting
leases fail rather than falling back to another group.

## Orchestration declares and binds groups

Include `orchestration_api.h` and declare membership before submitting the kernel:

```cpp
const auto device = rt_wse_device_id();
rt_define_wse_group(0, {{device, 2, 0}, {device, 2, 1}});

CoreTaskArgs task;
task.add_inout(args.tensor(0).ref());
task.add_output(args.tensor(1).ref());
WseLaunchSpec launch;
launch.placement = {{2, {0, 1}}};
launch.group_ids = {0};
rt_submit_wse_task(0, task, launch);
```

Each participating Device declares the same complete ordered membership of its Group. The runtime captures definitions and launch bindings by value. It
rejects duplicates, unknown devices, missing PE bindings and conflicting lists.
`rt_wse_device_id()` returns the executing device's physical ID.

For a same-domain cross-Device Group, D0 and D3 both define
`{{0, 2, 2}, {0, 2, 3}, {3, 2, 2}, {3, 2, 3}}` and place their own Core2.PE2/PE3.
Submit them in one L3 `submit_next_level_group`. A D4 ordinary call may join the
submission without joining this barrier. The executable example and admission
negative cases are in `groups/test_domain_groups.py`; all payload checks use real
native in-core tasks. Source dimensions and rank ordering remain caller choices.

For four independent lanes, use four IDs and select all four PEs in the launch:

```cpp
for (uint32_t pe = 0; pe < 4; ++pe) {
    std::vector<wse::GroupMember> members;
    for (uint32_t core = 0; core < 16; ++core)
        members.push_back({uint32_t(rt_wse_device_id()), core, pe});
    rt_define_wse_group(pe, members);
}
// Configure per-Core placement and arguments as usual.
launch.thread_num = 4;
launch.group_ids = {0, 1, 2, 3};
```

This binds sixteen local Cores on each participating Device. Operators split
logical owners between Devices first, then define local member order. Host
dependencies coordinate inter-Device publication, consumption and buffer reuse.

At L3 submit participating chip calls together through the existing
`submit_next_level_group`. Its provenance supplies one invocation identity to
child prepares. Python does not define member sets or split the original kernel.
Do not put producer-completion edges between members of this same invocation.

## In-core initialization and reusable barriers

The kernel binds the group defined by orchestration:

```cpp
#include <wse/group.h>
#include <wse/pipe_sync.h>

extern "C" void kernel_entry(int64_t *args) {
    auto block = wse::init_block_group(args);
    auto lane = wse::init_group(args, get_pe_id());
    // IDs 0-3 must have been defined and bound for the corresponding PE lanes.
    prepare_local_slice();
    pipe_sync();
    block.sync();
    lane.sync();
    consume_ready_data();
    pipe_sync();
    lane.sync();
    block.sync();
}
```

The math calls are placeholders; the actual single-entry test is in
`tests/st/wse/host_build_graph/groups/kernels/lanes.cpp`. Its quantized workload
substitute is a deterministic integer reduction for checking synchronization.
No kernel return or second launch occurs at any of those barriers.

`init_group(args, id)` is local and idempotent. It verifies the current task's
binding and physical membership without resetting counters. Multiple handles for
the same member share epoch state. `Group` provides `id`, `rank`, `size`, `member`
and `sync`; `BlockGroup` provides `rank`, `size` and `sync`. Handles belong to the
current kernel invocation and must not escape it.

Every `sync()` publishes that member's next epoch, then waits until all members
have reached it. Monotonic epochs permit a fast member to enter the next barrier
while a slow member is leaving the preceding one. Member state is reset only for
a new drained invocation. The backend uses the same reusable epoch primitive
for explicit Groups, Block barriers and runtime `sync_start`. Explicit Groups
retain process-shared control storage; local barriers use selected-PE state.
The runtime start cohort includes every selected PE of every placed Block in
the task and consumes no public Group ID. The calendar lock is released before
blocking, so a late PE can finish earlier work and join that cohort. The runtime
waits for each selected PE to arrive or for the run to abort. Application sync
SRAM remains available for address-based dependencies and notifications.

A barrier establishes release/acquire visibility for participating writes. Finish
relevant PTO pipelines before arrival. If readiness depends on an existing DMA,
call `dma_wait` first: `sync()` does not implicitly complete outstanding DMA.
The final barrier protecting a producer buffer must follow all relevant reads.

## Admission, errors and current scope

Every Device in a grouped submission, including ordinary SS calls with no Group
bindings, registers before Host orchestration and must finish validation, PE-image
admission and input staging before any submitted kernel launches. An invalid placement or local member list
aborts that whole submission. Before releasing any peer, including ordinary SS
calls, admission also verifies that every physical Device named by each Group has
prepared the matching ordered binding. Same-domain SRAM payloads may be accessed
directly; a Group does not bind those data operands or replace reuse dependencies.
The backend carries services in GlobalContext and current task/Block/PE
bindings in LocalContext. It verifies actual placements rather than assuming all
configured Cores execute the same kernel.

Admission records are separate from per-Device Group leases and track each
submitted Device without a fixed participant bitmask. Successful records are
removed after every local prepare acknowledges completion, including mixed
Group/ordinary submissions. Failed records remain until all expected prepares
acknowledge them, so a late peer cannot admit an already failed invocation.

### Multiple native tasks in one submission

Define a Group once and bind its ID in each participating launch. Two
independently ready tasks on distinct Cores can each place part of the ordered
membership. Their PEs advance one shared barrier round. No task may wait for
completion of another task needed by that same round.

For a later stage, use `set_dependencies` with all prior producers. Reusing the
same declaration continues its epochs. To change a Device-local membership,
call `rt_define_wse_group` again before submitting the later task. The earlier
tasks retain their original declaration. The new generation can use the same
ID only after all previous members depart. A cross-Device Group keeps a single
ordered declaration per submission across its participating Devices.

See `tests/st/wse/host_build_graph/groups/kernels/shared_tasks_orch.cpp` for
two tasks sharing Group 0 and a third task depending on both. Group launches
still reject predicates and Graph recording.

A member exception aborts the invocation's groups and wakes peer waiters. A member
returning before a required later round wakes peers waiting for that member.
Explicit in-kernel barriers retain a 15-second diagnostic for divergent calls.
Host preparation and runtime startup can wait longer for a live participant. Process-shared control-mutex owner death is
reported on supported Linux hosts. Incomplete local prepare never publishes ready.

`wse_group_error.txt` records local admission errors when an output prefix is set;
member errors also remain in the original process error output. Group error paths
retain raw synchronization records rather than manufacturing successful releases.

## Observation and DMA

With `--enable-sync-trace`, each dispatch creates an exclusive
`wse_barriers.*.jsonl` file. The PE recording lists its files in
`metadata.barrier_files` so repeated descriptors can share a directory. Records retain Worker owner, run, dispatch, pipeline generation, task,
Group binding/generation, root Device, participating Device count, barrier round,
logical rank and physical Device/Core/PE. Cross-Device records join by common parent
invocation and barrier instance, while each member retains its own dispatch/kernel
identity. The merged export validates member kernels before adding shared-round
flows; `metadata.domain_barrier_evidence` reports their completeness.
In an L2 capture that reuses one output directory, each dispatch retains its
chip recording and the usual `chip_swimlane_records.json` points to the most
recent one. The exporter joins the dispatches from that capture.
Actual kernel boundaries, runtime-start waits and Block/Group arrivals/releases
are recorded independently of the chip swimlane level. Sync SRAM word capture
and DMA notifications remain supported.

The existing `--enable-sync-trace` control adds this evidence to
`merged_swimlane.json`, including when chip swimlane recording is off. Waits share
the actual kernel's physical PE track. Startup waits precede entry; Block/Group
waits lie inside that same dispatch's kernel. `last_arrival` identifies the final
PE and release flows originate there. A missing release, unfinished kernel or
different run/dispatch identity produces `incomplete` or `mismatched` diagnostics
and retains available evidence without inventing successful barrier flows.

Render one successful grouped run, including all its device directories:

```sh
python -m simpler_setup.tools.wse.group_trace RUN_DIRECTORY groups.perfetto.json
```

The converter validates ordered membership, every rank's arrival/release and the
matching immutable dispatch/kernel identity. It renders physical Device/Core/PE
lanes, actual kernel intervals, barrier waits and flows from the last arrival to
released members. Inspect `metadata.status` and `metadata.diagnostics` before
treating a recording as complete; aborted/incomplete captures retain their raw records.
All times use the functional simulator's Host monotonic clock, not hardware cycles.

Partition work before defining ordered Group membership. Concurrent peers can
synchronize in a declared same-domain Group. Separate task phases use completion
dependencies. In either case, bind the actual source Tensor and retain it through
the last read. Use a direct PTO load when the consumer needs no local staging.

[Peer DMA](sram.md#asynchronous-dma-pulls-and-pushes) supports producer pushes and
consumer pulls. The issuer waits for completion and releases its event slot.
For a push, synchronize with the consumer before it reads the destination. See the
[implementation status](groups-and-peer-dma-implementation.md).

## Native LINX execution and local store ordering

WSE kernels use private native LINX tiles. The loader binds the kernel image's
LINX PE index to the physical WSE PE before invoking the entry, including
noncontiguous selections such as PEs 1 and 3. System-group rank and BlockGroup
rank follow their declared member order independently of that physical index.

LINX CPU loads, stores and arithmetic execute inline. `wse/pipe_sync.h` orders
completed stores before scalar consumption or publication with a sequentially
consistent CPU fence. Peer rendezvous and payload lifetime still use the
explicit WSE Group/BlockGroup and DMA wait/release/acknowledgement protocol.

`groups/test_linx_collective.py` checks actual private LINX matrix/vector
operations on four Devices, Cores 2/6 and PEs 1/3, with remapped child indices,
three invocations through the same buffers and empty PE work. A producer
publishes a matrix to shared GM in a producer dispatch. Host completion orders
the consumer dispatch, which pulls the data by DMA into its own Local SRAM.
Device-local Groups synchronize local PEs; Host completion gates buffer reuse.
`memory_access/test_masked_access.py` checks disabled invalid indices and
repeated active gather/scatter lanes: measured traffic preserves repeats while
the unique footprint retains its holes.
