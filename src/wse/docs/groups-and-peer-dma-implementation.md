# Group implementation and peer DMA

The implemented contract is [in-kernel groups](groups-and-peer-dma.md).
The consumer can pull directly from same-domain peer SRAM. Existing applications
can still publish to home GM and pull from that GM into Local SRAM.

## Feature summary

Each Device has four regions of 16 local slots and eight cross-region slots. The application declares
`GroupMember{core_id, pe_id}`. The orchestration wrapper adds the executing
Device ID to form each `GroupEndpoint` in the launch image. Admission and DFX
retain physical ownership. The kernel receives the complete physical endpoint
from `member(rank)`. The [shared-domain test model](../../../tests/st/wse/configs/README.md)
exercises `rt_define_wse_domain_group` on all participating Devices.

Whole submissions validate every participating Device before releasing any
kernel, including ordinary SS peers. Runtime start cohorts, Block barriers and
explicit Groups share a reusable epoch protocol without per-round sync words.
Sync SRAM remains available for ordinary address-based dependencies.

After each copy, a notified DMA adds the payload bytes written to the
receiving Core's counter. A raw counter occupies a word in that Core's
application SRAM. For a destination on the same Device, a registered
[kernel sync key](collectives.md#combining-dma-and-sa-on-one-counter) can
select the Core's Sync Agent (SA) counter. DMA leaves the key's memory untouched.

The existing sync-only DFX control records actual startup, Block and Group
arrivals/releases with exact dispatch and kernel identities. Exclusive
per-dispatch files preserve shared-prefix captures. The merged swimlane uses
Device/Core/PE tracks, identifies the last arrival and reports incomplete or
mismatched evidence without implying a successful release.

The four-Device native LINX example publishes to shared GM, completes its
producer dispatches, and explicitly DMA-loads into each consumer's own Local
SRAM. It demonstrates this transport protocol, not direct peer-Device SRAM DMA
or hardware cycle accuracy.

## Implemented paths

| Area | Files relative to this checkout | Behavior |
| ---- | ------------------------------- | -------- |
| Public API | `src/wse/platform/include/wse/{group.h,group_types.h}` | Logical IDs 0–71, explicit initialization, rank/member queries, reusable Group and local BlockGroup barriers. |
| Orchestration | `src/wse/runtime/host_build_graph/common/{orchestration_api.h,launch_spec.h}`; `host/{submission.h,submission.cpp}` | Declare ordered physical members, bind group IDs to placed launches, reject invalid definitions and Graph recording. |
| Graph image | `src/wse/runtime/host_build_graph/{runtime/launch.h,host/runtime_maker.cpp}` | Capture group plans/member tables with image-relative offsets, per-task declaration indices and per-Block binding counts. |
| Device identity | `src/wse/platform/sim/host/host_runner.cpp`; WSE runtime maker | Supply the real physical device ID to orchestration without assuming child index equality. |
| System service | `src/wse/platform/sim/host/group_service.{h,cpp}`; `sram_storage.h` | Retain the startup device mapping; initialize collective control storage on admission; lease physical slots with immutable membership per generation. |
| Admission/lifecycle | `src/wse/platform/sim/host/{device_runner.h,device_runner.cpp,host_runner.h,runtime_api.cpp}` | Reuse existing parent task-group provenance; publish ready after local image admission; wait for all peers before launch; abort and drain before reuse. |
| PE execution | `src/wse/runtime/host_build_graph/{common/global_context.h,common/intrinsic.h,runtime/sram_layout.h,pe/pe_executor.cpp}` | Bind the executing task's Group bindings and selected-PE BlockGroup; retain barriers within the same entry; fan out failures to waiters. |
| Observation | `src/wse/platform/sim/host/barrier_trace.h`; `simpler_setup/tools/wse/{barrier_records.py,group_trace.py,capture_export.py}` | Dispatch-owned runtime/Block/Group records, sync-only integration and Device/Core/PE Perfetto evidence. |
| Build/tests | WSE Host CMake; `tests/st/wse/host_build_graph/groups/` | Build the service and exercise native compiled orchestration and in-core kernels. |

No generic Python task-submission interface, A3/A5 runtime, kernel-lib source or
PTO instruction implementation is modified for this feature. WSE user kernels,
Host runtime and PE runtime must be rebuilt together after their context ABI changes.

## Resource and failure behavior

During Host calendar construction, each distinct declaration enters the pool
selected by its members. A slot covers a chain of declarations ordered by
task completion. The planner matches each declaration to at most one later
declaration whose users all wait for every earlier user. Reassigning matches
avoids rejecting a valid placement when several users can reuse the same
slot. The service checks the physical slot against the members and tracks
each lease by slot. Kernels still look up their logical ID under the current
task. Barrier generations belong to slots, so trace correlation includes the
physical slot as well as the logical ID.

Each domain control image has 72 resources per active Device and member
storage sized from the actual domain Core/PE topology. This is simulator control
metadata, not application GM payload. A root lease owns the parent Worker
incarnation, run and grouped task, plus a monotonically increasing generation.
Aliases preserve their own generation counters and refer to the root generation.
Initialization of an in-core handle does not allocate, change membership or reset
epochs. Robust-mutex owner death aborts only the owning invocation's roots.
Each joined Device lease retains its process identity. Service admission, barrier
and cleanup paths detect exited participants, including unreaped processes, and
fail and wake only affected instances. A confirmed dead participant retires its
own join; surviving participants still drain before generation-matched leases
are reusable. An idle blocked waiter retains the existing bounded deadline;
there is no separate process-monitor thread.
Barrier rounds inspect only their own root's participants, while admission and
cleanup sweep the domain leases. Independent Device-local Groups therefore do
not trigger peer-process probes on every local synchronization round.

Admission compares complete definitions and validates each local member's
selected-PE placement across the tasks bound to its declaration.
All requested definitions are checked under the shared control
mutex. Participants publish ready only after local PE-image validation succeeds. Shared
invocation contracts count prepared Device bindings for every barrier instance.
The final admission participant validates all contracts before any Device starts,
so an ordinary peer cannot outrun a missing collective binding. Failed admission
propagates to the root leases and permits a clean subsequent invocation.
A failed local prepare aborts the whole submission. The separate parent admission
record includes ordinary SS participants and releases no kernels until every
submitted Device is ready; local Group readiness alone is insufficient.

Reusable barriers share the epoch protocol in `wse/host/barrier.h`. Explicit Groups
use process-shared synchronization; local Block barriers use one selected-PE state
per logical Block, including nonconsecutive/reordered PE selections. Runtime
`sync_start` uses that same primitive over every selected PE of the task, releases
the calendar lock before blocking and consumes no public Group ID or sync word.
Each Device owns its barrier state and process-local service ports.

Waiters are awakened on member exceptions, abandoned preparation and local abort.
A PE that returns before a required round wakes its peers with an error.
Explicit in-kernel barriers and blocking DMA notification waits in tasks bound
to a Group have a 15-second deadline. A missing notification raises a PE error
and aborts the run even when the peer exits without reporting a failure.
Host admission and runtime startup wait for a healthy participant or cancellation. ID release requires physical execution and context cleanup. Per-parent
failure storage survives until all submitted participants finish preparation;
unrelated invocations can reuse the leases without erasing that failure.
Cleanup matches the lease generation and backing-file identity. Diagnostic output
failures do not reject collectives, and abort wakes peers before writing traces.

Worker submission identity is forwarded even with a default `CallConfig`;
sidecars remain diagnostic-only. Closing a device drains its active run before
releasing the service. Rebinding uses the current device-group mapping. Ordinary
workloads do not allocate collective storage or inherit its 32-device mask limit.

Each node captures its declaration indices under the launch lock. Group operations
look up the declaration by task and ID. Local member departures count remaining
placements across tasks, so a member can participate again in a later stage.
The last departure makes a missing future arrival an error. A Device-local
redefinition reuses the leased slot only after previous members depart.
The internal multi-Device tests use one jointly admitted ordered list.

Admission checks for shared Cores and task dependency paths among local
participants in the same use of a declaration. Applications must still match
the barrier sequence on all PEs and avoid circular waits across Groups.
Trace conversion joins arrivals across tasks by binding generation and epoch,
then checks each release against its own dispatch, task, Block and physical PE.

## Closed checks and reproduction

Activate the checkout's own venv and rebuild the WSE package offline using the
available compiler/dependencies:

```sh
. .venv/bin/activate
python -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings=build.targets=build_package_wsesim -e .
python -m pytest tests/st/wse/host_build_graph/groups --platform wsesim --manual include \
  --require-pto-isa -q
```

Tests cover same-domain cross-Device four-PE barriers, independent IDs, all 72 slots on one Device, one group containing all selected
PEs, repeated in-kernel epochs, independent PE lanes combined with local Block
barriers, reversed device ordering and ID reuse across submissions. Negative
checks name duplicate/conflicting membership, an out-of-range ninth ID, missing
PE placement, cross-domain membership, missing remote bindings, ordered-list conflicts, unknown devices and a real injected member exception. Error checks
retain the actual originating diagnostic rather than accepting any exception.

The integer reduction kernels prove publication and reuse with three or ten
input generations; they do not claim to be full operator migrations. Their actual
kernel/arrival/release records also drive the Perfetto converter's completeness
and ordering checks. Existing calendar, placement and sync-SRAM tests supply
regression coverage. The output bundle records the exact executed checks.

## Direct peer DMA checks

The [DMA engine tests](../../../tests/ut/py/wse/dma_engine_check.cpp) cover
cross-Device pushes and pulls in one GM domain and reject transfers outside it.
The [lifetime test](../../../tests/st/wse/host_build_graph/dma/test_dma_lifetime.py)
holds the producer through a delayed copy and a timed-out wait.

In the [single-Device push test](../../../tests/st/wse/host_build_graph/dma/test_dma_exchange.py),
Core 0 pushes four rows to Core 29. The receiving PE acquires the notification,
checks every row and padding element, then acknowledges consumption before
the sender releases its slots. Imported GM and SRAM outside the issuing Device's GM domain
are invalid DMA sources. Same-domain peer SRAM is a valid source. See [the SRAM contract](sram.md#asynchronous-dma-pulls-and-pushes).
