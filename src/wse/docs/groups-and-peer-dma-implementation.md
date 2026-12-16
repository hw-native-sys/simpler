# Group implementation status and deferred DMA work

The implemented contract is [in-kernel groups](groups-and-peer-dma.md).
Direct DMA from another Device's Local SRAM is deferred. Publication to shared
GM followed by DMA into the consumer's own Local SRAM is supported.

## Feature summary

Each physical Device owns eight independent Group IDs 0–7. GM-domain sharing
does not merge their namespaces: a Group containing both Device0 and Device3
is invalid, while each Device may concurrently use its own ID 0. This Device-local
contract determines admission, control storage and kernel membership.

Whole submissions validate every participating Device before releasing any
kernel, including ordinary SS peers. Runtime start cohorts, Block barriers and
explicit Groups share a reusable epoch protocol without per-round sync words.
Sync SRAM remains available for ordinary address-based dependencies and DMA
notifications.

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
| Public API | `src/wse/platform/include/wse/{group.h,group_types.h}` | Eight IDs per physical Device, explicit initialization, rank/member queries, reusable Group and local BlockGroup barriers. |
| Orchestration | `src/wse/runtime/host_build_graph/common/{orchestration_api.h,launch_spec.h}`; `host/{submission.h,submission.cpp}` | Declare ordered physical members, bind group IDs to placed launches, reject invalid definitions and Graph recording. |
| Graph image | `src/wse/runtime/host_build_graph/{runtime/launch.h,host/runtime_maker.cpp}` | Capture group plans/member tables with image-relative offsets and per-Block masks. |
| Device identity | `src/wse/platform/sim/host/host_runner.cpp`; WSE runtime maker | Supply the real physical device ID to orchestration without assuming child index equality. |
| System service | `src/wse/platform/sim/host/group_service.{h,cpp}`; `sram_storage.h` | Retain the startup device mapping; initialize collective control storage on admission; lease eight Device-local IDs with immutable membership/generation. |
| Admission/lifecycle | `src/wse/platform/sim/host/{device_runner.h,device_runner.cpp,host_runner.h,runtime_api.cpp}` | Reuse existing parent task-group provenance; publish ready after local image admission; wait for all peers before launch; abort and drain before reuse. |
| PE execution | `src/wse/runtime/host_build_graph/{common/global_context.h,common/intrinsic.h,runtime/sram_layout.h,pe/pe_executor.cpp}` | Bind the executing task's group mask and selected-PE BlockGroup; retain barriers within the same entry; fan out failures to waiters. |
| Observation | `src/wse/platform/sim/host/barrier_trace.h`; `simpler_setup/tools/wse/{barrier_records.py,group_trace.py,capture_export.py}` | Dispatch-owned runtime/Block/Group records, sync-only integration and Device/Core/PE Perfetto evidence. |
| Build/tests | WSE Host CMake; `tests/st/wse/host_build_graph/groups/` | Build the service and exercise native compiled orchestration and in-core kernels. |

No generic Python task-submission interface, A3/A5 runtime, kernel-lib source or
PTO instruction implementation is modified for this feature. WSE user kernels,
Host runtime and PE runtime must be rebuilt together after their context ABI changes.

## Resource and failure behavior

Each Device control image has exactly eight slot headers and member storage sized
from its configured Core/PE topology. GM sharing does not merge Group namespaces. It is simulator control metadata, not an
application GM payload. A slot's owner is the parent Worker incarnation, run and
grouped task; each lease has a monotonically increasing generation. Initialization
of an in-core handle performs no allocation, membership change or counter reset.

Admission compares complete definitions, validates each local member's unique
selected-PE placement and rejects multiple collective-bearing kernel tasks per
device invocation. All requested definitions are checked under the shared control
mutex. Participants publish ready only after local PE-image validation succeeds.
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
Explicit in-kernel barriers have a 15-second diagnostic for divergent calls.
Host admission and runtime startup wait for a healthy participant or cancellation. ID release requires physical execution and context cleanup. Per-parent
failure storage survives until all submitted participants finish preparation;
unrelated invocations can reuse the eight leases without erasing that failure.
Cleanup matches the lease generation and backing-file identity. Diagnostic output
failures do not reject collectives, and abort wakes peers before writing traces.

Worker submission identity is forwarded even with a default `CallConfig`;
sidecars remain diagnostic-only. Closing a device drains its active run before
releasing the service. Rebinding uses the current device-group mapping. Ordinary
workloads do not allocate collective storage or inherit its 32-device mask limit.

A Device submission may contain several Group-bearing tasks. Each launch captures
the current declaration indices; the immutable image stores their ordered member
tables. Cooperating tasks share a declaration and a single physical barrier epoch.
A task ID identifies evidence and bindings, not an exclusive Group allocation.
Later declarations can reuse an ID after prior members depart. No task-count or
DAG conflict admission rule serializes otherwise independent kernels. The eight
physical slots, Device scope, member validation, cancellation and cleanup remain
unchanged. Each PE's remaining bindings distinguish a future task using the same
declaration from a permanently departed member.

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

Tests cover two/four Devices with independent IDs, all eight IDs on one Device, one group containing all selected
PEs, repeated in-kernel epochs, independent PE lanes combined with local Block
barriers, reversed device ordering and ID reuse across submissions. Negative
checks name duplicate/conflicting membership, an out-of-range ninth ID, missing
PE placement, unknown devices and a real injected member exception. Error checks
retain the actual originating diagnostic rather than accepting any exception.

The integer reduction kernels prove publication and reuse with three or ten
input generations; they do not claim to be full operator migrations. Their actual
kernel/arrival/release records also drive the Perfetto converter's completeness
and ordering checks. Existing calendar, placement and sync-SRAM tests supply
regression coverage. The output bundle records the exact executed checks.

## Deferred work

Peer-Device SRAM payload mapping and peer DMA remain unimplemented. They require
orchestration-owned read exports, bounded references carrying device/Core/export
identity and lease generation, peer mapping resolution, source-range validation,
DMA descriptor/port changes, source-read lifetime leases, cancellation/drain and
physical source-owner memory capture. Existing DMA is unchanged.

Subsequent independent migrations of WO and window kernels should use this
Group/BlockGroup API while retaining original entry boundaries, barrier positions,
rank order, numeric conversion points and required replicas. Shared GM with
supported local DMA can carry payloads until peer SRAM transport is implemented.
The migration must not claim direct peer SRAM movement or replace the original
collective with final-owner-only reduction.
