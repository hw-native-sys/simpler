# Cache Coherency (GM ↔ AICore/AICPU)

This page is the authoritative reference for **when to insert a cache
operation** on Ascend onboard hardware. The coherency model differs
between chip generations supported in this repo: a2a3 requires AICPU
cache maintenance for host-DMA and SDMA-published GM, while a5 GM
accesses need no AICPU-side cache clean or invalidate. Completion and
ordering remain explicit on both architectures.
Cycle costs and a few code-path examples below are sampled on a2a3
unless stated otherwise. Misapplying these rules either leaks stale data
(correctness bug) or burns a `dsb sy` per record on a hot path (perf
bug — see PR #863 lineage). Read it before touching any code that
writes `dc civac`, `dc cvac`, `cache_invalidate_range`, or any `dcci`
on AICore.

## Who shares GM, and with what consistency

GM (HBM) is read and written by several parties on Ascend onboard. Their
relationship to **AICPU's data cache** is **not symmetric** on a2a3,
and a5 has a stronger DMA/HBM coherency model:

| Writer | a2a3: AICPU sees write automatically? | a2a3: AICPU must invalidate before read? | a5: AICPU must invalidate before read? |
| ------ | ------------------------------------- | ---------------------------------------- | -------------------------------------- |
| AICPU itself | Yes (own cache) | No | No |
| **AICore** (AIC / AIV / MIX) | **Yes** | **No** | **No** |
| Host DMA (`rtMemcpy` from host RAM) | No | **Yes** | **No** |
| SDMA engine (device-side DMA) | No (assumed) | **Yes** | **No** |
| Device writes to RDMA completion records (CQEs) | Conservatively treated as non-coherent for A3 IN_DIE | **Yes** | **No** |
| Device writes to URMA completion records (CQEs) | N/A (unsupported) | N/A (unsupported) | **No** |

A3 TMR and HBG share the IN_DIE RDMA backend. The AICPU consumer
invalidates each cache line before acquire-loading workspace metadata and CQEs,
then writes back successful CQ/SQ tails, using the AICore/AICPU coherence contract
for shared producer/consumer control memory. NIC doorbells use ordered volatile
MMIO stores without atomics or cache maintenance. AIV only posts WQEs and never
calls the provider's CQ-draining `Progress/Wait/Test` path. This is a
conservative implementation policy, not a measured A3 NIC coherency guarantee.
CQE atomic publication and reuse still require A3 hardware acceptance. URMA
remains A5-only.

These are AICPU-side data-cache rules, not instructions to flush an
AICore L2 cache. The AICPU cache can contain an old copy of a GM address;
a non-coherent DMA update changes HBM without invalidating that copy.
An AICPU load can then return the old value even after the DMA has finished.
The maintenance decision follows the writer and architecture, not the
name of the copy API or whether the address happens to be in HBM.

**Basis: project architecture premises, clarified in #2745.** The owner
confirmed that A5 requires no AICPU-side GM cache maintenance, including
Host DMA, SDMA and communication completion reads, and that completed
AICPU GM writes are visible to consumers without an additional clean.
The a2a3 Host DMA path and conservative SDMA invalidation remain intact.
These are project-supplied architecture facts, not vendor specifications
or new silicon measurements. They do not establish ordering, atomicity,
writer ownership or safe reuse by themselves.

Likewise, **AICore's own cache is non-coherent with GM** in the other
direction: AICore-side writes stay in its data cache until explicitly
pushed out with `dcci`. AICPU writes that AICore needs to see follow a
mirror of this table (AICore must `dcci` to invalidate before reading
host- or AICPU-written GM) — except where the AICore reads with a
bypass load, for which see
[the AICPU → AICore section](#the-aicpu-to-aicore-path-for-one-access-shape-the-a2a3-teardown-gate).

The rest of this doc fills in why each row of the table is what it is,
and what code lives on each side.

## A5 Scalar scheduling premises

For A5 scheduler design, apply the project's
[seven hardware and scheduling premises](../zh-cn/design/a5-hbg-graph-task/build-execute-separation.md#a5-hardware-principles).
These are owner-supplied design premises dated 2026-11-16, not new measurements
or vendor latency guarantees. They supplement the AICPU coherency policy above;
they do not change the a2a3 observations below.

Under this model, AICore `ld_dev/st_dev` bypass Scalar DCache but use L2;
atomic operations bypass caches and use the HBM atomic path. Both GM reads
and writes can serialize under same-address concurrency. Dynamic task claims
still require atomic arbitration: distribute independent claims across
**128 B L2-side isolation units**, not adjacent 64 B DCache lines. Read-only
payload layout and DCache maintenance need not use that larger granularity.

Neither access family is ordered by the SoC interconnect. Use explicit DSB
at actual same-core dependency boundaries, including dependent atomic operations.
An RMW result proves arbitration, not publication of other addresses; a C++
memory-order parameter is not evidence of a native AICore barrier. Reliable
`ld_dev` observations do not need a second FAA(0) confirmation. Single-writer
signals can use `st_dev` when they need neither RMW nor an indivisible atomic
state transition. Add DSB only for an actual same-core ordering dependency,
not merely because another core will receive the notification; notification
arrival itself is asynchronous. Multi-writer claims and contributions still
need RMW. Dirty cached writeback
must not overwrite either kind of control signal.

STARS event/notify SRAM is the preferred future generic Wait backend under
these premises. Its roughly four-cycle contention cost does not imply unlimited
ingress bandwidth: empty polling needs `nop` rate limiting. Event ownership,
initialization, early notifications, reuse and release must be defined before
integration; neither event readiness nor DSB replaces consumer payload visibility.
Mapped SPR registers are not a generic event pool without allocation and release
management. Existing fixed-role register protocols do not supply that facility.

## Cache primitives and barriers

| Primitive | Side | Purpose | Cost (rough, a2a3 / DAV_3510) |
| --------- | ---- | ------- | ----------------------------- |
| `dcci` (`__attribute__((aicore))` intrinsic) | AICore | Push a cache line out to GM (clean+invalidate). Required after AICore stores that AICPU or peer AICore must read. | 1 cache line per call + a following `dsb` to commit ordering. |
| `cache_invalidate_range(addr, size)` (`src/common/platform/include/aicpu/cache_maintenance.h`) | AICPU | a2a3 onboard: `dc civac` over whole cache lines plus completion barriers. Required before reading GM published by a **non-coherent writer** (Host DMA, conservative SDMA). A5 onboard and sim implementations are empty, with no cache operations or barriers. | a2a3: line count plus the completion barrier; `dsb sy` can dominate. |
| `cache_flush_range(addr, size)` | AICPU | a2a3 onboard: `dc cvac` plus completion barriers. A5 onboard and sim implementations are empty, with no cache operations or barriers. | a2a3: line count plus the completion barrier. |

`dc civac` means **clean and invalidate to the Point of Coherency**,
not pure invalidation: it can write dirty bytes back. The existing platform
build selects separate a2a3 onboard, A5 onboard and common sim source files.
Only a2a3 performs cache-line operations and their completion sequence
`dsb sy; isb` for nonempty ranges; zero-length ranges return immediately.
Callers, including shared Region and diagnostic code, express protocol
ordering through explicit `rmb()`/`wmb()` or their existing acquire/release
operations. A cache call supplies no ordering on A5 or sim.

Removing a cache call does not automatically require a replacement barrier.
Scalar completion polling and diagnostic snapshots do not consume a payload
published by the observed counter; their existing completion/dispatch protocols
provide the hand-off. Region notifications do publish payload for a following
read, so their stores use release and observations use acquire. The run-terminal
record is read after kernel completion with its slot reserved, so it needs no
additional A5 publication barrier. An error flag followed by reads of its error
details needs read ordering at that consumption point, not on every status poll.

`cache_invalidate_range` is the protocol-correct primitive for the
**host-DMA → AICPU** case on a2a3. It was introduced in PR #204
specifically for `Runtime` struct hand-off where the host writes via
`rtMemcpy` and AICPU reads. It is not required **for cache coherency**
when reading properly published AICore writes or a5 DMA/HBM writes.
Cache visibility and protocol ordering are separate: a caller must not rely
on the a2a3 implementation's embedded barrier for a cross-platform protocol.
See the [historical pitfall](#historical-pitfall).

### `dcci` is whole-cache-line: no parallel sub-line writes

`dcci` cleans+invalidates **one whole cache line** (64 B on a2a3 = 16
`float`s); there is no sub-line granularity. A core's writeback emits its
entire line copy, including bytes it never wrote (stale in its copy).

**Consequence — two AICore cores must never write different elements of the
same cache line in parallel.** Each core flushes the whole line, so the last
flush clobbers the others' elements with stale values (classic false
sharing → last-writer-wins). This is invisible on `sim` (cache modeled as
no-op: `SINGLE_CACHE_LINE == 0` in `platform/sim/aicore/inner_kernel.h`) and
only fails on silicon. The kernel-author rule (each SPMD block writes its own
cache line) lives in
[../aicore-kernel-programming.md](../aicore-kernel-programming.md#each-block-must-write-to-its-own-cache-line).

## The "AICore → AICPU" path: AICPU does not invalidate, but DOES barrier

For the task-slot handoff below, AICore and AICPU share a coherency
domain on GM. When AICore writes a slot, the correct handshake is:

```text
AICore                              AICPU
  store slot fields                   read COND (MMIO, Device-nGnRE)
  store task_id (last)                check FIN bit
  dcci slot, SINGLE_CACHE_LINE   →    rmb()                ← load-load barrier
  dsb (commit dcci before FIN)        read slot fields     ← Normal cacheable
  write FIN → COND                ←
```

Two separate concerns, often conflated:

- **Cache coherency** (Do we need `dc civac`?): No. AICore's `dcci`
  pushes the line to GM and the AICPU's cache is in the same coherency
  domain, so a subsequent AICPU load fetches the fresh value. `dcci`
  is load-bearing on AICore's side — AICore's data cache is not
  coherent with GM in the other direction, so without `dcci` the line
  never reaches HBM and AICPU would observe an old value.

- **Load-load ordering** (Do we need `rmb()`?): **Yes.** The COND
  register is `Device-nGnRE` memory; the slot is Normal cacheable
  memory. ARM64 does not implicitly order Device reads against
  subsequent Normal reads — they can be reordered if there is no
  data/address dependency. In this path, the slot address is computed
  from a value the caller already holds (the dispatched `task_id`),
  not from the just-read COND value, so there is no architectural
  dependency. Without `rmb()` (`dsb ld`), the CPU can speculatively
  satisfy the slot load before the COND read indicates FIN, returning
  whatever was in the AICPU's cache at speculation time (likely a
  stale value from a previous round). The AICPU side must emit
  `rmb()` between the COND check and the slot reads.

Concretely, the chip swimlane staging-slot read in
`src/common/platform/shared/aicpu/chip_swimlane_collector_aicpu.cpp` does
**not** call `cache_invalidate_range` on the slot, but it **does** call
`rmb()` before reading `slot->task_id` and the timing fields. All of
those fields are AICore writes covered by the AICore-side `dcci` in
`chip_swimlane_aicore_record_task`. The same pattern applies to the PMU
staging slot
(`src/{a2a3,a5}/platform/shared/aicpu/pmu_collector_aicpu.cpp`).

### Historical pitfall

PR #540 (2026-04-15) added `cache_invalidate_range(slot, 64)` on the
AICPU side of the chip swimlane staging slot, mirroring the
host-DMA-protocol pattern from PR #204. The two situations are
**not** the same: host DMA bypasses the AICPU cache; AICore stores
plus `dcci` do not. The cache invalidate was redundant — but the
embedded `dsb sy` inside `cache_invalidate_range` was inadvertently
providing the COND→slot load-load ordering as a side effect. Replacing
the whole call with nothing would have left the ordering implicit (and
dependent on microarchitectural quirks); replacing it with an explicit
`rmb()` keeps the ordering as part of the documented protocol while
dropping the unnecessary cache op.

If you find yourself about to write `cache_invalidate_range` on an
AICPU-side read of an AICore-published value, **stop**. The right fix
is `rmb()` (for load-load ordering against a prior COND read) plus
making sure the AICore side does `dcci` before signaling. The cache
invalidate itself is not needed on this path.

## The "AICPU to AICore" path for one access shape: the a2a3 teardown gate

On a2a3, an AICPU ordinary GM store is observable by an AICore `ld_dev` bypass load of
the same address **without an AICPU-side cache clean**. No extra maintenance is required
to expose that store to that reader.

**Basis: a project architecture premise.** This is stated by the project owner as an
architectural fact. It is **not** a vendor specification quoted here, **not** proven from
the public SDK, and **not** something this repository measured. Read it exactly as
written and no wider: it is about an a2a3 AICPU ordinary GM store, observed by an AICore
`ld_dev` load of the same address. It does not extend to the host↔device edge (a separate
premise, in the host-DMA section below), to the reverse direction, or to a reader that
reaches the same field through any other access path.

**Coherence here is not ordering, and does not retire a writer.** The premise says the
value is visible. It supplies no happens-before between the store and any other
operation, makes no multi-field publication atomic, and says nothing about whether an
earlier run's reader is still live on the line. For this one field, existing code
provides the **two intra-run ordering edges** below, under the lifetime preconditions
that code already assumes — it does not establish those preconditions:

- **Reset before window-open.** AICPU resets the request/release words in each
  64-byte `AicoreTeardownControl` with a whole-control clear, then executes
  `wmb()` in `pre_handshake_init`. AICPU is its only writer; AICore only
  bypass-loads the request and release words. The barrier orders
  the resets before `hs_setup_done_` and before any register window opens — a window is a
  plain `Device-nGnRE` store carrying no release semantics of its own. No core can read
  its gate before its window opens.
- **RELEASE after window-close.** The quiesce pass, then the CLOSE pass and its
  readbacks (or wave-by-wave close/readbacks on the GM `exit_ack` post-dispatch
  fast path), then `rmb()`, then the relaxed release stores
  in `platform_retire_aicore_group`. The drain is what orders every store after
  the CLOSE it belongs to, so an open return gate is never paired with an open window.

**Lifetime across runs is a separate, open question.** Whether a reader left behind by a
failed or partially retired run can still be live when a later launch resets and
releases the same gates is **not** established — the recovery path is untraced, and
neither the premise nor the two edges above settle it. See
[the exceptional-exit limit in the descriptor visibility investigation](../investigations/2026-09-runtime-descriptor-input-visibility-chain.md#exceptional-and-partial-exits-audited-separately).

The AICore reads the release word with `acknowledge_aicore_cond_nonce_and_wait`
or `acknowledge_aicore_exit_and_wait` in
`src/a2a3/platform/onboard/aicore/inner_kernel.h`. Both use bypass `ld_dev`
loads followed by a final `dsb(DSB_DDR)`. A5 HBG Calendar calls
`wait_for_post_close_release` directly after publishing its EXIT response.
The release word grants permission to return. It shares an
AICPU-owned 64-byte line with `exit_request`. AICore publishes its response in
COND for the nonce protocol, in `Handshake::exit_ack` for A2/A3 TMR or in
`Handshake::retired_lifecycle` for A5 HBG Calendar. Both GM responses use the
Core's separate report line.
`AicoreTeardownControl` has 64-byte size and alignment and requires matching
host, AICPU and AICore builds. See [runtime binary deployment](../developer-guide.md#runtime-binaries)
for the A5 Calendar build and rollback requirements.

### Exit acknowledgement freshness

`COND=EXITED` can survive a launch. A current report does not prove that the
current core has observed EXIT, and failure can precede its first IDLE. Waiting
for IDLE or using one fixed exit marker does not establish current retirement.

#### Startup publication and reuse

Program and Kernel use the same report on every execution, including replay.
On hardware the Host initializes each worker array once. The simulator
initializes the live array on each run. AICore writes the physical ID, core
type and any startup resets, orders those stores, then publishes
`aicore_done` and writes back the line. On A2/A3 (`tensormap_and_ringbuffer` and `host_build_graph`), AICore also writes
`RegId::COND = AICORE_IDLE_VALUE` before calling
`publish_aicore_ready(&my_hank->aicore_done, ...)`. On `a2a3sim`, both calls are
atomic release stores on host memory, so release-acquire synchronization orders
that reset before `aicore_done`. On A2/A3 onboard hardware,
`publish_aicore_ready` emits `dsb(DSB_DDR)` before storing `aicore_done`;
`dsb(DSB_DDR)` is documented for GM accesses rather than SPR-to-MMIO visibility.
Relying on the pre-window `set_cond(AICORE_IDLE_VALUE)` store being observed on
AICPU's first MMIO `COND` read after `FAST_PATH` opens is based on empirical
Ascend A3 (`DAV_2201`) observation — across 6 consecutive `benchmark_bgemm`
rounds, 432/432 AIC/AIV cores observed `0xffffffff` on window-open with 0 stale
`FIN`, versus 1/72 stale on round 0 and 297/360 stale on rounds 1–5 with the
post-window write — not a vendor `dsb(DSB_DDR)` guarantee, and has not been
separately probed on A2 silicon. On A2/A3, no `COND = AICORE_IDLE_VALUE` write
runs after `DATA_MAIN_BASE` becomes non-zero or on entry rejection, so the
startup reset cannot race with `platform_retire_aicore_group`'s nonce read or
echo. On A5, `tensormap_and_ringbuffer` writes `COND = AICORE_IDLE_VALUE` after
window-open and HBG Calendar writes it only on the `Start` branch after
admission; `platform_retire_aicore_group` preserves its per-target nonce
challenge on A2/A3 HBG, A5 TMR, and non-calendar A5 HBG retirement paths. AICPU waits for `aicore_done` and
orders the payload reads before opening the register window: on A2/A3 TMR,
`aicore_report_accepted` acquire-loads `aicore_done` (`__ATOMIC_ACQUIRE`,
lowering to `ldar` on ARM64) before reading `physical_core_id` and `core_type`
from the same 64-byte cache line without an extra per-core `rmb()` (`dsb ld`);
A5 HBG Calendar acquires each ready marker and issues one `rmb()` before
reading the identities of that batch. Register-path launches reset
the separate CPU-owned request and release gate before any READY or EXIT; A5 HBG
Calendar launches clear them on first use or after wrap, backing change, growth,
external slot mutation, cold close, startup abort or incomplete retirement.

On the register paths, the AICPU retirement owner clears `aicore_done` and
`aicpu_ready` after the core's final writeback, current exit acknowledgement
and window close. On A5 HBG Calendar, each accepted AICore clears both
markers before publishing its retirement ACK. AICPU clears any remaining
markers only on released reports. In both cases the markers are clear before
serialized reuse and the payload remains available for post-run diagnostics.

An A5 Calendar lane that receives its explicit rejection after discovery has
no retirement target. It withdraws its own `aicore_done` and writes back the
line before returning. This leaves retirement unproved and the release gate
closed. Reuse requires completion of both execution streams or confirmed
device recovery.

#### A2/A3 TMR exit

`Handshake::exit_ack` is a 32-bit field on the Core-owned report line.
AICore clears it before publishing `aicore_done` on **every** execution.
After observing EXIT and draining preceding accesses it publishes
`AICORE_EXIT_ACKNOWLEDGED`, writes back the line and performs no further
SPR or report writes. AICPU checks this value only for claimed workers
with accepted startup reports. It never resets a running Core's ACK.

AICPU closes only acknowledged targets, reads back each close and drains
the reads before publishing `AICORE_POST_CLOSE_RELEASE` to the separate
CPU-owned `post_close_release` word. AICore bypass-polls that word and
completes a final drain before returning. Silent targets remain open and
unreleased.

#### A5 HBG Calendar exit

In A5 HBG Calendar mode (`lifecycle_notify_ != nullptr`), each accepted core publishes the
full EXIT generation in `Handshake::retired_lifecycle`. This word occupies
offset 40 of the core's 64-byte report line. The 64-bit `work_start_cycle`
and `work_end_cycle` fields occupy offsets 24 and 32.

At startup the core clears the ACK and both work-window endpoints.
`OUT_OF_ORDER_STORE_BARRIER()` orders these stores and the identity fields
before the nonzero `aicore_done` marker. The core writes back the line once
with `dcci(SINGLE_CACHE_LINE, CACHELINE_OUT)` followed by `dsb(0)`.

On normal completion, a `Start` lane derives `EXIT` directly from its
observed `START` generation (`launch_signal | AICORE_LIFECYCLE_EXIT_BIT`) without
polling SoC SRAM for `EXIT`. A pre-start `Retire` lane that observes `EXIT`
before `START` skips execution and uses the observed `EXIT` word. Before writing
`retired_lifecycle`, each accepted lane clears `aicpu_ready` and `aicore_done`,
while any active `Start` lane writes its nonzero work-window endpoints into
the same line. Each lane then orders these stores before `retired_lifecycle`
with `OUT_OF_ORDER_STORE_BARRIER()`, writes back the report line once with
`dcci(SINGLE_CACHE_LINE, CACHELINE_OUT)` and `dsb(0)`, and bypass-polls its own
`post_close_release`. Idle `Start` lanes retain the `{0, 0}` endpoints from
startup. A rejected lane acknowledges through its separate rejection slot and
withdraws its `aicore_done` before returning.

AICPU clears the release gates before `START` or early `EXIT` on first use, after
incomplete retirement, wrap (`lifecycle_start == 0`), slot or gate backing
change, worker count growth, external slot mutation, cold close or startup
abort, and skips redundant zeroing across consecutive retired launches on the
same lifecycle slot and gate array (when the lifecycle slot still holds the
prior retired run's published word — even `START` after steady-state one-shot
self-retire or odd `EXIT` after an `EXIT` broadcast). When `args_dump` and chip
swimlane are inactive, AICPU partitions skip supervisor sink polling and
unconditional `EXIT` broadcasts: `OneshotMonitor` monitors `lane_error`, Graph
preparation failures, `sched_error_code`, and a two-stage progress watchdog
during `platform_retire_calendar_handshake_group`, publishing `EXIT` on demand
(`lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT`) and arming the teardown deadline
upon fault or stall so waiting peer cores can still retire. Runs with
`args_dump`, chip swimlane or incremental Core Swimlane capture retain supervisor polling and explicit
`EXIT` broadcast. The helper checks each ACK with relaxed atomic loads against
`lifecycle_start_ | AICORE_LIFECYCLE_EXIT_BIT` (or the broadcast word). Once
all cores match or the shared deadline expires, the helper issues
`std::atomic_thread_fence(std::memory_order_acq_rel)` and `rmb()` once for
the group and sets `post_close_release` to that same odd `EXIT` generation with
a relaxed atomic store for each matching core, distinguishing each release wave
by generation parity and value instead of constant `1`. Calendar retirement
skips register window closure and readback. When a released report has already
self-cleared `aicore_done` and `aicpu_ready`, AICPU skips dirtying the line;
otherwise (fallback or abnormal exit) it clears `aicore_done`, `aicpu_ready`,
and `retired_lifecycle` before flushing. Unacknowledged cores remain with host
recovery. COND-nonce fallback and A2/A3 TMR continue clearing release gates
before launch and publishing `AICORE_POST_CLOSE_RELEASE` (`1`).

#### COND nonce fallback

A2/A3 HBG, A5 TMR and non-calendar A5 HBG (`lifecycle_notify_ == nullptr`)
use a challenge in `platform_retire_aicore_group`.

| Order | AICPU | AICore |
| ----- | ----- | ------ |
| 1 | Reset request/release before READY; accept the current report; claim each target once | Publish the current physical-core report (A2/A3 HBG writes `COND = AICORE_IDLE_VALUE` first) |
| 2 | Read that target's observed COND; choose `0xfffffff1` or `0xfffffff2`, different from that observation | Continue or fail before window-open (A2/A3 HBG) or before the first IDLE write (A5) |
| 3 | Store each request, `wmb()`, then broadcast DMB EXIT from the retirement helper | Observe current EXIT; complete preceding writes with `dsb(DSB_DDR)` |
| 4 | Accept only COND equal to that target's request, within the shared absolute deadline | Bypass-load the request, publish the nonce once, then perform no further SPR writes |
| 5 | Close acknowledged targets, read back, drain, then publish post-close release | Bypass-poll release; final drain; return |

The two nonce values are reserved FIN encodings excluded by the scheduler's
task-ID allocator. Ordinary FIN, IDLE and fixed EXITED cannot satisfy the match.
Selection uses the actual target's old COND, rather than a global launch parity:
a physical core can skip intervening launches. Only this physical core writes
its COND, and a uniquely claimed retirement publishes one request.

Non-calendar A5 HBG fallback paths accept EXIT before the request arrives by
waiting for the request without requiring a second protocol. Early-failure
paths on `platform_retire_aicore_group` wait for actual AICPU EXIT before
reading the reused control because AICPU resets it before that signal; thus a
prior request or RELEASE cannot let an early failure acknowledge or return.

On COND nonce paths, the Core's completion barrier precedes the request load
and dependent COND write, and AICPU accepts the MMIO nonce match directly
without a following GM ACK load. The a2a3 descriptor retains its Host DMA
maintenance below; A5 uses completion ordering without descriptor-wide cache
operations.

The protocol proves a response to this retirement request without requiring an IDLE
observation. A silent core retains EXIT, its open window and its closed return
gate when the shared deadline expires; the original host recovery owns it.
Descriptor reuse still requires the previous generation to have completed or
been recovered. The nonce match does not make concurrent reuse valid.

The A2/A3 Host DMA path still requires cache maintenance. Onboard TMR
retirement threads clean and invalidate their released workers' reports and
gates before publishing `RELEASED`. After a successful join, `deinit` covers
only the unused suffix of those arrays. Simulation, incomplete or failed
retirement and invalid counts require the full sweep.

On A5, the broader GM coherence premise covers
both incoming reads and outgoing completed AICPU writes, so neither side
requires a descriptor clean/invalidate. Required completion and retirement
ordering remains separate. The earlier, narrower audit is preserved in
[the descriptor visibility investigation](../investigations/2026-09-runtime-descriptor-input-visibility-chain.md).

## The "host DMA → AICPU" path: a2a3 MUST invalidate, a5 does not

On a2a3, when the host writes via `rtMemcpy`, the AICPU cache is not snooped.
A cached value from a previous round survives the DMA write, so the
next AICPU load returns stale data. The original PR #204 fix was:

```cpp
// src/a2a3/runtime/host_build_graph/aicpu/aicpu_executor.cpp:455
cache_invalidate_range(runtime, sizeof(runtime->dev));
```

This is **necessary on a2a3** and must not be removed there. It is the
load-bearing usage of `cache_invalidate_range` in the a2a3 runtime.

Two details of the call as it stands, both verified against the source:

- The extent is the device-copied descriptor, `sizeof(runtime->dev)`, not
  `sizeof(Runtime)`. The host-only tail is never uploaded (#2309, #2315).
- The call sits in `AicpuExecutor::deinit()`, at the **end** of a run, so it
  precedes the *next* invocation's read rather than the current one's. The
  earliest descriptor read of a run — the platform AICPU kernel's affinity gate —
  has no cache operation before it.

On a5, host DMA writes to GM are coherent with AICPU reads, so the
matching runtime hand-off code does not call `cache_invalidate_range`.

The host distinction is a project premise: **A3 Host DMA is not coherent
with AICPU reads; A5 is.** The a2a3 implementation retains the conservative
path for both A2 and A3. The broader A5 premise at the top of this page
also covers outgoing completed AICPU writes; it does not change the
ordering, atomicity or lifetime requirements of a launch.

**In-tree history of the a5 difference.** Before #2745, a5
`host_build_graph` called `cache_invalidate_range` over the descriptor at
two sites while a5 `tensormap_and_ringbuffer` called it at none. The
architecture distinction entered the tree with
[`153daee6b`](https://github.com/hw-native-sys/simpler/commit/153daee6bb302554bbff85e4e91f80e66691df25)
(#1235), whose message gives the rationale as "per hardware guidance" and names no
document, version or section. The sequence:

1. [`153daee6b`](https://github.com/hw-native-sys/simpler/commit/153daee6bb302554bbff85e4e91f80e66691df25)
   (#1235) removed `cache_invalidate_range` over the descriptor from **both** the a5
   `host_build_graph` and a5 `tensormap_and_ringbuffer` deinit paths.
2. [`26b67fdb5`](https://github.com/hw-native-sys/simpler/commit/26b67fdb5c54aef29d477698440e6cb612ba5159)
   (#1661) migrated a5 `host_build_graph` onto the host-orchestrated runtime and the
   call is present again afterwards. That commit enumerates six deviations from the
   a2a3 runtime it copied; this call is not among them.
3. [`52f25af4a`](https://github.com/hw-native-sys/simpler/commit/52f25af4a81b22f39836accefd2fd48db725a06a)
   (#2090) added `aicpu_legacy_executor.cpp`, which contains the call from the point
   the file was created.

One reading of 1–3 is that the call returned as part of the migration copy rather than
by a decision specific to a5. **That is an inference from commit history, and history
proves neither a hardware model nor its absence** — it records when the call returned,
not why it was kept. The A5 descriptor call sites are removed under the
clarified coherence contract; the a2a3 descriptor maintenance stays.

## The "SDMA → AICPU" path: a2a3 is conservative, a5 is coherent

SDMA is a separate device-side DMA engine. On a2a3 it writes GM but is
not known to snoop AICPU's data cache. Both a2a3 runtimes invalidate the
post-done record's cache line before polling an `SDMA_EVENT_RECORD`.
They also invalidate counter lines, reusing the last invalidation only
within a single scan of one task's conditions.
HBG performs both operations in
[`CompletionPoller::test()`](../../src/a2a3/runtime/backend/completion_poller.h).
TMR handles post-done records in
[`CompletionCondition::test()`](../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/async_wait.h)
and counters in its
[wait-list loop](../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler.h).

On a5, SDMA writes are coherent with AICPU reads, so the matching a5
SDMA completion helpers do not invalidate or flush cache lines. The same
A5 premise covers device-written RDMA/URMA completion records (CQEs);
their owner/sequence checks,
acquire ordering and completion retirement remain part of the backend
protocol. This follows the broader A5 GM premise recorded above, not an
inference from the narrower Host DMA distinction.

## Quick decision table

When you are about to insert a cache operation, ask in order:

1. Who actually wrote the bytes I'm reading? Look at the producer
   code, not the address.
2. Is this a5? If yes → no AICPU cache clean/invalidate for GM, including
   Host DMA, SDMA, communication completion and AICore publications.
   Preserve the protocol's completion and ordering requirements.
3. On a2a3, is the producer in the AICPU coherency domain (AICPU itself
   or AICore)? If yes → no invalidate. If no (host, SDMA) → invalidate.
4. For AICore writes specifically, does the producer already `dcci`
   before signaling? If not, fix that instead of papering over it
   with an AICPU-side invalidate.
5. Did I just read a completion flag (COND / mailbox / counter) from
   a different memory type (Device-nGnRE MMIO) before this load? If
   yes, and there is no data/address dependency between that read and
   this one, insert `rmb()` between them — coherency does not imply
   load-load ordering on ARM64.
6. Am I about to add an AICPU clean to publish my store? On A5,
   completed AICPU GM writes need no clean. On a2a3, for an ordinary GM
   store read back by an AICore
   `ld_dev` bypass load, no clean is needed — see the AICPU → AICore
   section. What you still owe that reader is *ordering*, from a
   barrier and the surrounding protocol, not from cache maintenance.

If the answer to (1) is "I'm not sure" — find out. The cost of one
wrong `cache_invalidate_range` is silent perf rot; the cost of a
missing `rmb()` is a stale-data bug that may only fire under specific
buffer-reuse patterns or aggressive OOO speculation. Both are paid
forever once they ship.

## Related code

- `src/common/platform/include/aicpu/cache_maintenance.h` — public cache-maintenance wrappers.
- `src/a2a3/platform/onboard/aicpu/cache_ops.cpp` — a2a3 cache operations and their completion barriers.
- `src/a5/platform/onboard/aicpu/cache_ops.cpp` — empty A5 implementations, with no cache operations or barriers.
- `src/common/platform/sim/aicpu/cache_ops.cpp` — sim no-op.
- AICore-side `dcci` usage lives in the chip swimlane / PMU AICore collectors and any kernel that publishes to a GM slot AICPU reads.

## Related docs

- [PMU staging-slot ordering](../dfx/pmu-profiling.md) —
  detailed AICore-side `dcci` + barrier order for staging-slot writes.
- [chip swimlane profiling](../dfx/chip-swimlane-profiling.md) —
  the consumer of the rules above on the chip swimlane path.
