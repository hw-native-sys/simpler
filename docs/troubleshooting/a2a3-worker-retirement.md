# A2/A3 worker retirement: CLOSE must precede return

For deadline failure, late ACK and device ownership, see
[AICore retirement failure and device-owner recovery](aicore-retirement-recovery.md).

The A2/A3 persistent worker must not return after merely acknowledging EXIT.
It must wait until the AICPU has closed the group's fast-path register windows
and explicitly released the workers through global memory (GM).

This applies to both `tensormap_and_ringbuffer` and `host_build_graph`.
It does not add borrowed-stream/L1 support or change the A5 exit protocol.

## What fast path means here

The AICPU accesses each AICore's register window through MMIO. It writes
`DATA_MAIN_BASE` to dispatch work and reads `COND` for ACK/FIN status. The
AICore reads its own dispatch SPR and writes its own COND SPR.
`FAST_PATH_ENABLE` (offset `0x18`) is written with `0xE` to open and `0xF`
to close the window. This is a device-side dispatch mechanism, not a torch
allocator setting, host task-queue option, or ACL event.

## The missing ordering edge

The old protocol established these two chains:

```text
AICore: observe EXIT -> write COND=EXITED -> return
AICPU:                 observe EXITED   -> write IDLE -> CLOSE
```

They have a common predecessor, not an ordering between their tails. The
following execution was therefore legal in the software protocol:

1. AICore observes EXIT and publishes EXITED.
2. AICore returns while its fast-path window is still open.
3. AICPU observes EXITED, writes IDLE, and closes the window.

EXITED proves that the worker has stopped accepting tasks. It cannot also
prove that the AICPU has finished managing the window: that work occurs
*after* the ACK. The missing edge is `CLOSE -> worker return`.

A host mutex, an event between streams, or waiting for an entire launch to
complete cannot retroactively order these two operations inside that launch.
Multiple in-flight graph executions are not required for this race. Nor does
an asynchronous error reported at a later native operator prove that the
native operator caused it.

## Why the race is reachable

AICPU and AICore run on separate streams. A joined Program launch can
queue a wait on its predecessor's whole-operator boundary. That wait orders
successive launches. Inside each launch, the AICPU still needs to finish
closing a worker's register window before that worker returns.

The AICPU publishes `post_close_release` only after it has observed the
worker's exit acknowledgement, closed the window and drained the readback.
The retirement owner clears `aicore_done` and `aicpu_ready` for each released
worker before the array can be reused. On every execution, including capture
replay, the AICore writes its physical identity, core type, and
`COND = AICORE_IDLE_VALUE` (plus `exit_ack = 0` on TMR) before publishing
`aicore_done`. No Host reset is required between launches.

## Retirement

Each AICPU thread retires the cores it owns as it leaves the dispatch loop,
before it reaches the completion latch. Core ownership is a partition —
`assign_cores_to_threads` hands every cluster to exactly one scheduler thread —
so concurrent retirements never name the same core. In `tensormap_and_ringbuffer`,
on decoupled 4-thread / 72-core runs, when a runtime is bound and no abort or
failure is latched before donation, each scheduler thread publishes readiness to
donate its trailing 6 cores and retires 18 cores while the idle orchestrator thread
collects all 18 donated cores into one cooperative batch; on abort, fatal shutdown,
or assistant no-progress watchdog timeout
(`SCHEDULER_TIMEOUT_CYCLES` / `scheduler_timeout_ms`), the assistant latches
`kOrchAssistAbortedBit`, adopts and retires any already-donated straggler cores
without wave close (without failing healthy long-running dispatches on watchdog
expiry alone), and late schedulers fall back to retiring all 24 cores; on
pre-runtime creation failure, fatal shutdown, or abort observed before donation
during `shutdown()`, each scheduler thread falls back to retiring all 24 cores,
whereas earlier init failures route through `finish_failed_init_participant()`
for participants that entered `init()`'s gate (entering `completion_gate_`
after calling `shutdown()` when thread affinity is bound, or reading
`retirement_error()` when affinity is unbound): a `pre_handshake_init()` failure latches `init_failed_`
and `hs_setup_done_` before returning; a decoupled handshake failure calls
`abort_and_shutdown()` inside `init()` (leaving initialized or late-publishing
cores to the emergency sweep and READY publishers); and a serial
`post_handshake_init()` failure calls `publish_all_retirement_cores()` and
`emergency_shutdown()` before latching `init_failed_` and returning.

Retirement must not hang off the completion latch. `ThreadCompletionGate` is a
last-one-out counter, not a barrier: no participant waits, and a thread that
returns early simply never arrives. Before this handoff existed, missing the
latch cost a leaked runtime context; with workers blocked on gates, it would
cost every core on the chip.

Retirement uses a current-response predicate, described in the
[freshness contract](../hardware/cache-coherency.md#exit-acknowledgement-freshness).
Both runtimes call `platform_retire_aicore_group` after report acceptance and
exclusive claim. Both A2/A3 paths reset `COND = AICORE_IDLE_VALUE` before publishing
`aicore_done`, with no post-window `COND = IDLE` write after `DATA_MAIN_BASE`
becomes non-zero. TMR clears its Core-owned GM `exit_ack` before publishing
`aicore_done` on each execution, including replay. HBG chooses a reserved nonce
that differs from this physical core's observed COND. Core acknowledges only
after completing preceding accesses and makes no subsequent SPR writes.
AICPU clears the request and return gate before READY or EXIT.

The helper retires one claimed set in passes.

1. Publish HBG nonce requests before sending EXIT to every core in the set.
2. Poll for each target's current response against the shared exit deadline.
   - **Wave-close fast path** (`!wrote_exit_request && readiness.wave_close` when every target passes its single initial readiness check or `readiness.ready == nullptr`, using Core-owned GM `exit_ack`): every target gets one immediate first-sweep poll; on subsequent sweeps, each newly observed ACK is checked individually against the deadline via an ordered counter read (`read_ordered_sys_cnt_aicpu()`) before closing that target, and any overdue core stays open and unreleased for host recovery.
   - **Ordinary path** (when HBG nonce requests are used, `wave_close` is false, or any target fails its single initial `readiness.ready` check): targets observed unready remain in `WaitingForWriter` and re-check the shared deadline and readiness before signaling EXIT, accepted ACKs are collected across the sweep, and the deadline is checked at the end of each sweep while `remaining != 0`.
3. Reset dispatch to IDLE and close every acknowledged window. Read back the
   MMIO windows, then drain those reads before publishing any GM return gate.
   - On the **wave-close fast path**, acknowledged cores are closed and read back wave-by-wave while slower peers drain, with non-final waves' MMIO close/readback ordered before checking the deadline against remaining peers while targets already accepted on time still finish close, trailing drain, and release.
   - On the **ordinary path**, closing and readback wait until the shared-deadline sweep finishes before one trailing drain covers all acknowledged cores; if `CorePublication` leaves any active register writer on the single initial `ClosedGroup::ready` check, `platform_retire_aicore_group()` keeps unready targets in `WaitingForWriter` on this ordinary path.
4. Store `AICORE_POST_CLOSE_RELEASE` into `post_close_release` for acknowledged cores.
5. AICore waits for that value and completes a final drain before returning.

The AICore wait is unbounded on purpose. A bounded wait cannot help: below the
45 s op-execute timeout it would return while the AICPU may still be writing —
reopening exactly this race — and at or above it, STARS reaps the op first and
the timeout is unreachable. The guarantee is instead that the release always
happens, which is why retirement sits on every thread's exit path rather than
behind a latch. An AICore has no logging path, so the AICPU device log is the
only place a blocked worker is named: grep for
`AICore retirement: core N not released`. The host's `print_handshake_results`
covers `workers[]` only and does not read `teardown_gates[]`, so there is no
host-side view of the gate today; that dump also runs only when the host DEBUG
threshold is enabled.

The A2/A3 onboard worker uses `ld_dev` for an uncached/bypass read and
`dsb(DSB_DDR)` before return. The simulation uses an atomic acquire load.
`ld_dev` is not being treated as a general-purpose atomic RMW or as a C++
acquire operation; this is a single-writer, per-core handoff. The platform's
MMIO completion ordering and visibility of the GM publication are distinct
parts of the protocol. A release store alone does not flush posted MMIO.

Emergency shutdown uses the same retirement helper and an ownership latch,
so normal finalization does not subsequently write to already released
workers' registers. A core that misses the deadline is not closed or released;
responsive peers still retire. The existing host recovery path remains
responsible for unresponsive cores and cores whose windows never opened.
This patch does not introduce a new reset operation or recovery policy.

## Cache-line and generation ownership

### Requests during handshake

Retirement also covers a fatal exit while another thread is still publishing
its cores. Each scheduler core has two atomic claim bits, `READY` and
`REQUESTED`. The boot leader resets the per-core retirement state before
handshake. `REQUESTED` is retained even when the core has no published execution
state yet. Skipping a core with `reg_addr == 0` before recording `REQUESTED`
would lose the request.

READY is published after core ownership and payload initialization complete,
matching the A5 TMR initialization boundary. TMR's barrier-free path publishes
each owned group at the end of `assign_own_clusters`; the serial TMR and HBG
paths publish from the leader at the end of `post_handshake_init`, after all
handshake publishers have joined. Opening a window and storing `CoreExecState`
alone do not publish READY. The normal dispatch loop does not read these bits.

Both READY and REQUESTED use `__atomic_fetch_or` with acquire-release ordering
on a per-core `uint8_t` state byte (stored inside `CoreExecState::retirement_state`
in A2/A3 TMR to avoid cross-core false sharing, and in a dedicated array in HBG/A5),
preserving atomic state during handshake field initialization. Whichever atomic
operation adds the second claim bit owns retirement. The request path acquires the
publisher's initialized state.
Duplicate requests and normal/emergency overlap cannot elect another owner.

In A2/A3 TMR, the retirement owner clears the startup report for each
successfully released core and completes the report writebacks in one batch.
After the batch completes, the owner executes a `std::memory_order_release`
fence, publishes `READY | REQUESTED | RELEASED` (`__ATOMIC_RELAXED`) for each
successful core, and increments `released_clean_count_` with release ordering.
The cancellation drain reads `RELEASED` with acquire ordering (synchronizing
with the release fence) before counting that core as retired.

Initialization failure must also publish any opened windows before host recovery
returns. A `pre_handshake_init()` tracker-capacity failure occurs before any
handshake runs, so no core windows have been opened. On handshake-time
validation failures, the serial initializer publishes its initialized set via
`publish_all_retirement_cores()` after joining every handshake and before
emergency retirement, whereas barrier-free decoupled threads still publish their
pre-populated blocked cluster partition via `publish_retirement_group()` even
when another core in that partition failed validation. Both paths publish only
nonzero initialized addresses; a core with an invalid physical identity, zero
register address, or incomplete handshake remains for host recovery.

An early REQUESTED therefore remains pending through initialization and is
serviced by its publisher on success or failure. The retirement boundary retains
the id/address checks after claiming, without turning an unpublished address
into a discarded request. A silent core's claim remains consumed after timeout:
a later request cannot close or release it without an ACK. Re-arming state and
gates requires the preceding generation to have completed.

Serial initialization publishes its initialized worker-id set; the barrier-free
path publishes the owning thread's blocked cluster set. This enumeration follows
the existing A2/A3 startup layouts without adding an all-thread barrier. Both
sets use the same per-core ownership rule and existing group deadline,
ACK/CLOSE/readback/drain and per-core return gates. A5's software register
definitions and platform-specific CLOSE sequence are unchanged.

The `test_a2a3_tmr_scheduler_retirement` and
`test_a2a3_hbg_scheduler_retirement` tests run production handshake and scheduler
retirement code with a recording platform sink. They pause after windows open
but before execution state is published, and cover requests pending until
ownership/payload initialization, initialization failure, ownership
races, duplicate ids, partial timeout, zero-address rejection, and generation
reset. These tests verify the scheduler handoff; the platform and worker tests below separately verify
the ACK/CLOSE/return ordering.

The return gate lives in `teardown_gates[]`, a separate array beside
`workers[]` in the device-copied image — not inside `Handshake`:

| Storage | Writer/access | Purpose |
| ------- | ------------- | ------- |
| `workers[i]` — one 64-byte line | Existing cached report/task publication protocol; the AICore flushes the whole line with `dcci(..., CACHELINE_OUT)` | Startup identity, ready report, dispatch-payload pointer and TMR exit ACK |
| `teardown_gates[i]` — one 64-byte line | AICPU atomic stores; AICore bypass reads | HBG exit request and post-close permission to return |

The gate must not sit in a line the AICore writes back, or a stale cached
report writeback would overwrite the AICPU's release. Keeping the two in
separate arrays makes that hold by construction rather than by field offset:
no cached write or cache maintenance targeting `workers[i]` can reach the
gate line. `static_assert(sizeof(Handshake) == 64)` pins the report line, and
`AicoreTeardownControl` is `alignas(64)` with its own size assertion.

The boot leader zeroes each 64-byte control line before opening any
register window. A write barrier orders this reset before the worker can
observe READY or EXIT. The worker bypass-loads the 32-bit
`post_close_release` field. The previous execution must complete or device
recovery must be confirmed before the same storage can be reused.

## Evidence and reproduction boundaries

The executor regression links each **production** A2/A3 AICore execution loop
against simulated register storage. With CLOSE deliberately withheld, all
four AIC/AIV checks fail on the unmodified main implementation at
`fab1a41e2fd5bbefb9eb18e59609876e63297e98`: the worker returns immediately.
With the handoff, those checks pass. Companion tests check eventual return,
32 launches reusing the same gate, group ACK ordering, partial timeout, and
invalid-target rejection.

```bash
cmake -S tests/ut/cpp -B tests/ut/cpp/build
cmake --build tests/ut/cpp/build --parallel 2 \
  --target test_a2a3_tmr_aicore_retirement test_a2a3_hbg_aicore_retirement \
  test_a2a3_tmr_scheduler_retirement test_a2a3_hbg_scheduler_retirement
ctest --test-dir tests/ut/cpp/build -R '^test_a2a3_.*_retirement$' --output-on-failure
```

These are software-ordering tests; they do not emulate silicon register
retirement hazards. The motivating downstream L1 ACLGraph investigation
separately found that removing only the post-close wait changed a passing
1280-replay run into a matching vector timeout at replay 2. The fault PC was
at the persistent AIV wrapper's end, not inside the later native operator.
That is downstream integration evidence, not a claim that upstream main
already supports or reproduces that L1 graph workload. No undocumented
internal hardware state-machine failure is asserted here.

The PR's validation record distinguishes new upstream tests from this
historical downstream evidence and lists any unavailable toolchains.
