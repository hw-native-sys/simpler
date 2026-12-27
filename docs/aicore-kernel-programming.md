# AICore Kernel Programming Guide

How to write an AICore kernel for the `tensormap_and_ringbuffer` runtime
— the SPMD execution-context contract, the supported accessors, and
the things that break silently when ported from native CANN code.

For the broader picture see
[hierarchical-level-runtime.md](hierarchical-level-runtime.md) (where
kernels sit in the L0–L6 layering),
[task-flow.md](task-flow.md) (end-to-end task data flow), and
[chip-level-arch.md](chip-level-arch.md) (Host / AICPU / AICore tiers).
The SPMD argument layout below is specific to `tensormap_and_ringbuffer`.
The register-state contract also applies to `host_build_graph`.

---

## 1. What a kernel sees

Every AICore kernel in this runtime has the signature

```cpp
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args);
```

`args[]` is a flat array of 64-bit slots whose meaning is positional
and fixed at compile time:

```text
args layout (tensormap_and_ringbuffer):
  [0 .. tensor_count-1]                = tensor GM pointers
  [tensor_count .. +scalar_count-1]    = scalar values
  ...
  [SPMD_LOCAL_CONTEXT_INDEX  = 48]     = (uint64_t)&LocalContext   per-dispatch
  [SPMD_GLOBAL_CONTEXT_INDEX = 49]     = (uint64_t)&GlobalContext  per-core
```

The trailing two slots are written by the scheduler before each
dispatch and hold the **SPMD execution context** described below. They
exist on every dispatch — you can rely on them unconditionally.

The constants live in
[`src/{a2a3,a5}/runtime/tensormap_and_ringbuffer/common/intrinsic.h`](../src/a2a3/runtime/tensormap_and_ringbuffer/common/intrinsic.h);
treat them as private to the runtime and always go through the
accessor functions defined in that header.

### Register state at incore entry

On A2/A3 and A5 hardware, both TMR and HBG initialize registers before each
callable. An AIV starts in Normal mode with a full vector mask. A callable
that needs Count mode switches to it and writes the element count.
An AIC starts with zero padding and, on A2/A3, the full L1 range for 3D
loads. On A5, the GM-to-L1 (AIC) and GM-to/from-UB (AIV) copy loops start
with one inner and one outer iteration. Atomic accumulation starts disabled
on both core types. A5 preserves the active PMU enable bit (`CTRL[0]`) and
the floating-point saturation policy (`CTRL[48]`). It sets bits 60 and 3
to their SDK defaults of one, clears the remaining writable CTRL bits,
and resets `ST_ATOMIC_CFG` to `0x24` with accumulation disabled.

### Scalar MARKs on A5 TMR and HBG

When Core Swimlane is enabled, with or without Chip Swimlane, the runtime reserves
scalar `mark_stamp<PIPE_S>` IDs **2048–3071** for task boundaries and
**3840** for padding. Use scalar IDs 0–2047 for application markers.
Other pipes are unaffected. A user MARK in the reserved range can
replace a lost boundary undetectably or cause a matching conflict.
See [per-core records](dfx/README.md#export-per-core-cycle-records)
for matching and sample loss behavior.

### Reporting invalid kernel data (A2/A3 TMR and A5 HBG)

After the usual kernel prelude (for example `<pto/pto-inst.hpp>`), ordinary
AIC and AIV kernels can include `kernel_error_api.h` and report
invalid data before using it to calculate an address or publishing an output:

```cpp
if (index < 0 || index >= vocab_size) {
    auto ctx = get_kernel_error_ctx(args);
    report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE);
    return;
}
```

A2/A3 TMR reports `INVALID_OUTPUT`, `INDEX_OUT_OF_RANGE` and
`NON_FINITE_VALUE` as 200301, 200302 and 200303 respectively. A5 HBG and
previously compiled A2/A3 kernels report 105, 106 and 107 respectively.
Call the API through the current
`get_kernel_error_ctx(args)` result, then return from `kernel_entry` immediately.
A false result means an error was already present or the context or code
was invalid. Stop using the invalid data in either case. The optional
`KernelErrorDetail` argument records the index, bounds and argument number.

On A5 HBG the calendar executor checks the lane's validation status before
publishing completion or signaling a dependency barrier. The first failing
lane records its task, function, block and optional details before publishing
the error. This works with DFX off and does not require deferred completion.
A peer already waiting at a hardware barrier may still need platform recovery.
The runtime keeps resources isolated until physical retirement is established.

On A2/A3 TMR the kernel flushes its per-block completion slab before FIN.
The scheduler checks the slab before releasing consumer dependencies.
Before scheduler diagnostics, the error path publishes to the existing
orchestration fatal channel, stopping tensor waits and allocation backpressure.
The first publication to that channel selects the Host primary error; an
already-present orchestration error stays primary. A previously observed
scheduler failure is preserved too. Concurrent scheduler diagnostics may carry
a different code, without changing the primary. Later cleanup errors preserve
that code. Host reports failure through the existing nonzero runtime/RTS
path, which can surface as an AICPU exception. This API does not introduce a
typed Python exception or certify worker reuse after failure. Diagnostics work
with DFX disabled.

The final AICPU entry must return a nonzero status for a failed computation,
even after all cores and asynchronous requests have retired. Publishing a
private run result does not replace the stream failure. This applies to both
Program and Kernel execution: an eager caller stream or captured model must
observe the failure without depending on a Program Host observer. A failed
stream is not a physical-completion or device-health proof; its resources and
Worker remain isolated until the platform can establish safe retirement and
recovery. A failed Program call can have already written its Host outputs.
Their [contents are unspecified](execution-model.md#program-host-outputs).

Local A2/A3 TMR also supports partial SPMD failure, gated dispatch and
cooperatively cancellable MIX lanes. A lane that can wait for a failed partner
must poll at bounded work boundaries and return when cancellation is requested:

```cpp
#include "kernel_cancellation_api.h"
// ctx is the current get_async_ctx(args) result.
while (!partner_ready()) {
    if (kernel_cancel_requested(ctx)) return;
}
```

The query reads this core's dispatch register; on cancellation it publishes
registered completion conditions before returning true. It cannot interrupt a
hardware blocking wait or an arbitrary non-cooperative kernel. Never enter such
a wait if a partner can report a validation failure instead of signalling it.
The executor's existing gated wait already honors shutdown.

Register asynchronous requests through the existing deferred-completion API
before reporting failure. After all scheduler participants have joined and
all cores have acknowledged the existing exit protocol, the finalizer polls
the wait list, mailbox and remaining per-core slabs. It does not complete tasks
or release their consumers. A mailbox producer stopped by cancellation retains
its unforwarded suffix in its slab, so requests retain exactly one drain owner.
A timeout or invalid request leaves drain incomplete and preserves the primary
failure. This is error-path bookkeeping, not a new Host recovery protocol:
existing failed-run isolation remains in force, and no worker reuse is enabled.
The retirement diagnostic distinguishes core failure from async drain failure.
SDMA tracking errors `200501` and `200502` (legacy `101` and `102`) also enter
this cleanup path. Valid registered records are drained even when their slab
carries either error. Invalid records and pending requests remain owned.
A submission or registration failure can omit a request identity. Draining the
known records alone cannot prove complete retirement in that case. Cleanup
reports `async_error=200503` and `complete=0` and preserves the primary code.
Cleanup checks both orchestration and scheduler error channels, even when an
earlier orchestration error outranks a scheduler tracking error. The selected
primary error remains unchanged, including the final nonzero AICPU return and
caller-stream or captured-model failure; no Host-only success path is used.
On hardware, RTS can report 507018 even after AICPU reports a completed
drain. Discard the failed run's outputs. The original
code and drain result remain in device logs; this contract does not promise
Host code recovery or reuse through that platform failure path.

For a registered peer-notification counter, failure cleanup waits for the
actual expected value; it never sets the counter to bypass a missing peer.
A notification that arrives after local failure can finish this drain without
releasing the failed task's consumers or changing its original error. If the
notification never arrives, the drain deadline leaves `complete=0` and the
failed run remains isolated. Even `complete=1` only covers the registered local
conditions: it does not certify that every peer has stopped accessing the
communication window. Cleanup cannot interrupt a kernel blocked inside `TWAIT`;
the kernel must return before the finalizer can drain its records. Use
cooperative polling or deferred completion for waits that require cancellation.

For A2/A3 TMR ChipWorkers directly managed by the same local L3 Worker, a
failed task requests cancellation of the other active tasks in that L3 run.
The parent checks each mailbox entry's identity before publishing the request.
The native wait sets the cancellation flag in the active invocation's private
result storage. AICPU polls it even while scheduling makes progress. After a
cancellation attempt the runner discards the storage at last use.
The peer reports `SIMPLER_ERROR_PEER_RUN_FAILED` (`400101` on A2/A3 TMR) unless
an earlier local error already owns the primary result. This is a runtime
status, not an additional value accepted by `report_kernel_error`.

Cancellation uses the same cooperative core exit and registered-request drain.
It does not manufacture missing notifications, prove remote retirement, or
make a failed Worker reusable. AICPU and stream errors still propagate.
Treat cancelled outputs as invalid. Remote or nested L3 propagation, HBG, A5 and direct Kernel
mode require separate cancellation protocols. Checks belong before the unsafe
operation and must respect the operator's valid shape, masking, and index
semantics. The runtime does not insert checks into existing kernels.

---

## 2. SPMD execution context

The runtime context exposes three topology values plus device configuration
shared by every incore kernel on the Worker:

| Accessor (use these) | Returns | Lifetime | Source |
| -------------------- | ------- | -------- | ------ |
| `get_block_idx(args)` | logical block index in `[0, block_num)` | per-dispatch | `LocalContext.block_idx` |
| `get_block_num(args)` | total logical blocks for this task | per-dispatch | `LocalContext.block_num` |
| `get_sub_block_id(args)` | AIV lane in cluster (0 = AIV0, 1 = AIV1) | per-core, init once | `GlobalContext.sub_block_id` |
| `get_dma_workspace(args, DMA_WORKSPACE_SDMA)` | SDMA workspace GM pointer, or `nullptr` | Worker lifetime | A5 HBG uses `PercounterControl`. TMR and A2/A3 HBG use `GlobalContext`. |
| `get_l2_cache_offset(args)` | distance to this device's nocache GM alias, or zero | Worker init | `GlobalContext.l2_cache_offset` |

`sub_block_id` is **only meaningful for AIV kernels in MIX tasks**.
AIC kernels and single-AIV tasks should not depend on it. AIV0 is the
"left" lane, AIV1 the "right" lane; they execute the same kernel
binary and use `sub_block_id` to pick which half of the work they own
(for example: head 0 of a `(head0, head1)` pair vs head 1).

The scheduler initialises `GlobalContext.sub_block_id` once per AIV core at
startup, based on each core's position in its cluster
(`scheduler_cold_path.cpp::SchedulerContext::init`).

An owned program Worker on A2/A3 or A5 initializes the SDMA workspace before
the first run. TMR and A2/A3 HBG copy the SDMA address into each core's
`GlobalContext`. On A5 HBG the AICPU publishes the address in
`PercounterControl` before START. The kernel reads it through its lane's
image pointer, even for tasks that never request deferred completion.

Use `get_dma_workspace(args, DMA_WORKSPACE_SDMA)` for local prefetch without
a communication domain. On `a5sim`, the [HBG example](../examples/a5/host_build_graph/prefetch_async_demo/)
and [TMR example](../examples/a5/tensormap_and_ringbuffer/prefetch_async_demo/)
exercise address injection with inert scratch. For peer SDMA, request
[`workspace_engines=("sdma",)`](comm-domain.md#sdma-workspace-and-peer-access)
on a supported domain and read `comm_workspace<CommWorkspaceKind::SDMA>(*ctx)`.
URMA and RDMA workspaces belong to their communication domains. Read them
from the corresponding `CommContext` with `comm_workspace<CommWorkspaceKind::URMA>(*ctx)`
or `comm_workspace<CommWorkspaceKind::RDMA>(*ctx)`.

On A5, [local prefetch](comm-domain.md#a5-local-l2-prefetch) uses
`pto::TPREFETCH_ASYNC(src, ctx)`. Check `event.valid()` on hardware and
wait on the issuing AIV. The default session uses UB bytes `[0, 256)`
and sync ID 0. Keep the source alive until completion, including after a
poll timeout. Use one active session per queue when combining prefetch
and peer transfers.

Every event submitted through the ISA workspace must be waited
before the kernel returns or registered with the runtime's deferred-completion
mechanism.
An invalid kind or unprovisioned slot returns `nullptr` and must not be used to
submit DMA work. `LocalContext` is rewritten by `build_payload()` before each
dispatch.

The L2 offset is queried from the driver once and copied into every core's
`GlobalContext` during scheduler cold start. Read it once at `kernel_entry`;
zero means that the device exposes no nocache alias and leaves an address
unchanged. See [L2 Cache Bypass](l2-cache-bypass.md) for the native CANN
delivery path, why it cannot configure a text-only incore payload, and the
remaining PTOAS handoff.

### Enabling deferred completion on A5 HBG

Use `args.launch_spec.set_may_defer(true)` for a task that can call
`get_async_ctx` to register deferred completion. A MIX launch must enable
the option if any participating role can register it. The default is `false`.

With the declaration set to `false`, the calendar skips checking for
deferred completion from that producer. Consumers still wait on their
other inputs, including any deferred completion from other producers.
Calling `get_async_ctx` without enabling deferred completion reports
`SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED`.

### External ordering constraints on A5 HBG

Set `args.launch_spec.set_phase_anchor(true)` on tasks that publish or wait
for a remote signal, including tasks recorded inside a Graph. Mark both ends
when the local DAG cannot express their ordering. In a phase with an anchor,
the planner keeps partial barriers justified by DAG dependencies and skips
optional waits between independent branches. This includes collecting Cube
returns across Vector lanes and aligning a Cube exit with an unrelated MIX.
For ordinary tasks the anchor also preserves submission order relative to
Graph invocations in cold and trained calendars. Use DAG edges for local
dependencies. A synchronous task can need an anchor even when `may_defer`
is false.

### Logical vs physical block_dim

`get_block_num(args)` returns the **logical** block count baked into
this task. It is **not** the same as the physical AICore-block count
that the runtime launches:

| Symbol | Meaning |
| ------ | ------- |
| `rt_available_cluster_count()` | Number of physical AICore blocks this run launches — the whole device; there is no per-call knob. |
| `get_block_num(args)` | Logical block count requested by this task's `LaunchSpec`; the scheduler assigns each block its own `block_idx`. |

When the device reports 24 clusters and a task requests one logical block,
that task does not execute once on every physical cluster. Multiple logical
blocks can be dispatched in batches as compatible cores become available.
`require_sync_start` requests admission of one task's fitting cohort; it does
not reserve resources for another task or a remote producer. Cohort blocks
can enter at different times. A kernel that requires a rendezvous between
blocks must perform that synchronization itself. See the
[TMR task dependency and progress constraints](aicore-kernel-programming/task-progress.md)
before adding waits between logical blocks or tasks.

### Each block must write to its own cache line

**Two AICore blocks running on different cores must never write to the
same cache line.** This is a hardware constraint, not a software policy.

Each core holds its own copy of a cache line; on `dcci` (clean+invalidate)
it writes back the **entire 64-byte line** (16 `float`s on a2a3), including
the bytes it never touched — which in its copy are stale. When N cores each
write a different element of the *same* line and flush, the last core to
flush wins and overwrites every other core's element with a stale value.
There is no per-element flush; `dcci` granularity is one whole cache line.

So a kernel like this is **wrong** on silicon (it happens to pass on `sim`,
which models no cache):

```cpp
// BROKEN: out has block_num elements packed into one cache line; every
// block flushes the whole line -> last-writer-wins -> [0,0,0,last].
out[block_idx] = value;
dcci(&out[block_idx], SINGLE_CACHE_LINE, CACHELINE_OUT);
```

The fix is to give each block a cache-line-isolated output region — stride
each block's output by at least one cache line (`>= 16` `float`s on a2a3),
or have each block write a full cache-line-aligned tile (the usual case:
real kernels write a head / row / tile per block, which is already aligned):

```cpp
constexpr int CACHE_LINE_FLOATS = 16;            // 64 B / sizeof(float)
out[block_idx * CACHE_LINE_FLOATS] = value;      // distinct line per block
dcci(&out[block_idx * CACHE_LINE_FLOATS], SINGLE_CACHE_LINE, CACHELINE_OUT);
```

See [hardware/cache-coherency.md](hardware/cache-coherency.md) for the full
`dcci` / cache-line model.

---

## 3. Use logical IDs for task partitioning

Use the runtime accessors in §2 to split a task across blocks and lanes.
The no-argument CCE intrinsics describe the hardware launch. The scheduler
can dispatch different logical tasks to the same physical core.

In [#900](https://github.com/hw-native-sys/simpler/issues/900), both MIX
lanes read zero from `get_subblockid()`. They computed the same heads and
left half of the output unwritten. Use `get_sub_block_id(args)` for the
logical lane, even when the hardware ID appears to match.

Physical resources have a different owner. On A5 the [native SDMA
implementation](comm-domain.md#a5-local-l2-prefetch) uses
`get_block_idx() * get_subblockdim() + get_subblockid()` to select the
issuing AIV's queue. Its full-width test compares the task width
with the hardware launch width, `get_block_num() * get_subblockdim()`.
The input and output offsets still use `get_block_idx(args)`.

### Porting checklist

When porting logical task partitioning from a native CANN kernel:

```text
get_subblockid()        →  get_sub_block_id(args)
get_block_idx()         →  get_block_idx(args)
get_block_num()         →  get_block_num(args)
```

Plumb `args` (or just `block_idx`, `block_num`, `sub_block_id` as
plain `uint32_t` arguments) down to the helpers that assign work.

PR #899's resolution
([commit `0964b4`](https://github.com/hw-native-sys/simpler/pull/899/commits))
is a worked example — the AIC and AIV classes grew `pto_block_idx`,
`pto_block_num`, `pto_sub_block_id` parameters threaded all the way
down from `kernel_entry` into `UnpadAttentionDecoderAic::SetArgs` and
`UnpadAttentionDecoderAiv::SetArgs`.

### When the no-arg call is inside the pto-isa tile-pipe library

The porting checklist above assumes you own every `get_subblockid()` call
site. You do **not** when the kernel drives the pto-isa tile-pipe library
(`TPUSH` / `TPOP` / `TFREE` with `TileSplitAxis::TILE_UP_DOWN` or
`TILE_LEFT_RIGHT`): those templates compute per-AIV FIFO offset from the
**no-arg** `get_subblockid()` internally
(`TPush.hpp::pushVec2GMFiFo` / `popVecTileFromGMFiFo`), and you cannot
thread `args` into a third-party library template.

**Recommended usage** (see [`docs/tpush-tpop.md`](tpush-tpop.md)):

- Call `TPUSH` / `TPOP` / `TFREE` directly — record, back-pressure, and
  `TILE_UP_DOWN` lane offset are already implemented inside those templates.
- Do **not** add manual `pipe.prod.record()` or batch `setRecordStatus(false)` /
  `setAllocateStatus(false)` / `setFreeStatus(false)` unless a reviewed pipeline
  analysis requires it.
- Do **not** `setEntryOffset(get_sub_block_id(args) * …)` for lane split when
  `get_subblockid()` is correct — the library already adds
  `get_subblockid() * tile_bytes_per_lane`.
- For **non-tile-pipe** GM addressing (output rows, head partitioning), keep
  using `get_sub_block_id(args)` from this header.

**Do not** bridge `get_subblockid()` with a file-scope cache:

```cpp
// WRONG — hides per-core state from the orchestrator.
[[block_local]] static int32_t lane;   // per-core static
#define get_subblockid() lane          // redirect the library's no-arg call
// ... lane = get_sub_block_id(args); once in kernel_entry
```

The link step resolves the `.text` relocation such a static needs (§4), so this
loads — but it is still the wrong shape: it hides per-core state the
orchestrator cannot see, behind a macro that silently changes what a library
template computes. If onboard `get_subblockid()` does not match
`get_sub_block_id(args)`, prefer fixing platform/launch identity; until then add
the lane split explicitly with `setEntryOffset` computed inline from
`get_sub_block_id(args)` (see the `run_aiv` `setEntryOffset` call sites in
[`spmd_paged_attention/kernels/mix/paged_attention_parallel.cpp`](../tests/st/a2a3/tensormap_and_ringbuffer/spmd_paged_attention/kernels/mix/paged_attention_parallel.cpp)).

---

## 4. The AICore loader runs a linked `.text`

simpler loads a kernel by copying the **literal `.text` section bytes** and
jumping to offset 0. On A2/A3 and A5,
[`KernelCompiler.compile_incore`](../simpler_setup/kernel_compiler.py) uses
`-ffunction-sections` to give `kernel_entry` its own input section. It passes
`-e kernel_entry` to `ld.lld` to set the ELF entry address. A linker script
places `.text.kernel_entry` before the remaining code in the output `.text`.
Symbol ordering alone can leave other code ahead of the entry in large images.

The linker applies ELF relocations (`.rela.text`) and folds out-of-line
template instantiations (`.text._Z*` COMDAT groups) into the same `.text`.
Changing `--image-base` leaves the position-independent `.text` bytes
unchanged. The device load address must still satisfy the section's
`sh_addralign` and the loader's minimum alignment of 16 bytes.

[`extract_text_section`](../simpler_setup/elf_parser.py) rejects these
sections by type and name, so custom section names can escape the checks.

- `SHT_PROGBITS` sections named `.text.*`
- `SHT_RELA` sections whose names start with `.rela.text`
- Nonempty `SHT_PROGBITS` sections with `SHF_ALLOC` named `.rodata` or `.rodata.*`

When the ELF symbol table contains `kernel_entry`, the parser also checks
that it belongs to `.text` and points to its first byte. An offset entry
would send the loader to the wrong function. Unresolved `BL`/`B` instructions with
`imm26 = 0` can cause CANN 507018 watchdog timeouts or silently incorrect
partial output (issue #900, PR #830 / issue #831).

What linking does and does not rescue:

| Cause | Why it relocates | Status |
| ----- | ---------------- | ------ |
| Out-of-line call to another function (a non-inlined `static` helper, or a template instantiation emitted to its own section) | `BL <fn>` needs an `R_AARCH64_CALL26` relocation | Resolved by the link, provided the linker keeps `kernel_entry` first. `__attribute__((always_inline))` on the call chain still avoids the question entirely and keeps the payload smaller |
| Reading a non-const global / `static` / `[[block_local]]` variable | The address load needs a relocation against the data symbol | Resolved by the link: block-locals merge into one `.bl_uninit` region and each reference gets its true offset. Still prefer passing the value as an argument down from `kernel_entry` — a per-core global is state the orchestrator cannot see |

That second row is why CANN AscendC kernels load at all: AscendC declares
`g_vecTPipePtr` / `g_cubeTPipePtr` and `g_kfcClient` as block-local globals in
separate `.bl.uninit.*` sections, and they cannot all sit at offset 0. Without
the link, whichever one is not first silently aliases onto another's slot.

Verify a kernel image before chasing a device hang:

```bash
readelf -SW kernel.elf | grep -E '\.text'   # want only ".text"
readelf -rW kernel.elf                      # want: no relocation entries
readelf -sW kernel.elf | grep kernel_entry  # want: value == .text address
```

---

## 5. Hard constraints — what AICore physically cannot do

These are not design preferences; the hardware refuses or the chip
hangs. They cap what protocol the kernel author can ask of the AICore
side. Confirmed on a3 silicon — see
[`docs/hardware/mmio-performance.md`](hardware/mmio-performance.md)
for the measurements and
[`docs/investigations/2026-06-aicore-mmio-to-spr.md`](investigations/2026-06-aicore-mmio-to-spr.md)
for the verdict trail.

- **No SPR-write to `DATA_MAIN_BASE`.** `MOV DATA_MAIN_BASE, x` is
  rejected at compile time — the CCEC backend has no destination
  encoding for that SPR. Only `MOV %0, DATA_MAIN_BASE` (read self) is
  available. Use the `=l` constraint to accept either uint32 or
  uint64; `=r` rejects uint64.
- **No load or store into the SPR MMIO window.** Issuing a
  `LDR`/`STR` from inside an AICore at `peer.reg_addr + offset` (or
  your own `reg_addr + offset`) hangs the AICore. The CCECPU monitor
  kills `aicpu-sd` 50 s later. This applies symmetrically to peer
  cores' DMB, peer cores' COND, and any other AIC_CTRL register —
  the chip only accepts SPR-window transactions from AICPU.
- **DMB is hardware-unidirectional.** Combining the two above, an
  AICore has no path to mutate any DATA_MAIN_BASE — its own or a
  peer's. If a protocol needs an AICore to publish a value into DMB,
  route through GM (write field + `dcci`, see
  [`cache-coherency.md`](hardware/cache-coherency.md)) and let an
  AICPU thread forward the value into DMB by MMIO STR.
- **COND is the only AICPU-visible per-task signal an AICore can
  emit.** `write_reg(RegId::COND, MAKE_FIN_VALUE(task_id))` (or
  `MAKE_ACK_VALUE`) is the production path — the SPR write retires
  in ~5–10 ns and lands at the COND MMIO register that AICPU's
  scheduler polls.

If a kernel needs to publish anything other than a per-task COND
update — for example, a counter, a profiling slot, or a
ring-buffer-style record — it must go through GM with `dcci`. There
is no "fast direct register" alternative on the AICore side.

### 5.1 AIC vs AIV on SPR self-access — single-run measurements

These were sampled on a3 silicon during the experiment that produced
[`mmio-performance.md`](hardware/mmio-performance.md). They are
single-run readings; treat as "the direction of the surprise is solid,
the exact magnitude needs verification before you optimise on it."

- **AIC and AIV are indistinguishable on a hot SPR self-cadence path.**
  A tight loop of `set_cond(FIN) + read_reg(DMB)` runs at ~9.7 ns /
  iter on both AIC and AIV. This **refutes** the commonly-stated
  hypothesis that AIC SPR writes trigger a pipeline flush that AIV
  avoids. If you've seen a kernel slowdown attributed to "AIC SPR
  pipeline penalty," look for the real cause elsewhere — the bare
  set_cond + read_reg cost is the same on both engines.
- **AIC tolerates rotating SPR write targets; AIV does not.** A
  tight loop of `STR` cycling across N distinct SPR target registers
  costs ~5 ns / STR on AIC (no extra cost vs same-target). On AIV the
  same loop costs ~26 ns / STR (about 5× slower than same-target).
  Direction is opposite of the obvious guess ("AIC has more cube
  state, so target switching should hurt more"). Practical
  implication: AIV kernels that publish across multiple SPRs in a
  tight loop pay a per-switch tax that AIC kernels don't; if you can
  batch writes to one SPR before moving to the next, do so on AIV.

Both findings come from one sample. Re-verify before relying on
either as a design constraint. The
[`aicore-notification-perf`](../tools/cann-examples/aicore-notification-perf/)
tool's producer kernel is the closest scaffolding — its `producer.cce`
already has a mode-aware tight-loop runs on AICore with AICPU-side
tick capture. Extending it to time the AICore-internal
`set_cond + read_reg` cadence (Phase 5) or rotating-target SPR writes
(Phase 6) is the minimum work — add a new `NotifPerfMode` value, a
matching branch in `producer.cce`, and result fields the consumer
sums into the existing `NotifPerfResult`. Build the producer once
with `-DCCE_AICORE_ARCH=dav-c220-cube` for AIC and once with
`-DCCE_AICORE_ARCH=dav-c220-vec` for AIV; both findings need the
AIC/AIV comparison to be meaningful.

## Reporting invalid kernel data

For A2/A3 TMR and A5 HBG, check data-dependent indices before computing a
memory address, or before publishing a computed index as an output. Apply the
operator's valid-row and mask rules before the check. Pass the argument number
and bounds when the caller needs the offending value.

```cpp
#include "kernel_error_api.h"

// Inside kernel_entry, after reading a valid row's signed index.
if (index < 0 || index >= vocab_size) {
    auto ctx = get_kernel_error_ctx(args);
    KernelErrorDetail detail{index, 0, vocab_size, 0};  // argument 0, upper bound exclusive
    report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE, detail);
    return;
}
```

The two-argument form reports just the error code. A negative `arg_index`
also reports the code alone. The first report wins, including its choice
of whether to supply argument details. The scheduler associates
the failure with its task, function and block before consumers can run. In
Program mode the Host can read the original error from that execution's result.
In Kernel mode the framework observes failure when it synchronizes the
execution stream or replays the captured graph. On A2/A3 TMR a kernel waiting
for a peer can poll `kernel_cancel_requested(ctx)` from `kernel_cancellation_api.h` and
return when cancellation is requested.

After a failed dispatch the caller stops submitting dependent work. The
runtime retains buffers and communication resources while a participant or
asynchronous request may still use them. Successful work on a new stream
only establishes the health of that particular operation.

## 6. Related

- [`docs/l2-cache-bypass.md`](l2-cache-bypass.md) — why native CANN's
  `.ascend.meta` / `.data` patching cannot configure a text-only incore payload,
  and the args-based nocache-offset contract used instead.
- [`src/a2a3/runtime/tensormap_and_ringbuffer/common/intrinsic.h`](../src/a2a3/runtime/tensormap_and_ringbuffer/common/intrinsic.h)
  — declarations of the args-based accessors and the
  `LocalContext` / `GlobalContext` layout. Same file for a5 under
  `src/a5/runtime/tensormap_and_ringbuffer/common/intrinsic.h`.
- [`src/a2a3/runtime/tensormap_and_ringbuffer/docs/SUBMIT_BY_CLUSTER.md`](../src/a2a3/runtime/tensormap_and_ringbuffer/docs/SUBMIT_BY_CLUSTER.md)
  — how the orchestration side dispatches AIC + AIV0 + AIV1 as a
  single MIX task (the producer of the `sub_block_id` distinction).
- [`docs/scheduler.md`](scheduler.md) — how the scheduler turns a
  submitted task into a per-core dispatch payload (the writer of
  `LocalContext`).
- Examples worth reading as templates:
  `tests/st/a2a3/tensormap_and_ringbuffer/spmd_paged_attention/`
  (single-AIV SPMD) and
  `tests/st/a2a3/tensormap_and_ringbuffer/spmd_multiblock_mix/`
  (MIX with both AIV lanes).
