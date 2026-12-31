# Dynamic Linking and Thread-Local Storage

This document describes how shared libraries are loaded, symbols are resolved,
and per-thread state is managed across simulation and onboard platforms.

Build and deploy the Worker and host runtime together. They share the
`PipelineContract` and `NativeRunDescriptor` layouts defined in
[`runtime_c_api.h`](../src/common/worker/runtime_c_api.h). Rebuild both
when either layout changes. Before creating a context, the Worker checks
the runtime's resource declaration and pipeline depth.

## SO Loading Hierarchy

### Simulation

```text
Python process (ChipWorker)
  |
  dlopen(host_runtime.so, RTLD_NOW | RTLD_LOCAL)        ← host SO
    |
    +-- DeviceRunner::ensure_binaries_loaded()
    |     |
    |     +-- dlopen(aicpu_sim_XXXXXX, RTLD_NOW | RTLD_LOCAL)    ← AICPU SO (temp file)
    |     |     |
    |     |     +-- dlopen(libdevice_orch_<PID>.so, RTLD_LAZY | RTLD_LOCAL)  ← orch SO (temp file)
    |     |
    |     +-- dlopen(aicore_sim_XXXXXX, RTLD_NOW | RTLD_LOCAL)   ← AICore SO (temp file)
    |
    +-- DeviceRunner::upload_chip_callable_buffer()
          |
          +-- for each child: dlopen(kernel_<func_id>_XXXXXX, RTLD_NOW | RTLD_LOCAL)  ← kernel SOs (temp file, per child)
```

### Onboard

```text
Python process (ChipWorker)
  |
  dlopen(host_runtime.so, RTLD_NOW | RTLD_LOCAL)        ← host SO
    |
    +-- DeviceRunner (handle-based, one per ChipWorker)
    |     |
    |     +-- LoadAicpuOp::BootstrapDispatcher()
    |     |     |
    |     |     +-- rtAicpuKernelLaunchExWithArgs(KERNEL_TYPE_AICPU_KFC)
    |     |           dispatcher writes <hostPid>_<localDeviceId>/simpler_inner_<fp>_<device_id>.so
    |     |
    |     +-- LoadAicpuOp::Init()
    |     |     |
    |     |     +-- rtsBinaryLoadFromFile(...)       ← register preinstall runtime SO
    |     |     +-- rtsFuncGetByName(...)            ← cache AICPU entry handles
    |     |
    |     +-- rtsLaunchCpuKernel(...)                ← per-task AICPU launches
    |     +-- rtRegisterAllKernel(aicore_binary)     ← CANN kernel registration
    |
    +-- dlopen("libascend_hal.so", RTLD_NOW | RTLD_LOCAL)  ← CANN HAL (profiling only)
```

Key difference: onboard does **not** dlopen AICPU/AICore as host-side SOs.
The runtime AICPU SO is uploaded per runner into CANN's process directory through
the dispatcher bootstrap, then registered and launched by CANN runtime handles.
TSD removes the process directory at session teardown.
AICore remains a CANN-registered binary blob.

## RTLD Flags and Rationale

### Host Runtime SO: `RTLD_NOW | RTLD_LOCAL`

`RuntimeModule` owns one dynamic-loader reference. Its required symbol lookup
throws on a missing export. Optional lookup returns null. Build and deploy
`_task_interface` and the host runtime libraries from the same Simpler
revision. Both Program and Kernel initialization resolve the required
exports before creating a device context. A loader that requires an export
absent from its runtime fails at this step in either mode.

The runtime stays local so identically named entries in TMR and HBG do not
interpose on each other. Simulation's process-wide `libcpu_sim_context.so`
is loaded separately with `RTLD_GLOBAL`; it supplies the PTO-ISA hooks reached
by `dlsym(RTLD_DEFAULT, ...)`, including shared storage and task identity.
Those hooks do not require global visibility for the host runtime itself.

The context binding and each opaque native-run storage slot share the module
owner. A storage move transfers both its bytes and its code reference; freeing
the bytes precedes dropping that reference. Successful close destroys the
context and releases native storage before dropping the binding's module
reference. Failed initialization clears uncommitted bindings before its local
module owner exits. Failed close keeps the binding for retry.

If destruction cannot prove teardown, the context and abandoned storage remain
retained and their module is kept loaded for the process lifetime. Ordinary
C++ reference destruction cannot unload code that retained state may call.
This is terminal retention, not proof that device work stopped. The framework
adapter retains the original run and its module through recorded model uses;
the [common execution contract](design/native-capture-common-contract.md)
defines that last-use boundary and checked cleanup.

`-fno-gnu-unique` permits actual unload after the final reference on supported
ELF builds. The process-owned simulator context retains its separate lifetime.

### Inner SOs: `RTLD_LOCAL`

All SOs loaded by DeviceRunner (AICPU, AICore, kernel, orchestration) use
`RTLD_LOCAL` to prevent symbol pollution between them. Functions that inner
SOs need from the host SO are passed via explicit function pointer injection
(see "Function Pointer Injection" below).

### Orchestration SO

Loaded from a temp file. Which side loads it, with which flags, and which ops
table it calls through all differ by runtime:

| Runtime | Loaded by | Flags | Ops table |
| ------- | --------- | ----- | --------- |
| `tensormap_and_ringbuffer` | the AICPU executor | `RTLD_LAZY \| RTLD_LOCAL` — not all symbols may be referenced | `RuntimeOps`, reached through `RuntimeContext` |
| `host_build_graph` | the host | `RTLD_NOW \| RTLD_LOCAL` | `OrchOps`, reached through `OrchContext` |

`host_build_graph` orchestrates on the host, so its orchestration SO never
reaches the AICPU at all, and the context it calls through carries only host
state — none of it travels in the image uploaded to the device. Either way the
SO communicates with its runtime through the function pointer table, not direct
symbol linkage.

Both tables are a binary ABI without size or version negotiation.
Orchestration SOs and their runtime must therefore be built from the same
simpler revision. Changing a table's field count, order, or signatures
invalidates previously built orchestration SOs; cached or prebuilt artifacts
must be rebuilt before they are loaded by the updated runtime.

**File path collision**: all runtimes write the orch SO to
`/var/tmp/libdevice_orch_<PID>.so`. Safe in serial execution (each task
dlcloses before the next writes), but would conflict in parallel in-process
execution.

### CANN HAL: `RTLD_NOW | RTLD_LOCAL`

`libascend_hal.so` is loaded only for performance profiling (SVM memory
mapping via `halHostRegister`/`halHostUnregister`). The handle is cached
in a file-scope `g_hal_handle` and never explicitly dlclosed.

## All dlsym(RTLD_DEFAULT) Calls

| Symbol | File | Used by | How it works |
| ------ | ---- | ------- | ------------ |
| `pto_cpu_sim_set_execution_context` | PTO ISA `cpu_stub.hpp` | Kernel `set_execution_context()` | Sim: injected via `set_sim_context_helpers` (bypasses dlsym) |
| `pto_cpu_sim_get_execution_context` | PTO ISA `cpu_stub.hpp` | Kernel `get_block_idx()` etc. | Sim: same injection mechanism |
| `pto_cpu_sim_get_shared_storage` | PTO ISA `cpu_stub.hpp` | TPUSH/TPOP shared state | Provided by the process-global simulator context |
| `pto_cpu_sim_get_task_cookie` | PTO ISA `cpu_stub.hpp` | Kernel `get_task_cookie()` | Provided by the process-global simulator context |
| `halMemAlloc` / `halMemFree` | Onboard `device_malloc.cpp` | AICPU device memory | Resolved once, cached in statics |
| `halGetDeviceInfoByBuff` | Onboard `host_regs.cpp` | Core validity query | a2a3 only |
| `halMemCtl` | Onboard `host_regs.cpp` | Register address mapping | a2a3 only |
| `halResMap` | Onboard `host_regs.cpp` | Per-core register mapping | a5 only |

The first two are called from AICore SO code (via `inner_kernel.h` macros).
They were converted from `dlsym(RTLD_DEFAULT)` to function pointer injection
through `set_sim_context_helpers()`, so they work under both `RTLD_GLOBAL`
and `RTLD_LOCAL`.

The next two (`get_shared_storage`, `get_task_cookie`) are called from PTO ISA
template code instantiated **inside kernel SOs** — not the AICore SO. Function
pointer injection into the AICore SO cannot reach them. They resolve against the process-global simulator context; the host runtime
remains local.

The HAL symbols are onboard-only. CANN's scheduler process pre-loads
`libascend_hal.so` into the global scope before launching AICPU kernels.

## Function Pointer Injection

To avoid `dlsym(RTLD_DEFAULT)` in inner SOs loaded with `RTLD_LOCAL`,
DeviceRunner passes function pointers after dlopen:

**AICore SO** (`set_sim_context_helpers`):

```text
DeviceRunner → dlsym(aicore_handle, "set_sim_context_helpers")
             → set_helpers(pto_cpu_sim_set_execution_context,
                           pto_cpu_sim_set_task_cookie,
                           platform_get_cpu_sim_task_cookie)
```

**AICPU SO** (`set_aicpu_sim_context_helpers`):

```text
DeviceRunner → dlsym(aicpu_handle, "set_aicpu_sim_context_helpers")
             → set_helpers(platform_set_cpu_sim_task_cookie)
```

These injected function pointers are stored as globals in the respective SOs
and called instead of `dlsym(RTLD_DEFAULT)`.

## Thread-Local Storage

### Design Principle

**No C++ `thread_local` in any SO that gets dlclosed and re-dlopen'd.**
C++ `thread_local` uses ELF TLSDESC on aarch64, which has known issues
with dlclose/re-dlopen cycles in older glibc versions. The sim platform
uses `pthread_key_t` (POSIX TLS) for per-thread state in framework SOs.

### Module-owned scalar thread state

`ModuleThreadValue<T>` stores small trivially-copyable values in pthread slots,
one key per pointer-sized word. It does not allocate owning objects per thread
or register thread-exit callbacks. Each module owns its keys and deletes them
at unload, after callers have quiesced; a caller thread may remain alive after
its last call into the module. Pointer values are borrowed, never freed by the
selector. This requires the existing `-fno-gnu-unique` build contract on GCC.

Partial key creation releases only keys already acquired. Required updates
return an error or throw; a failed multiword update restores the complete prior
value. A failed rollback or mandatory restore terminates rather than returning
with a potentially dangling selector. Optional caches disable reads for the
whole cache after a binding failure and return their initial value thereafter.
Host-phase lane failures count as dropped records in the exported JSON, including
passes with no stored events; per-kind totals omit events denied a lane.
Notification suppression uses a mutex-protected list of live stack scopes when
TLS setup fails. This allocation-free fallback suppresses only the scope's
thread; other threads still publish genuine credit progress. Nested rollback
scopes remain quiet without manufacturing their own retry notifications.

The host-phase lane/generation and thread-ID caches, per-producer record buffers,
submission timing and notification suppression use this storage. These are
module-local values, not the shared host-log state. Recorder scratch and prepare
transaction ownership are separate migrations; this helper does not make it
safe to unload a module while a thread is executing its code.

On 64-bit hosts, the trace lane/generation cache uses two keys, the thread-ID
cache one, the record-buffer selector two, and notification suppression one per
module instance when initialized. Each orchestration module uses two more keys
for submission timing only when its bound ops table provides `record_orch_phase`.
Once initialized, those keys remain owned until module unload.
The record buffer owns its write cursor; pthread slots change only on pass/buffer
changes. A context admits at most 64 callable IDs, but pthread key capacity is
process-wide: independently loaded modules across contexts and other libraries
share that budget. Additional threads reuse the same keys. Unregistration returns
keys only when the last loader reference is released and the module really unloads.

### All TLS Variables

HBG recorder storage is worker-owned. Borrowed worker-storage pointers and
active-recording identities use module-owned pthread keys without thread-exit
callbacks. Direct recordings borrow bounded reusable scratch from their graph
state; no recording payload is owned by TLS.

The prepare transaction owns its dependency capture session and workspace claim
ledger through success, rollback and exception cleanup. Selectors only borrow
these objects and are cleared before their storage dies. Recursive prepare on
the same thread is rejected, including calls naming a different context. A failed
selector binding leaves its previous value intact and fails the operation; a
failed restore terminates rather than leaving a dangling borrowed pointer. Key
initialization failures remain unavailable until module reload.

`HostDependencyCaptureScope` receives the current prepare's enable flag. An
enabled scope creates a session; a disabled scope allocates no capture storage.
There is no capture configuration retained on the calling thread between sessions.
The orchestration entry still calls `begin_capture()` to start a fresh graph;
restoring a parked graph for export does not start another recording.
`PrepareWorkspaceScope` owns temporary workspace state and the claim ledger.
Its destructor restores selectors and frees the ledger; the prepare paths must
commit or roll back the workspace claims explicitly before that destruction.

`tests/lint/check_reloadable_thread_local.py` rejects new compiler TLS
declarations and unreviewed pthread-key creation sites. This tree has no
compiler TLS exceptions left; every `pthread_key_create` site has an inventoried
owner. Third-party PTO ISA TLS is outside this source-tree check.

HBG exports paired `simpler_runtime_acquire_host_services` and
`simpler_runtime_release_host_services` hooks. RuntimeModule acquires one lease per
loader owner; the last safe release closes admission, drains and joins the recorder
pool, and shuts down the host transfer copy pool
(`simpler::host_transfer::shutdown_transfer_copy_pool()`) before dlclose. Missing both hooks is supported for runtimes without these
services; a partial pair or failed acquire rejects the load. Terminal abandonment
retains the loader reference and lease together. Lifecycle release must run outside
recorder workers, after the owner's binds and native runs have finished.
The declarations, function types and ownership contract are centralized in
`src/common/worker/runtime_host_services.h` and shared by loader and runtime.

| Variable | Storage | SO | Purpose |
| -------- | ------- | -- | ------- |
| Task and L3 run submitter token | `ModuleThreadValue` | `_task_interface` | A thread keeps one non-reused number. If unavailable, the waiter uses a condition variable. |
| host-phase lane/generation and thread ID | `ModuleThreadValue` | host runtime SO | Borrowed producer identity; generation rejects stale passes |
| `HostPhaseProducerLane` | `ModuleThreadValue` | producing host module | Buffer identity only; exclusive buffer owns the write cursor |
| `RtSubmitPhaseState` | `ModuleThreadValue` | orchestration SO | Per-thread submission timing; no keys when the bound runtime lacks phase recording |
| `SuppressSelfNotify` depth | `ModuleThreadValue` with stack-scope fallback | host module | Suppress this thread's rollback notifications |
| `g_reg_base_key` | `pthread_key_t` | AICore SO | Per-core simulated register base address |
| percounter Scalar recorder | `pthread_key_t` | profiled AICore simulation SO | Borrows a lane-stack recorder; binding clears before the stack expires, key deletes at module unload, no thread-exit callback; uninstrumented TUs allocate no key |
| `g_core_id_key` | `pthread_key_t` | AICore SO | Per-core physical core ID |
| `g_device_id_key` | `pthread_key_t` | Sim Context SO (`libcpu_sim_context.so`) | Per-thread device binding (device_id) |
| `g_subblock_id_key` | `pthread_key_t` | Sim Context SO (`libcpu_sim_context.so`) | Per-thread subblock identity (for TPUSH/TPOP) |
| `g_cluster_id_key` | `pthread_key_t` | Sim Context SO (`libcpu_sim_context.so`) | Per-thread cluster identity (for TPUSH/TPOP) |
| affinity executor index | `AffinityTlsKey` | AICPU SO | Fixed module-owned record pool; each record points at a simulated thread stack cell or an onboard classification slot and is recycled on unbind |
| recorder storage / active recording | `ModuleThreadValue` | host runtime SO | Borrowed worker scratch / recording identity |
| dependency capture | `ModuleThreadValue` | host runtime SO | Borrowed prepare-owned session; enabled only by the current prepare |
| workspace plan / claims | `ModuleThreadValue` | onboard host runtime SO | Prepare-owned identity and rollback ledger |
| `g_platform_phase_base` | plain global + `extern "C"` setter | AICPU SO | Device-phase buffer base; published by host (onboard kernel.cpp / sim dlsym), read by the `[STRACE]` phase stamps. Per-thread slotting via the affinity pthread-key index, not TLS. |
| strace `inv`/`depth`/`hid` | process-owned `pthread_key_t` (`SimplerHostTraceState`) | resident `_task_interface` host-log owner; borrowed by runtime/generated SOs | Scalar trace state allocated with `calloc`, freed by libc at thread exit. |
| onboard prepare ownership | `pthread_key_t` | host runtime SO | Rejects same-thread recursive prepare across contexts; the key is deleted when the module unloads. |
| sim prepare admission | `ModuleThreadValue<bool>` | sim platform SO | Rejects same-thread recursive prepare before any state change; the key is deleted when the module unloads. |
| `execution_context` | `thread_local` | Kernel SO (PTO ISA) | Per-thread execution context (fallback, cached values only) |
| `NPUMemoryModel::instance` | `thread_local` | Kernel SO (PTO ISA) | Per-core memory model simulation |

The selectors added here consume a bounded number of keys per loaded module,
not per callable: three for the active recording identity, and one each for
recorder scratch, dependency capture, workspace plan, claims and sim prepare
admission. The lint counts `pthread_key_create` sites, not template
instantiations, so this inventory is the budget of record.

The affinity gate's classification slots remain borrowed throughout executor
execution. The next invocation must wait for all prior executors to stop reading
those slots; gate return, callback admission and reset counters alone do not prove
that lifetime has ended. Within one invocation, a participant invalidates its
previous binding record before claiming a slot, and no participant publishes a
slot until every participant has claimed. Invalidation clears the thread-exclusive
record without writing the previously bound cell, so a stale binding cannot land
in a slot already handed to another thread. Backend classification stays platform-specific,
while `AffinityBindingCohort` owns the common first-error publication and
binding-arrival barrier. Its reset runs only after all participants copied the
result.

The same-build loader/wrapper callback types live in `aicore/sim_core_abi.h`.
See [Core identity and module-owned simulator keys](#core-identity-and-module-owned-simulator-keys)
for key ownership and startup failure handling.

### Sim Context device binding and thread startup

The process-resident `libcpu_sim_context.so` owns the device-binding key. It
stores only an encoded device ID, with no heap value or thread-exit destructor;
releasing a device or unloading a runtime does not delete this shared key.

`pto_cpu_sim_bind_device_checked` returns a pthread error code on key creation
or binding failure, preserving the previous binding. IDs below -1 are rejected;
-1 unbinds. The existing `void pto_cpu_sim_bind_device(int)` symbol retains its
ABI and aborts on failure, since it cannot report an error to an old consumer.
New host runtimes require the matching sim-context library exporting the checked
entry point; legacy consumers can still use the new library.

For a valid launched run, `simpler_wait_run` returns
`SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE` when device attachment fails before drain.
The original attachment error remains in the log; the reserved return code is
an operation failure, not the run's terminal result. `ChipWorker` preserves its
launched state, reports the failed wait, and permits another wait or finalize.
Its finalize path likewise stops before teardown when its wait is incomplete.
Other wait results, including execution errors, record the observer result.
Physical completion is established separately by poll or wait-completion.
Rebuild host consumers and runtime modules together for this return contract;
old consumers that treat every returned integer as completion are unsupported.

`attach_current_thread` reports binding failure before publishing the runner's
device ID. `create_thread` waits for the child's binding result, joins a failed
child, and throws without invoking its body. A successful child owns its scalar
binding until thread exit. For simulated execution, an additional run-owned gate
holds both AICore and AICPU bodies until the entire cohort has been created and
bound. Failure cancels the gate and joins the created threads before returning;
the run retains its launch failure. Partial launches still follow the existing
conservative poisoned-run lifecycle. The gate adds one startup wait per core,
with no work in task dispatch and no extra pthread keys.

If caller-thread binding fails in `simpler_wait_run` or `simpler_finalize_run`,
the entry returns an error without declaring the run drained or releasing its
execution claim and carrier. The caller must retain the run's resources and
retry finalization after binding becomes available; a failed attach is not
proof that simulated worker threads have stopped.

### Core identity and module-owned simulator keys

Each AICore module owns five keys on A2/A3 or nine on A5. The host calls
`initialize_aicore_sim_tls` before launching threads; partial creation releases
only acquired keys and preserves the error until unload. A5's existing key owner
and A2/A3's matching owner delete the keys when the module unloads, after every
core thread has joined. Keys have no thread-exit callbacks and do not own values.

The checked executor wrapper binds keys to cells on its stack. Profiling setters
update those cells without fallible pthread writes during execution. Before any
executor starts, the run's gate collects every AICore binding result, including
Sim Context subblock/cluster identity, and every AICPU affinity binding result.
Failure cancels and joins created threads before releasing their module or run
storage. AICore identity failure is a before-submission refusal; an AICPU startup
failure conservatively retains the existing partial-launch/drain contract.
The process-resident Sim Context also owns a cancellation-register key.
The A2/A3 Host runner binds it before executor startup, reports binding failures
to the same startup gate, and clears it on thread exit. Its value borrows the
run-owned simulated register cell; it has no callback into an unloadable SO.
Compute kernel SOs query the resident context, not runtime-private TLS.

Sim Context's two identity keys are process-resident; their checked setters
return pthread errors, roll back partial key creation and allow later retry.

Simulation AICPU threads and onboard AICPU workers each hold a module-owned
per-thread binding record through one key. The record points at the simulated
thread stack executor index or the module's classification slot and is the
source of identity; invalidating a stale binding clears the record without
writing the cell. Binding snapshots the cell's value; while bound,
set_thread_idx updates the record and the cell, and direct cell writes are not
observed. The key owns a fixed record pool sized to the gate budget and
recycles a record when its thread unbinds. The key registers no thread-exit
callback; a thread that exits without unbinding keeps only its own record
checked out. Direct gate callers must unbind after their last identity use.
Both onboard kernel entries release the binding through `NativeInvocationEntry`
after executor or rejection cleanup and before contributing native completion.
Release failure contributes an error without replacing an existing execution
error. Sim host workers retain their explicit scope cleanup. Onboard workers
bind through a cohort barrier that publishes all binding results before
admitting any survivor.
An onboard binding error rejects the entire cohort. Each caller copies the error
before the last participant resets shared gate state, allowing the next launch
to retry. Failed affinity key creation is also retryable without unloading the
resident AICPU SO. Native entry initialization still runs on binding failure;
each callback retains its index and receives a failed gate result so it can
contribute to invocation completion without entering the executor. Onboard has
already launched AICores at this point: callback 0 first discovers this launch's
core reports and sends EXIT without affinity TLS or executor initialization.
A2/A3 TMR checks the Core-owned `exit_ack`. A5 HBG Calendar checks the full
EXIT word in `Handshake::retired_lifecycle`. Other paths check the COND nonce.
Except on Calendar, the owner closes each acknowledged window, reads it back
and drains the close. All paths publish `post_close_release` only for
acknowledged cores. Callback 0 contributes to completion after this
retirement attempt ends. Startup EXIT bypasses task and profiling initialization
on the cores. Missing reports or ACKs are bounded failures and leave unreleased
cores to host device recovery; a failed native result alone does not authorize
resource reuse or another launch on a poisoned runner. Gate/key retryability
therefore does not imply same-Worker recovery from a device execution failure.
No identity binding failure may silently drop just one required executor. The filter gate requires exactly `total_launched` participants and no
next launch until all prior calls return; a late excess arrival after reset
cannot be distinguished from a new launch without a launch identity.
These internal wrapper/helper symbols require host, AICPU and AICore libraries
from the same build; mixed old/new wrappers are not supported. The public legacy
`pto_cpu_sim_bind_device` ABI is unchanged.

### STRACE ownership across module unload

STRACE borrows one process-owned pthread key through the bound host-log state.
The resident host-log owner creates the key; consumers neither create nor delete
it. Values contain scalar invocation, depth and callable IDs, are allocated with
`calloc`, and use libc `free` at thread exit. Unloading a consumer leaves no
thread-exit callback pointing into that consumer.

Unbound consumers stay silent. Key creation, allocation or assignment failure
disables the affected trace scope; failed assignment frees the unpublished value.
The log owner and consumers must be rebuilt together because the shared state
layout includes the key and invocation counter. See [logging.md](logging.md)
for the owner lifetime and binding contract.

### Known Risks

1. **PTO ISA `thread_local`** variables (`execution_context`,
   `NPUMemoryModel::instance`) are in kernel SOs. The SOs stay loaded across
   runs of a registered callable. The A2/A3 and A5 simulators create fresh
   AICore threads for each run, so their TLS starts fresh too.

## `-fno-gnu-unique`

GCC emits `STB_GNU_UNIQUE` binding for `static` locals in inline/template
functions. glibc marks such SOs as `NODELETE`, making `dlclose` a no-op.
When multiple runtime SOs are loaded sequentially with `RTLD_GLOBAL`, the
first SO's symbols persist and pollute the second.

Applied to sim compilation paths and onboard host runtimes:

- 6 sim CMakeLists (host/aicpu/aicore for a2a3 and a5), `wse` sim host/aicore CMakeLists, and the a2a3/a5/a6 onboard host CMakeLists: `$<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>`
- `toolchain.py` (GxxToolchain, Aarch64GxxToolchain): appended to compile flags

Additionally, `data_type.h::get_element_size()` uses `constexpr static`
instead of `static` to avoid generating UNIQUE symbols at the source level.

## AicpuExecutor::deinit() and SchedulerContext::deinit()

The AICPU SO contains a file-scope static `AicpuExecutor g_aicpu_executor`,
which holds a `SchedulerContext sched_ctx_` member owning all scheduler
state (core trackers, dispatch payloads, drain state, task counters,
core-transition flags, one-time init coordination, etc.).

When the AICPU SO is dlclosed and re-dlopen'd between tasks, the static is
reconstructed. But when the AICPU SO is **reused** (same runtime, consecutive
tasks), `deinit()` resets per-run coordination and bindings before the next
invocation starts. Responsibilities are split so that SchedulerContext owns
its own teardown:

- **A2A3 HBG and A5 TMR**: `SchedulerContext::deinit()` resets its per-run
  execution, coordination, and binding fields (`core_exec_states_` with
  `AICPU_TASK_INVALID`, sync-start drain coordination, task counters,
  completion/shutdown flags, `core_trackers_[t] = CoreTracker{}`,
  `cores_total_num_` / `aic_count_` / `aiv_count_`, `regs_`, `sched_`, and `rt_`)
  using release stores for the coordination atomics. A5 TMR also clears
  `func_id_to_addr_` and `func_id_to_addr_count_`.
  The next `pre_handshake_init()` resets `retirement_state_` and
  `retirement_error_`, plus `core_publications_` on A5 TMR.
  `AicpuExecutor::deinit()` calls
  `sched_ctx_.deinit()`, clears its per-run bindings (`rt` on A2A3 HBG;
  `orch_args_cached_`, `launch_entry_storage_`, and `dep_gen_aicpu_finalize()`
  on A5 TMR while preserving `orch_so_table_`), and calls `reset_entry_state()`
  with per-field release stores over `completion_gate_`, `runtime_init_ready_`,
  `terminal_`, `normal_path_claims_`, `init_done_`,
  `init_failed_`, `hs_setup_done_`, `hs_arrived_`, `hs_thread_seq_`, and
  `thread_idx_` (plus `classify_ready_` / `reset_arrived_` on A2A3 HBG).
  Thread counts and the A5 TMR serial-mode flag use ordinary assignments.
- **A2A3 TMR**: `SchedulerContext::deinit()` resets per-run control,
  teardown-retirement, and binding fields (`sync_start_pending` /
  `drain_attempt` / `drain_ack_tokens_` / `pending_task` / parallel-stage state,
  task counters, completion/shutdown/abort state, `retirement_error_`,
  `released_clean_count_`, `sched_retire_ready_mask_`, `orch_retire_assist_`,
  `cores_total_num_` / `aic_count_` / `aiv_count_`, `regs_`, `sched_`, `rt_`,
  `func_id_to_addr_`, and `func_id_to_addr_count_`) with relaxed stores for
  atomics plus one trailing
  `std::atomic_thread_fence(std::memory_order_release)` under sole cleanup
  ownership (`completion_gate_.claim_cleanup()`). It clears the idle hints and
  resets tracker state via `core_trackers_[t].reset_relaxed()` while retaining
  `CoreTracker::core_id_map_` slots. The next `pre_handshake_init()` clears
  `core_exec_states_` (including `retirement_state`), resets
  `core_publications_`, `idle_deadlines_`, tracker counts and masks.
  In serial mode, `post_handshake_init()` fills the active prefixes of
  `aic_worker_ids_` and `aiv_worker_ids_`. In decoupled mode,
  `pre_handshake_init()` pre-populates `core_trackers_` from cluster indices
  before `hs_setup_done_` so barrier-free peers never race tracker setup.
  Both paths call `set_cluster()` for the assigned triples before
  `CoreTracker::init()` publishes `cluster_count_` with release ordering.
  Readers acquire the count via `get_cluster_count()` or `core_num()` and
  use only the published prefix. If a run shrinks from 72 to 36 cores,
  unused slots can still contain IDs from the larger run.
  `AicpuExecutor::deinit()` calls
  `sched_ctx_.deinit()`, clears `orch_args_cached_`, `launch_entry_storage_`,
  and `dep_gen_aicpu_finalize()` (preserving `orch_so_table_`), and calls
  `reset_entry_state()` using relaxed stores plus one trailing
  `std::atomic_thread_fence(std::memory_order_release)` over
  `completion_gate_`, `runtime_init_ready_`, `terminal_`,
  `normal_path_claims_`, `init_done_`, `setup_failed_`, `init_failed_`,
  `init_error_code_`, `hs_setup_done_`, `hs_arrived_`, `hs_thread_seq_`, and
  `thread_idx_`. The same owner resets
  `aicpu_thread_num_`, `sched_thread_num_`, and `serial_orch_sched_` with
  ordinary assignments.

On A2A3 HBG/TMR and A5 TMR, setup initializes per-core payload constants
and deferred-completion slab pointers and capacity. It resets the slab
count and error code. Entries beyond the count can retain old values.
Dispatch supplies the task-specific fields for the selected core and buffer.
For example, A2A3 TMR's `build_payload()` sets the function address, block
information and task token. It fills the active arguments for a ready task
or supplies `src_payload` so the AICore can fill them for a gated task.

A5 HBG instead owns an `AicoreLifecycle` and resident argument-dump services.
Its per-run reset clears only invocation coordination; retirement proof gates
diagnostic settlement and service cleanup. The final participant selects the
terminal result before executor teardown, and the sole cleanup owner hands it
off afterward. Failed initialization follows the same lifetime obligations and
publishes a failed terminal result. A static executor reused by the next run
must not destroy unresolved owners or reuse backing from unproved retirement.

## SO Handle Caching and Reuse

Registrations of the same `ChipCallable` share the child kernels and a Host
table of `CoreCallable` addresses indexed by `func_id`. The runner releases
these resources when the last registration is removed or the runner shuts down.

At every bind, HBG resolves entries on the Host and writes them into the
current launch image or WSE launch plan. Only TMR exposes the object table
to its device scheduler.

### Simulation

| SO | Caching | Lifecycle |
| -- | ------- | --------- |
| Sim context | Process registry keyed by path | Process lifetime: loaded once with `RTLD_GLOBAL`, never explicitly closed |
| Host runtime | `RuntimeModule` shared by context and native storage | Final reference after successful teardown; terminal failure retains code for process lifetime |
| AICPU | `DeviceRunner::aicpu_so_handle_` | Per-init: loaded lazily by the first `prepare_execution()`, retained across runs, closed by `finalize()` |
| AICore | `DeviceRunner::aicore_so_handle_` | Executor SO reloaded per run, closed after a successful `drain_execution()` (or by final cleanup) |
| Kernel | `ChipCallableBuffer` holds the child SO handles and local objects. TMR reuses the Host table. | `dlopen` per child on first registration, `dlclose` when the runner releases the image |
| Orchestration | `AicpuExecutor::orch_so_table_` | Per-registration (TMR): populated once per registered callable ID, preserved across `deinit()`, released by `release_callables()` / executor destruction |

### Onboard

| Resource | Caching | Lifecycle |
| -------- | ------- | --------- |
| Host runtime | `RuntimeModule` shared by context and native storage | Per runtime group, released after its final proven consumer; terminal failure retains code |
| Dispatcher SO bytes | `DeviceRunnerBase::dispatcher_so_binary_` | Init-only: passed to `LoadAicpuOp::BootstrapDispatcher`, then cleared |
| Runtime AICPU SO | Process-directory file `simpler_inner_<fp>_<device_id>.so` | Uploaded per runner; TSD removes the directory at session teardown |
| AICPU entry handles | `LoadAicpuOp` cached `rtFuncHandle`s | Per-runtime-group: reused by `rtsLaunchCpuKernel` on every task |
| AICore binary | `rtRegisterAllKernel` handle | Lazily registered on the first `launch_aicore_kernel()`, then the cached handle is reused |
| Kernel binaries | `ChipCallable` image in device GM. TMR appends its object table to the image. | Uploaded on first registration and reused across runs |
| CANN HAL | `g_hal_handle` (file-scope static) | Process lifetime: loaded once for profiling, never closed |

### Key difference

Onboard caches more aggressively. The `DeviceRunner` persists across tasks
within a runtime group, each runner uploads its runtime AICPU SO through the
dispatcher bootstrap, and per-task launches reuse cached `rtFuncHandle`s.
Simulation also retains the AICPU SO across runs so `g_aicpu_executor` can
reuse its orchestration-SO cache; `AicpuExecutor::deinit()` resets its per-run
state. Reloading the AICore executor SO each run leaves registered kernel
SOs in place.

Onboard per-task launches pass the front-less `KernelArgs` payload directly to
`rtsLaunchCpuKernel` with no CANN launch front: runtime state flows through
`runtime_args` (at offset 0) and the other profiling/logging/register fields.
AICore receives `AicoreLaunchArgs` in its own launch argument block — a
projection of the same struct holding the subset its entry reads, the `Runtime`
address plus the profiling flag and the addresses it gates. No device copy of
`KernelArgs` is involved on either side.

## Execution Lifecycle

### Simulation (in-process, per-task)

```text
ChipWorker.init(device_id, bins)                       # Python wrapper
  _initialize_host_log(log_level)                      seeds extension-owned state
  _ChipWorker.init(host_path, aicpu_path, aicore_path,
                   dispatcher_path, device_id, ...,
                   sim_context_path)                   # C++
    process registry loads cpu_sim_context.so once      RTLD_GLOBAL PTO hooks
    dlsym(handle, simpler_host_log_bind_state)(state)   first load only
    dlopen(host_runtime.so, RTLD_LOCAL)
    dlsym(handle, simpler_host_log_bind_state)(state)
    dlsym every required export declared in runtime_c_api.h, including:
           create_device_context, destroy_device_context, simpler_init,
           get_runtime_size, get_runtime_alignment, simpler_register_callable,
           simpler_prepare_run, simpler_launch_run, simpler_poll_run,
           simpler_wait_run, simpler_finalize_run, simpler_run,
           simpler_unregister_callable, get_pipeline_contract,
           supports_concurrent_native_prepare_ctx,
           get_arena_bank_gm_heap_base_ctx, get_retained_temp_addr_ctx,
           finalize_device, simpler_kernel_mode_init,
           simpler_kernel_mode_prepare_callable
    dlsym optional versioned registration entry; absence is a capability
           verdict, not a stale build:
           simpler_register_callable_v2
    create_device_context() → DeviceContextHandle
    allocate zeroed, aligned, stable native-run storage per pipeline slot
    simpler_init(ctx, device_id, aicpu*, aicpu_size, aicore*, aicore_size, ...)
      DeviceRunner::attach_current_thread(device_id)
        pto_cpu_sim_bind_device_checked(device_id)  // return on error
        pto_cpu_sim_acquire_device(device_id)
      DeviceRunner::set_executors(aicpu, aicore)       binaries owned by runner

ChipWorker.register_callable(callable)                 # returns a reusable handle
  DeviceRunner::upload_chip_callable_buffer()          retain child SOs and object addresses

ChipWorker.run(handle, args, config)                   # public wrapper path
  simpler_run(ctx, buf, cid, args, config, &descriptor)
    simpler_prepare_run(..., &descriptor)
      new (buf) NativeRunContext(..., descriptor, host_api)   owns Runtime + progress state
      DeviceRunner::bind_callable_to_runtime(r, cid, &host_api, args, rings)
      DeviceRunner::prepare_execution(r, config, slot, identity)
    simpler_launch_run(...)
      child progress path: DeviceRunner::launch_execution(prepared, permit)
        clear_cpu_sim_shared_storage()
        ensure_binaries_loaded()             lazily dlopen AICPU; reload AICore for this run
        launch AICPU + AICore threads
        publish acceptance from the completed launch receipt
    simpler_poll_run(...)                    nonblocking child progress query
      DeviceRunner::poll_execution(active)    nonblocking completion query
    simpler_wait_run(...)
      DeviceRunner::drain_execution(active)   join threads; close AICore SO
    simpler_finalize_run(...)
      copy_back_run_outputs_impl(r)          copy results
      release_run_bindings_impl(r)           release per-run bindings
      state->~NativeRunContext()               destroys Runtime

ChipWorker.finalize()
  finalize_device(ctx)
    unload_executor_binaries()               dlclose AICPU and any residual AICore SO
  destroy_device_context(ctx)
  release native storage and module owners   final reference permits dlclose
```

### Onboard (subprocess per device, ChipWorker reused per runtime group)

```text
device_worker_main(device_id)
  for each runtime_group:
    ChipWorker.init(device_id, bins)                    # Python wrapper
      _initialize_host_log(log_level)                   # seed shared host state
      _ChipWorker.init(host_path, aicpu_path, aicore_path,
                       dispatcher_path, device_id)       # C++
        dlopen(host_runtime.so, RTLD_LOCAL)
        dlsym(handle, simpler_host_log_bind_state)(state)
        create_device_context()
        simpler_init(ctx, device_id,
                     aicpu*, aicpu_size, aicore*, aicore_size,
                     dispatcher*, dispatcher_size, ...)
          dlog_setlevel(HostLogger.cann_level())          sync CANN dlog before context open
          DeviceRunner::attach_current_thread(device_id)  rtSetDevice()
          DeviceRunner::set_executors(aicpu, aicore)
          DeviceRunner::set_dispatcher_binary(dispatcher)
          DeviceRunner::ensure_device_initialized()
            rtStreamCreate(AICPU + AICore)
            LoadAicpuOp::BootstrapDispatcher()
              rtAicpuKernelLaunchExWithArgs(KERNEL_TYPE_AICPU_KFC)
              dispatcher writes <hostPid>_<localDeviceId>/simpler_inner_<fp>_<device_id>.so
            LoadAicpuOp::Init()
              rtsBinaryLoadFromFile()
              rtsFuncGetByName(simpler_aicpu_exec_abi2, ...)
            init CANN runtime-launch compatibility payload

    for each callable:
        ChipWorker.register_callable(callable)   # returns opaque handle
          simpler_register_callable(ctx, internal callable entry, callable)
            upload ChipCallable image with child kernels and any TMR object table
        for each launch with that handle:
          ChipWorker.run(handle, args, config)
            simpler_run(ctx, buf, cid, args, config, &descriptor)
              simpler_prepare_run(..., &descriptor)
                new (buf) NativeRunContext(..., descriptor, host_api)   owns Runtime + progress state
                bind_callable_to_runtime()     replay + rtMalloc, rtMemcpy to device
                DeviceRunner::prepare_execution(..., slot, identity)
              simpler_launch_run(...)
                child progress path: DeviceRunner::launch_execution(prepared, permit)
                  # AICPU runtime registration completed during init via
                  # ensure_aicpu_runtime_registered(); launch uses cached handles
                  launch_aicore_kernel()       cached rtRegisterAllKernel handle
                                                 + rtKernelLaunchWithHandleV2
                                                 + record core_done on that stream
                  launch_aicpu_kernel(Run)     rtsLaunchCpuKernel, cached rtFuncHandle
                                                 + wait core_done for staged Program outputs
                                                 + queue output D2H when pinned storage is available
                                                 + record cpu_done on that stream
                  publish acceptance from the completed launch receipt
              simpler_poll_run(...)            check progress and retire a ready run
                DeviceRunner::poll_execution(active) query this run's completion
                                                 boundaries without waiting
                finish_run_bindings(...)       after completion, copy staged bytes
                                                 to the caller or perform synchronous
                                                 D2H if pinned storage ran out
              simpler_wait_run(...)
                DeviceRunner::drain_execution(active) wait on this run's two
                                                 boundaries, then read the
                                                 device's verdict with a stream
                                                 synchronize — the only call
                                                 that produces one
                                                 (docs/design/run-completion-fence.md)
              simpler_finalize_run(...)        ensure retirement, validate and release

    ChipWorker.finalize()
      finalize_device(ctx)                     rtDeviceReset()
      destroy_device_context(ctx)
      release native storage and module owners
```
