# Program and Run

## Trace the selected program and its reuse

**Design.** Build defines supported programs and deployment constraints. Host execution
selects a compatible program, actual devices, data and Run configuration. They can
share a file. Compiling orchestration produces an entry binary. Executing it builds
tasks for this invocation. Trace both dependency graphs.

- Start at the selected entry. Collect each module's own kernel definitions, signatures,
  variants, compile needs and direct child contributions. Composers can have zero
  kernels. A nested child needs no independent ChipCallable. Include every selectable
  branch. Static selection may prune others. Reject unbuilt runtime options at Entry
  before affected tasks. Keep pure compiler choices private.
- Match `KernelCompiler.compile_incore` and `CoreCallable.build` to actual kernel
  signatures, binaries and argument directions. Match `compile_orchestration` to
  entry and configuration exports, e.g. `aicpu_orchestration_entry` and applicable
  `aicpu_orchestration_config`. Inspect `ChipCallable.build` for the entry binary,
  signature and children. Check custom WSEsim targets use `wsesim`.
- Reconcile each leaf's submitted `func_id` with the same program's child, variant,
  weight interpretation, precision and signature. `Worker.register` returns a distinct
  program handle. Check missing or out-of-range IDs and collisions. Merge declarations
  only for identical signatures, binaries and execution requirements. A shared source
  path or arity proves little. Conflicts need distinct IDs and synchronized references
  or build rejection. Static constants or generated mappings both work.
- Check cache reuse against platform, compile settings, source dependencies, signatures
  and mappings. A changed connection in orchestration requires rebuilding the affected
  entry. A changed binary or signature requires updating bindings, assembling and
  registering the matching program. Redeploy within compiled constraints, otherwise
  select a matching build. In-contract requests and included variants can reuse the
  registration. Recheck Worker ownership. Binary reuse gives no device storage lease.

**Probe.** Trace two consecutive requests with the same signature, deployment and
compiled choices. Vary one legal Run input. Follow it through Python helpers,
generated headers, cache keys, artifacts, Entry and actual leaf submission. Removing
a header dependency alone cannot demonstrate reuse. Check the second path for build calls, cache
hits versus actual compilation, registration and the handle submitted on that Worker.
Report reuse of binaries and registrations separately, marking missing evidence.
Distinguish legitimate specialization, redundant work and stale results.

Select two variants in one program, change one mapping and trace a second
request. Check the actual submitted IDs against independent results. Try a missing
child, a same-ID different implementation and a mismatched direction. Locate the
rejection and diagnostic identifying module, variant and ID.

## Reconcile the external signature

**Design.** For each field ask who initializes, retains across graphs or observes it,
or which external dynamic or deployment choice it expresses. Include real external
targets and only necessary dynamic values. Keep graph intermediates, private offsets,
DMA counters, predecessors and internal tiles out. Explicit Workspace can be external.
Managed pools follow the private injection protocol.

Inventory every Host handoff between children, even descriptors only registered,
validated or discarded. Follow preparation results, aliases and unused Entry decodes
in both directions. For each upstream result compare the downstream input selected
in Python with the named C++ target, child call and actual leaf operand. Which side
chooses the producer, shard and version? Separate genuine initialization, borrow
protection, external placement, observation and cross-Run acceptance from a second
description of graph-internal routing. A duplicate connection is structural leakage
even when the descriptor never reaches a task. Trace its actual effects before
claiming a runtime failure. Report the individual edges, including unused ones.

For a shared read-only constant root, verify a real contiguous allocation on one
endpoint with common ownership, lifetime and rights. Check field layout, publication
after initialization and no overwrite or release until all readers finish. Bind
different SRAMs, independently returnable loans and writable state separately.
Adjacent addresses grant no additional access. Check each named subview and leaf
operand even when one external root holds several fields.

Compare the registered signature, Host `TaskArgs.add_tensor/add_scalar`, native snapshot,
Entry `ChipTaskArgs` and first business call side by side. Record first slot, count,
order, direction, shape, dtype, stride, valid range, scalar width, device/core, rights
and ownership. Two arguments sharing one allocation still use two slots. Check entry
and kernel Tensor and Scalar limits separately at build, counting injected slots.
Report required versus supported capacity as a framework gap. Never hide parameters
in raw addresses, fake descriptors or child tables to fit.

**Path.** Tensors precede Scalars, each indexed from zero. The registered signature
governs. The managed path inserts private INOUT byte Tensors before Scalars. Entry
checks counts including private slots before indexing `args.tensor(i).ref()` and
`args.scalar<T>(i)`. Use the registered external directions. Input references from
`ChipTaskArgs::create_from_entry_storage` make `args.tag(i)` alone insufficient.
`expected_arg_count` cannot validate layout. Host checks submission, Entry checks graph
requirements and domain, each module checks algorithm preconditions. Verify lengths
against capacity, weight dimensions, cache request, history and pages, mapped GM
authority for `rt_global_tensor`, local role via `rt_wse_device_id`, valid ranges and
writability. Check pool binding, shared groups and root call. Stop on construction errors.

**Advice.** Share signature constants. Order application Tensors by inputs, weights,
outputs, inouts and Workspace, then dynamic and deployment Scalars. Other consistent
registered orders are legal.

## Follow the lease and the failure path

**Design.** Trace `Worker` initialization, registration, child-specific
`device_memory`, deployment, request preparation, `CallConfig`, submit, completion,
acceptance and final cleanup. Pair `memory.alloc_local` with the owner's
`memory.free_local`, then check unregister and close after last use.
`memory.get_base_addr` and `rt_wse_local_sram` merely identify windows.
`FixedMemoryAddress.tensor` gives a view with no ownership. Check `copy_to` initialization
before publication and `copy_from` only after completion. A common group submission
via `orch.submit_next_level_group` must use the correct child contexts and signatures.

**Path.** With `SramBinding`, `batch.view` checks address and endpoint only. Verify
`input`, `output`, `workspace` roles, original writable addresses, non-conflicting
initializers and support for `indirect_input` where used. Protection alone gives no
execution order. Only owned resources belong in `callback`. Exiting preparation
checks and initializes. Partial initialization requires preparing the whole batch
again. Trace direct L2 `batch.launch`, `batch.wait(run)`, `batch.close` or the L3
Host root and grouped Run completion path. Distinguish batch reuse from native graph
recording. Reuse only compatible allocations, contents and layout. Replay does not
reset outputs, scratch, notifications or cache history. Reprepare after a failed Run.

**Design.** Within a graph use actual dependencies, without intermediate Host waits or
readbacks. Between Runs require completion and application acceptance before publishing
an external or valid borrowed result. Check Worker and memory generation, producer,
pages, lengths, rights, versions, readers and who returns each loan. Reloading a copy
differs from borrowing a resident endpoint. Keep the needed output without pinning
unrelated scratch. Exercise the following exits.

- Validate replacements before changing accepted bindings. A failed replacement must
  preserve still-borrowed prior data. Check no consumer, multiple readers and overlapping
  requests. Concurrent writes require disjoint ranges.
- On binding failure or confirmed launch refusal roll back this attempt's reservations.
  A fatal graph error precludes dispatch. Once execution may have started, a partial
  INOUT cache update needs a verifiable commit point, reinitialization or invalidation.
  Neither the new nor old version is automatically safe.
- On timeout or uncertain retirement hold the Run and ranges. Continue waiting on the
  same handle or follow supported drain or Worker close. Verify all participants and
  last users before release. A `done` flag, context exit or unconditional `finally`
  free is insufficient. Check accepted results and actual memory release separately.
