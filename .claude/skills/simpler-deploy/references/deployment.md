# Native deployment contracts

## Single deployment implementation

Follow the [file and entry names](../SKILL.md#file-structure-and-naming-conventions).
The standalone entry calls `<operator>::deploy()` from `deploy.h`. A parent
reuses that deployment or its stages in the existing graph builder.
Both paths share each stage's compute entry, ABI, logical partition, physical
mapping rules, Group declarations and task submission code.

Consolidate deployment code in `import.h`, `callable.h` or `compound.h` into
`deploy.h`. Merge with any existing implementation there. Move the actual
binding logic into `deploy.py::prepare()`. Update imports, includes, generated
bindings, build inputs, cache dependencies and tests together. Remove obsolete
forwarding files and aliases after checking their users. Retain distinct
private helpers and ABI-required entries. A renamed wrapper over a second
deployment path does not meet the contract.

Define one binding contract per named operand. Encode Host
values in the layout required by their consumers. Borrow resident views
with their actual descriptors and lifetimes. Both forms enter the same native
deployment. Use one partition and placement definition in preparation and
orchestration. Expose shared layout results when only C++ knows the mapping.
Never duplicate a native rank algorithm in a Python packer.

Keep any active mathematical variants explicit in the existing contract; do not
introduce `native`, `legacy`, standalone or layer modes to select deployments.

Expose one ordinary program API for preparing, compiling and launching this
implementation. Thin adapters for active callers may translate their interface;
they cannot retain another partitioner, Group construction or launch graph.
Trace imports and calls across the library before changing those interfaces.

Remove task-added duplicate `native_deploy.py`, `native_entry.cpp`, computation
wrappers and parallel program methods after their functions are integrated into
the canonical paths. Consolidate duplicate arena layouts as well. Existing
baseline operators with similar names and shared composition/transport/argument
helpers remain unless their function is actually duplicated. Record deletions
against the pinned baseline and give one canonical file/function for each role.

The author handoff must identify the compute entry and ABI, binding function,
shared deployment function, standalone caller and compound caller. Main review
must verify those call sites in code and test both routes independently. Keep
original operands, Golden, thresholds and supported caller behavior. A passing
layer on a new path cannot substitute for an operator passing that same path.

Preserve numerical observations and real ownership/readiness guarantees, not
obsolete transport allocations. Adapt checks of removed copying machinery to
the actual source views and communication boundaries. Never allocate unused
publication buffers or fabricate peer records merely to satisfy an old observer.
Reuse existing identity-preserving view conversion helpers before adding another
wrapper; GM storage cannot be labeled as an SRAM Core endpoint.

## Stage-level composition

Prefer a complete `deploy()` call. If inputs arrive independently, an output
can be consumed early, or another operation must run between phases, expose
the relevant `deploy_<stage>()` functions in the same `deploy.h`. Name stages
by the work or output. Preserve externally required runtime entry symbols.

1. Implement each stage once. Let the complete `deploy()` compose those stages.
   A parent may schedule the stages directly, using the same prepared views,
   placement and Group contract. Never submit a stage twice through both paths.
2. Record each stage's reads, writes, incoming dependencies and terminal tasks.
   Wire only real data, resource reuse and communication dependencies. A
   consumer of one branch can start when that branch completes. A consumer of
   both must depend on both completion sets.
3. Retain earlier views through their last reader, including readers outside
   the immediate child. Verify the standalone and compound graphs cover the
   intended work once and preserve every required edge. Their call order can
   differ.

For example, if two stages produce independent outputs from different inputs,
call `deploy_left()` when its input is ready and `deploy_right()` when its own
producer finishes. Pass both completion sets to a joint consumer. Keep the
two calls in the full `deploy()` for standalone use. A helper used only to
wire those dependencies stays with the parent.

## Preparation, bindings and callable graphs

`program.py` owns encoding, allocation, initialization, registration and
the outer launch. The existing caller owns case generation, Golden and Worker
lifetime. Follow the [SRAM guide](sram-initialization.md) for local WSE HBG.
The orchestration must consume the prepared layout and actual operand views.

Keep execution functions and execution-bearing object methods in `program.py`,
not in native resource binding modules. A `Binding.launch()` method hidden in
`deploy.py`, or a late import that forwards execution back to `program`, still
violates the responsibility boundary. Update active callers to the program's
ordinary execution interface; do not retain forwarding aliases merely for an
old import path. Pure resource views and allocation metadata may stay in the
binding module. Trace other layers before moving exports, and update only their
required interface wiring rather than duplicating their graph.

`deploy.py::prepare()` accepts native fields and reserves private storage. It
registers static writes in the outer batch and returns named pending views
without running, waiting or issuing its own transfers. A pending
view identifies future storage, not completed data. Actual task dependencies
and communication establish when it may be consumed. Separate-invocation
RunHandle completion is a different contract from local same-graph TaskIds.

Use one reusable C++ deployment in `deploy.h` per operator. A compound layer
shares one graph builder per Device (such as an application’s `Composition`)
and calls ordinary deployment functions.
Do not create nested capture/Worker scopes. Return actual submitted TaskIds
or named completion sets. Preserve incoming edges, argument directions and
same-Core ordering, even across distinct PE masks. Keep independent branches
on disjoint Cores independent in the graph.
Expose actual terminal tasks as an operator's completion set. When a successor
already depends on an earlier task, that predecessor need not be repeated at
the next operator boundary. Preserve all independent terminal branches; do not
replace a completion set with an arbitrarily selected last submission. Abort
graph preparation at the first fatal submission or Group declaration so later
metadata reads cannot mask its cause.
When the graph explicitly orders every use of an arena, mark its native views
with `manual_dep` consistently, including per-Block arguments and imported
producer views. Prove incoming producer edges, same-Core reuse and collective
readiness first. Mixing full-arena automatic hazard discovery with many
explicitly ordered field copies can rediscover every historical writer and
exhaust bounded fanin storage. Preserve automatic discovery where those edges
have not been established; do not disable it globally or raise runtime limits
to conceal a deployment graph problem.

Public deployment headers must include their direct dependencies and compile
together in one layer translation unit. Use `#pragma once` in deployment headers. Create build
directories before invoking the compiler and preserve public caller contracts. Update internal
packing, generated signatures, kernel registration and native decoders together.

Native `CoreTaskArgs::add_input/add_inout/add_output` borrow Tensor descriptors;
they do not copy their values at construction. Every bound descriptor and explicit
dependency array must remain alive until its actual submit. When assembling
`block_args` in a loop and submitting the batch afterward, store per-Block
Tensor views in an array or another stable container declared outside the loop.
Do not bind a loop-local Tensor copy or temporary and retain its address for a
later submit. Verify each Block's actual owner and offset, including a nonzero
allocation base; reading valid data from a different Core is still incorrect.

Arguments follow the declared existing ABI. Tensor arguments precede scalars;
check the complete signature slot count against the selected Core and Chip
limits in `src/common/task_interface/arg_direction.h` (Core 32 Tensor / 16
Scalar, Chip 256 / 128) and the callable's combined limit. Use bounded
directories for oversized metadata. A view conveys a
descriptor only. The consumer must still perform the actual load. Never raise
runtime limits or introduce metadata tasks to fit an ABI.

For each public argument form, reconcile Python signature and packing with
C++ orchestration configuration and deployment unpacking. Share one count
definition within each language. Check actual submitted tensors and scalars
for complete tensors and resident shards independently, including partially
distributed inputs. Count the consumed shards, not the producer fleet. Shared transport entries must contain no private operator
shapes or arithmetic. Deduplicate child IDs only when both ABI and binary match.

## Storage and physical mapping

Reservation does not initialize storage. Identify the existing initialization
contract for intermediate fields, unused rows and observable padding. Initialize
stable fields before launch. If a prior runtime writer invalidates padding,
restore the required bytes inside an existing producer or consumer before
the first read on every invocation. Never assume fresh SRAM is zero or clear
live inputs. Check exact padding on changed-count and repeated calls.

Retain native allocation identity, effective address, valid byte extent, logical
type, shape and stride when binding inputs. Byte arena slices used as logical
operands need correctly typed descriptors; numerical success alone does not
prove their ABI. Protect live inputs before initialization and retain outputs
through their last real reader. A pure required transfer is a visible native
operation; it is never replacement payload computation on the Host.

Separate logical owner order from physical Device/Core/PE. The compound caller
supplies compatible placement and resource roles. Keep required Device roles
and participant sets while passing actual producer descriptors between operators
whose logical owner numbering differs. Root placement must not accidentally
shift a frequently shared participant set. Verify the complete bijection.

Multiple SRAM allocations remain independent descriptors. Never pretend they
are one contiguous Tensor. If the root ABI becomes too large, bind actual
physical windows and restore each already-prepared field by bounded relative
offset/type/shape/stride, with a manifest check. This is ABI packaging, not a
second mathematical partition algorithm. Retain HOST/NONE control descriptors
explicitly when public orchestration accesses Host metadata. Keep private SRAM
windows separate. On the SRAM path, application GM staging ends with H2D.
Generated bindings cannot embed process addresses;
layout/scalar changes must affect their compile cache, weight values alone need
not recompile deployment code.

Declare actual writer ownership in each Device's argument blueprint. A peer
view used only for reading is an input, not an inout merely because another
member of the collective writes its own copy. Keep read-only address carriers
separate from payload views in the explicit ABI, and preserve that order in
signatures, generated bindings and the C++ decoder. Validate aliasing on the
public submitted arguments as well as inside native tasks. Do not suppress an
access error by removing a real writer or weakening runtime validation.

Address-window carriers are ABI resources. Declare carrier positions
explicitly and preserve their role when composing views. Validate exact
registered carrier identity and protect the actual field spans. Never infer
this role from name, dtype or size, or reserve every unused SRAM byte as
live input. Use the selected application's packager. For example, where
`NativeBindings` exists, compose it with `outer.add(name, inner)` and pass
raw ABI `WINDOW_SLOTS` as `window_slots`. These are application conventions,
not required runtime APIs.

Resolve an allocated Tensor view through public binding validation and its
effective byte span within the selected physical window. Its allocation
descriptor need not equal a descriptor for the entire Core window. Preserve
byte offsets and strided extents, reject wrong owners and never treat GM as a
Core-local endpoint.

## Parallel development

Split mixed kernels by data requirements for analysis even when they launch
together. Apply the [role comparison](placement-design.md) to every boundary.
Before parallel implementation, agree on the interface owner and save a digest
of tensor and scalar ABI order, types, offsets, alignment, ownership, physical
mapping, synchronization contract, shared headers and generated inputs.
Use separate build directories per digest. Compare it before compilation and
again before execution. On drift invalidate affected builds and observations,
notify dependent authors, repeat the design gate on changed edges, regenerate
both sides and rerun all affected checks. Never combine evidence across
incompatible revisions.

## Physical handoff check

Before coding, follow each public entry through Host allocations and packing,
Chip decoding, launch placement, Block and PE roles to the final load or store.
Inspect mixed kernels, scalar pointers, indirect tables and helpers. Identify
whether a source binding selects a replica, copies bytes or exposes a peer.
For every active field, shard or replica and access direction, preserve a row
with these columns. Expand repetitions by role, including remote writers.

```text
entry,mode,stage,field,shard_or_replica,version,encoding,dtype,shape,stride,
allocation,window,offset,valid_ranges,producer_device_core,consumer_device_core,
block,executing_device_core,pe,instruction,direction,logical_bytes,repetitions,
primitive,ready,last_read,reuse
```

Keep replicated inputs indexed by physical owner and content version. Match
the compute role to resident data before placing its weights. Separate roles with different
input or delivery requirements even within one task. Compare physical sets as well as rank order. A permutation cannot
supply a missing owner. Keep caller-selected placements, mathematical shard
coverage exactly once where required, ordered reductions and downstream
locality. Recheck both neighboring edges after moving a role.

Use this delivery order for fixed SRAM:

1. Bind the correct local shard or a live local replica with matching content,
   shape, strides and encoding. Never broadcast a single address as local copies.
2. For missing static data, initialize only missing destinations in the same H2D batch.
3. For computed values, target final owners in the producer or an existing
   collective. Otherwise deliver missing ranges through shared communication.
   Preserve explicitly requested independent placements.

Implement the check once in shared test code and invoke it from the real
runners. Compare the handoff plan with two independently recovered facts:
resolve actual submitted descriptors against live allocation records and
physical Windows in Worker device order, and decode the actual launch map
and active roles. Never reuse the placement generator as the oracle. Worker
child, logical rank, Group rank and Block index are not physical Core IDs.

```text
for each executed read or write, including indirect and scalar accesses:
    identify executing Device/Core/PE and final addressed allocation
    check effective ranges, shard, encoding, content version and lifetime
    if application computation: require owner == executing Device/Core
    if shared communication: verify primitive, members, ordered shards,
        transfer lengths, readiness, drain and completion before reuse
    if unresolved: record field and missing evidence, mark unverified
```

Exclude only proven inactive roles or unused ABI slots. For each failure
report field, rank, source and execution locations, instruction and cause.
Count local, same-Device other-Core and other-Device accesses by consumer Core
per field. Separate application computation from communication and repetition
counts. Require zero remote compute accesses and no unclassified accesses.
Keep low-level remote-access capability tests outside the model verdict.

Prove detection before accepting a fix. Mutate a real-shaped fixture to select
a visible remote Core with identical values, then separately inject a local
wrong shard, stale replica and wrong directory order. Check the specific
diagnostic for each. Include legal local and collective controls. A checker
that accepts an injected violation cannot certify the corresponding path.

## WSE dependencies and communication

For WSE same-domain execution, physical Device IDs and Worker child indices are
different. Use only the selected runtime's admitted native memory and Group APIs.
Address visibility and readiness are separate: drain relevant PTO/DMA operations
before publishing, synchronize the actual producers/consumers, and acknowledge
the last read before reuse. Same-Device task order uses set_dependencies;
TaskIds from another Device cannot be local dependencies.

DMA stays on one Device. Pull from home GM or peer application SRAM into the
issuing Core's application SRAM, or push from there to a peer Core. For SRAM
copies exactly one endpoint belongs to the issuing Core. Foreign GM and
peer-Device SRAM are invalid DMA endpoints. Bind each source Tensor and keep
its dependencies through the last read. A nonzero `notify_address` points to
an aligned 32-bit counter in destination application SRAM outside the copied
rows. Initialize it before submission. DMA adds the payload bytes with release
ordering. Acquire the cumulative byte count with `dma_subscribe` and
`dma_wait` before consuming the payload. The issuer owns the DMA event.

At each actual remote communication boundary preserve:

`producer writes/drains -> ready Group.sync -> reads/drains -> consumed Group.sync -> reuse`

Group synchronization is not a payload transfer or DMA completion. Do not add
counter polling, domain_fence or whole-graph per-stage control barriers as a
substitute for the requested dependency/Group model. Preserve the existing
Simpler algorithm's required transfers and collectives.

Audit each Device's Group leases. Declare ordered `(core_id, pe_id)` pairs
on the executing Device with `rt_define_wse_group`. Bind logical IDs 0–71
to launches. Each default 30-Core region has 16 local slots. Groups spanning regions
share eight slots per Device. A Core-local BlockGroup needs no system slot.
For example, mapping 120 Cores as four sets of 30 within these regions lets
Retrieval run eight local Groups per region without cross-region slots.

Keep independent Devices concurrent. Express required cross-Device transfers
and readiness explicitly. Group IDs on separate Devices are independent.
The shared-domain test profile exercises an internal multi-Device protocol
with matching endpoint order and slots on all participating Devices.
Keep that protocol confined to tests of the shared domain.

Compatible lanes or independent cohorts may share their original participant union only when
all members execute identical barrier sequences and payload ownership stays
independent. Keep logical rank and ordered peer tables separate from barrier
rank. Canonical physical ordering is explicit and requires proof that native
rank does not select payload arithmetic. Preserve original empty participants;
do not add unrelated Cores or serialize rendezvous peers to fit the budget.
Derive role-table loops from the actual table length. Caller lease size and
an individual operator's consumed role count need not match; never index a
shorter role table using the caller's count.

A Device-local ID can be rebound only after all earlier members exit and
subsequent reuse is ordered. In shared-domain tests, a multi-Device ID keeps
the same ordered membership for the entire submission. Place tasks rendezvousing in the same
round on distinct Cores with no completion path between them. Check implicit
PE ordering and Core reuse for cycles and unintended serialization. List
barrier rounds including empty participants.

## Choosing a task boundary

First attempt a verified local binding with shape, stride and offset. Otherwise
choose a producer output layout or transform inside the consumer. Eliminate
self-copies and staging through private scratch. Split at a real dependency
or independently scheduled collective. For each retained transfer document
the runtime value, byte ranges, additional storage and completion edge.
An ABI limit alone cannot justify another task. Include control and transport
kernels in this audit.

Decide TileOp eligibility from the full coalescible tile before splitting over
PEs. Use a masked tail, allow scalar operations on short control data, avoid
repeated spills and distribute work unless a single writer is required.

For each exchange list producers, consumers, bytes and completion points.
Use AllGather for equal contributions, AllGatherV for variable ones, Gather
for a designated root and AllReduce or ReduceScatter according to result
ownership. For permutations reuse shared indexed or segmented transfers.
Extend a shared primitive for a missing reusable layout. Forbid direct remote
TLOAD/TSTORE, scalar dereferences and disguised copy helpers in application
computation. A directory or barrier cannot deliver payload bytes.

## Acceptance matrix

For each row retain the command, revision, mode, actual result and evidence
path. Run negative controls on the unfixed implementation where available.
Record regressions separately from expected failures of injected fixtures.

| Scope | Required evidence and pass condition |
| ----- | ------------------------------------ |
| Selection | Place synthetic graph checks in Python UT with a shared validator. Run them and retain captured-graph assertions in the real ST runner. Set platform and runtime markers on ST. Compare selected node IDs, exit codes and coverage classification with the base across affected platforms. |
| CI | Reproduce the workflow's paths, ignores, marker expressions, manual modes, level filters and coverage partitions. Keep environment receipts. Run the affected jobs separately from collection, and explicitly run required manual cases. Never hide leakage by loosening filters or marking leaked tests manual. |
| Operators and chains | Check the same code with Host inputs, real resident producers and downstream consumers, affected layers and cross-layer reuse. Exercise default, reordered Devices, noncontiguous Cores and independently remapped stages. Require the physical handoff check on every path. |
| Schedule | Compare actual submissions, nodes, dispatches, waits, edges, Blocks and barrier rounds with the declared contract. Preserve branch independence and all joins. Explain every difference and reject equivalent static helpers inside other kernels. |
| Resources | Validate per-role reservations, final accesses, H2D totals and cleanup using the [SRAM checks](sram-initialization.md#role-and-interface-audit). Audit TileOps, PE work, TMOV, CellReg layouts, GMOV and redundant writebacks. |
| Numerics | For original input, same-binding replay, changed-input rebind and a fresh Worker, check independent CPU Golden and compare actual arrays by name, shape, dtype and value. Report equivalence and Golden pass counts separately. |

Fail invalid captures, including illegal endpoints, cycles and duplicate
identities. Distinguish repeated edges from repeated execution. Keep separate
verdicts for collection, local execution and remote CI. Unavailable evidence
stays unverified. For non-single-submit variants validate their own declared
launch boundaries and report them separately.

## Whole-case acceptance

For WSE, share the graph validator between the case runner and
`tests/ut/py/wse/`. Mark real WSE ST with `pytest.mark.platforms(["wsesim"])`
and `pytest.mark.runtime("host_build_graph")`. Attach the executed WSE case
list, including manual cases, and results for A2/A3 simulation, A5 simulation,
A2/A3 onboard and A5 onboard when checking cross-platform collection changes.

Trace actual callers for conditional outputs, resident
predecessors, postprocessing, remaps, replay and changed inputs. Cover
each used mode. Mark out-of-scope modes separately. A basic-layer result
cannot certify a conditional branch.

Observe the public entry. Count successful root Runs, actual NEXT_LEVEL nodes,
Device dispatches and waits independently. One `submit_next_level_group`
call creates **one** node. A callback submitting Scan, Fetch and Attention
creates three nodes even if its caller invokes `worker.submit` once. Use
that pattern as a negative control. Cross-check runtime identities and
dependency captures. Verify independent branches have no unintended path.
Count internal waits separately from the final wait.

Use the [measurement checklist](sram-initialization.md#measure-the-public-call)
for SRAM deployments. For all targets capture matched inputs, placement,
topology and invocation boundaries before and after. Verify task counts and
output checks independently. Missing evidence is unverified.

Compute CPU references from original Host inputs and the selected
Simpler revision’s precision contract. Never feed observed Device results to the
downstream Golden. Check each output, including quantized codes and scales,
on every replay and fresh execution, then compare their actual arrays.
Report named baseline deviations explicitly. Import success, equal replays
and task counts alone cannot establish numerical correctness.
