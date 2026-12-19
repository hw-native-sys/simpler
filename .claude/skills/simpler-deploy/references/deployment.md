# Native deployment contracts

## Single deployment implementation

Follow the [file and entry names](../SKILL.md#file-structure-and-naming-conventions).
The standalone entry calls `<operator>::deploy()` from `deploy.h`. A parent
reuses the complete deployment or its stages in the existing Composition.
Both paths share each stage's compute entry, ABI, logical partition, physical
mapping rules, Group declarations and task submission code.

Consolidate deployment code in `import.h`, `callable.h` or `compound.h` into
`deploy.h`. Merge with any existing implementation there. Move the actual
binding logic into `deploy.py::prepare()`. Update imports, includes, generated
bindings, build inputs, cache dependencies and tests together. Remove obsolete
forwarding files and aliases after checking their users. Retain distinct
private helpers and ABI-required entries. A renamed wrapper over a second
deployment path does not meet the contract.

Define one binding contract per named operand. Host values are encoded and
uploaded once; resident values retain their actual descriptors and lifetimes.
Their normalized views enter one native deployment. Representation checks and
required copies belong to binding, not parallel Host-input/resident task graphs.
Sharing only the final compute submission is insufficient. Do not retain a
standalone Python rank slicer beside a compound C++ partitioner. Normalize a
whole operand or an actual producer-view directory, then use the same native
partition/bind operations. An adapter may accept shards already supplied by an
active caller, but cannot create another per-Core partition algorithm from a
complete Host value.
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

`program.py` owns complete Host input encoding, allocation/upload, compile,
registration and the requested outer launch. Keep case generation, Golden and
Worker lifetime with the existing caller/test. Host preparation may encode a
whole named operand once; mathematical rank slicing and physical task placement
belong to native C++ orchestration.

Keep execution functions and execution-bearing object methods in `program.py`,
not in native resource binding modules. A `Binding.launch()` method hidden in
`deploy.py`, or a late import that forwards execution back to `program`, still
violates the responsibility boundary. Update active callers to the program's
ordinary execution interface; do not retain forwarding aliases merely for an
old import path. Pure resource views and allocation metadata may stay in the
binding module. Trace other layers before moving exports, and update only their
required interface wiring rather than duplicating their graph.

`deploy.py::prepare()` accepts native fields and reserves private storage. It
returns named pending views without running, waiting or uploading. A pending
view identifies future storage, not completed data. Actual task dependencies
and communication establish when it may be consumed. Separate-invocation
RunHandle completion is a different contract from local same-graph TaskIds.

Use one reusable C++ deployment in `deploy.h` per operator. A compound layer
shares one Composition per Device and calls ordinary deployment functions;
do not create nested capture/Worker scopes. Return actual submitted TaskIds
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
together in one layer translation unit. Use distinct operator include guards
so one header cannot suppress a sibling in a compound entry. Create build
directories before invoking the compiler and align callers with the frozen
public argument signatures.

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
limits. Use bounded directories for oversized metadata. A view conveys a
descriptor only. The consumer must still perform the actual load. Never raise
runtime limits, pre-slice Host operands or create a task per field to fit an ABI.

For each public argument form, reconcile Python signature and packing with
C++ orchestration configuration and deployment unpacking. Share one count
definition within each language. Check actual submitted tensors and scalars
for complete tensors and resident shards independently, including partially
distributed inputs. Count the consumed shards, not the producer fleet. Shared transport entries must contain no private operator
shapes or arithmetic. Deduplicate child IDs only when both ABI and binary match.

## Storage and physical mapping

Reservation does not initialize storage. Identify the existing initialization
contract for intermediate fields, unused rows and observable padding. Initialize
those owned ranges in the shared native graph before their first read, with real
dependencies, and repeat initialization when reuse requires it. Never rely on
fresh SRAM being zero or clear imported live inputs and uploaded weights. Keep
exact padding checks in changed-count and repeated-invocation tests.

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
explicitly when public orchestration accesses Host metadata. Large contiguous
GM windows can use a representable multidimensional byte view; private SRAM
windows remain separate. Generated bindings cannot embed process addresses;
layout/scalar changes must affect their compile cache, weight values alone need
not recompile deployment code.

Declare actual writer ownership in each Device's argument blueprint. A peer
view used only for reading is an input, not an inout merely because another
member of the collective writes its own copy. Keep read-only address carriers
separate from payload views in the explicit ABI, and preserve that order in
signatures, generated bindings and the C++ decoder. Validate aliasing on the
public submitted arguments as well as inside native tasks. Do not suppress an
access error by removing a real writer or weakening runtime validation.

Address-window carriers are ABI resources, not whole-window payloads. Compose
an already prepared NativeBindings object with `outer.add(name, inner)` so its
registered windows retain their resource role while actual operands keep their
existing protection. A raw operator ABI with window carriers declares their
positions explicitly through `WINDOW_SLOTS` and passes them as `window_slots`
to the packager. Never infer this role from an operand name, dtype or size.
Validate exact registered carrier identity and keep real field spans protected;
packing an inner graph must not reserve every unused SRAM byte as live input.

Resolve an allocated Tensor view through public binding validation and its
effective byte span within the selected physical window. Its allocation
descriptor need not equal a descriptor for the entire Core window. Preserve
byte offsets and strided extents, reject wrong owners and never treat GM as a
Core-local endpoint.

## WSE dependencies and communication

For WSE same-domain execution, physical Device IDs and Worker child indices are
different. Use only the selected runtime's admitted native memory and Group APIs.
Address visibility and readiness are separate: drain relevant PTO/DMA operations
before publishing, synchronize the actual producers/consumers, and acknowledge
the last read before reuse. Same-Device task order uses set_dependencies;
TaskIds from another Device cannot be local dependencies.

At each actual remote communication boundary preserve:

`producer writes/drains -> ready Group.sync -> reads/drains -> consumed Group.sync -> reuse`

Group synchronization is not a payload transfer or DMA completion. Do not add
counter polling, domain_fence or whole-graph per-stage control barriers as a
substitute for the requested dependency/Group model. Preserve the existing
Simpler algorithm's required transfers and collectives.

Audit the whole submission's physical Group lease. Eight WSE IDs per Device and
one ordered cross-Device declaration per ID are current runtime constraints;
multiple tasks do not imply permission to redefine membership. Compatible lanes
or independent cohorts may share their original participant union only when
all members execute identical barrier sequences and payload ownership stays
independent. Keep logical rank and ordered peer tables separate from barrier
rank. Canonical physical ordering is explicit and requires proof that native
rank does not select payload arithmetic. Preserve original empty participants;
do not add unrelated Cores or serialize rendezvous peers to fit the budget.
Derive role-table loops from the actual table length. Caller lease size and
an individual operator's consumed role count need not match; never index a
shorter role table using the caller's count.

A Device-local ID can be rebound only after all earlier members exit and
subsequent reuse is ordered. A cross-Device ID keeps the same ordered
membership for the entire submission. Place tasks rendezvousing in the same
round on distinct Cores with no completion path between them. Check implicit
PE ordering and Core reuse for cycles and unintended serialization. List
barrier rounds including empty participants.

## Choosing a task boundary

Keep address and stride calculations in orchestration. Compute the first
consumer's source view, load its slice there and initialize only observed
padding. A deployment helper need not submit a new task. Split at a genuine
external dependency or separately scheduled collective. For a hard ABI
constraint, pack necessary movement by Core and document the reason, byte
ranges and additional SRAM. Include control and transport kernels in review.
Decide TileOp eligibility from the full coalescible tile before splitting over
PEs. Use a masked tail, allow scalar operations on short control data, avoid
repeated spills and distribute work unless a single writer is required.

For each exchange list producers, consumers, bytes and completion points.
Check AllReduce, AllGather, AllGatherV, ReduceScatter and Gather first.
Extend a shared primitive for a missing reusable layout. Explain direct
remote TLOAD/TSTORE even when wrapped in a copy helper. Group synchronization
orders the transfers but never moves the payload.

## Whole-case acceptance

For a full DSv4.1 pass start with these nine cases at seven public layers.

| Layer | Cases |
| ----- | ----- |
| L0 SWA | default, with_engram |
| L2 C2 Full | default, with_engram |
| L3 C2 Reuse | default |
| L20 C1 Full | default |
| L24 C1 Reindex | default |
| L25 C1 Reuse | default |
| LM Head | full_vocabulary |

Trace actual callers for Combine (`publish_layer_output=True`), resident
predecessors, K postprocessing, remaps, replay and changed inputs. Cover
each used mode. Mark out-of-scope modes separately. A basic-layer result
cannot certify a conditional branch.

Observe the public entry. Count successful root Runs, actual NEXT_LEVEL nodes,
Device dispatches and waits independently. One `submit_next_level_group`
call creates **one** node. A callback submitting Scan, Fetch and Attention
creates three nodes even if its caller invokes `worker.submit` once. Use
that pattern as a negative control. Cross-check runtime identities and
dependency captures. Verify independent branches have no unintended path.
Count internal waits separately from the final wait.

Keep inputs, mode, placement, topology and measurement boundaries fixed.
Use existing runners, dependency graphs and Group records. Identify tasks by
Run, dispatch, Device and Task ID. Aggregate all participating dispatches
without counting PE intervals as tasks. Report one row per case and mode with
before, after and delta for Host submissions and native tasks. Include
NEXT_LEVEL, dispatches, waits, Copy, Directory, compute, Golden status and
evidence paths in JSON and Markdown. Explain task changes without inferring
latency. Missing or incomplete evidence is unverified. The test-side
`cases/common/dispatch_counts.py` compares captured invocations without
runtime changes.

Compute CPU references from original Host inputs and the matching CANN
Recipes precision contract. Never feed observed Device results to the
downstream Golden. Check each output, including quantized codes and scales,
on every replay and fresh execution, then compare their actual arrays.
Report named baseline deviations explicitly. Import success, equal replays
and task counts alone cannot establish numerical correctness.
