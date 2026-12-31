# Graph Execution

Graph recording and replay share the `host_build_graph` submission API.
A2/A3 and A5 materialize recorded child arguments on AICPU. This page describes
the shared recording and localization contracts. A5 executes the materialized
tasks with its [calendar scheduler](../../../a5/runtime/host_build_graph/README.md).

A **Graph** is a recorded DAG of sub-tasks. Each invocation submits one composite
`GRAPH` task to the task window. The shell holds the invocation's boundary
arguments and completes once all its sub-tasks have finished. Multiple shells
can reuse the same Graph. A **Graph image** is its serialized representation.
`GraphExecution` holds the mutable state of one invocation during materialization
and execution.

Every invocation places exactly one `GRAPH` task in the host task window. On a
first miss, the caller immediately submits an outer task shell keyed by Graph
identity while a recording thread records the DAG off the ordinary submit path. Internal
submissions build host-only sub-task metadata and assign output addresses from the
recording's own address space instead of consuming task-window slots or heap.
Later calls for the same in-flight identity submit more shells without waiting
for recording, and a call for a *different* identity opens its own recording on
its own thread rather than waiting. At orchestration completion, the caller joins
every recording, assigns each shell's heap storage and prepares the recorded Graph
representation that its runtime consumes.
Cached invocations submit the same one `GRAPH` task directly — a cache hit never
waits on a recording. Each runtime turns the saved topology into executable
sub-tasks; the Host Orchestrator does not append them to the top-level task window.

Boundary contracts are checked before an in-flight shell is accepted. Once a
shell has entered the task/dependency sequence, an unsupported construct found
by asynchronous recording is terminal for that orchestration; it cannot be
replayed as ordinary tasks without rolling back already assigned task IDs and
TensorMap producers.

## API

A Graph boundary uses `GraphTaskArgs`; a sub-task's arguments use
`CoreTaskArgs`, the existing incore argument type:

```cpp
// The values this Graph is built from. They are fixed for the run, so they belong
// to the Graph's identity rather than to its boundary: hash() joins the cache key,
// and operator== settles a key collision between two Configs.
//
// The constructor is not decoration. ConfigBase has a virtual destructor, so a
// derived Config has a virtual function and is therefore not an aggregate --
// `LayerConfig{4, false}` does not compile without one.
struct LayerConfig : simpler::hbg::ConfigBase {
    LayerConfig(int64_t blocks, bool transpose) :
        cohort_blocks(blocks), transposed(transpose) {}

    int64_t cohort_blocks;
    bool transposed;

    uint64_t hash() const {
        return simpler::hbg::config_hash(cohort_blocks, transposed);
    }
    bool operator==(const LayerConfig &o) const {
        return cohort_blocks == o.cohort_blocks && transposed == o.transposed;
    }
};

void layer(const GraphTaskArgs &args, const LayerConfig &config) {
    const ChipTensor &input = args.tensor(0).ref();
    const ChipTensor &weight = args.tensor(1).ref();
    const ChipTensor &output = args.tensor(2).ref();

    const std::array<uint32_t, 1> shape{input.shapes[0]};
    TensorCreateInfo intermediate(
        shape.data(), static_cast<uint32_t>(shape.size()), input.dtype
    );

    CoreTaskArgs matmul_args;
    matmul_args.add_input(input, weight);
    matmul_args.add_output(intermediate);
    matmul_args.add_scalar(args.scalar(0));  // forwarded boundary parameter
    TaskOutputTensors matmul = rt_submit_aic_task(
        config.transposed ? FUNC_MATMUL_TRANSPOSED : FUNC_MATMUL,
        matmul_args
    );

    CoreTaskArgs activation_args;
    activation_args.add_input(matmul.get_ref(0));
    activation_args.add_output(output);
    rt_submit_aiv_task(FUNC_ACTIVATION, activation_args);
}

void submit_layer(const GraphTaskArgs &args) {
    // On A2/A3 (no Calendar scheduler):
    //   rt_submit_graph(&layer, args, LayerConfig{/*cohort_blocks=*/4, /*transposed=*/false});
    // On A5, A6 and WSE (mandatory GraphSubmitOptions{calendar_hash}):
    rt_submit_graph(
        &layer, args, LayerConfig{/*cohort_blocks=*/4, /*transposed=*/false}, simpler::hbg::GraphSubmitOptions{0}
    );
}
```

The function pointer is the default Graph identity. A Config derives from
`simpler::hbg::ConfigBase` and declares `uint64_t hash() const` and
`bool operator==(const ItsOwnType &) const`; neither is virtual, and omitting
either is a compile error at the submission rather than a template expansion.
A Graph that takes no construction parameters passes nothing, which is the same
submission as passing `simpler::hbg::DefaultConfig{}`.

Within a bind the registry groups submissions by Graph id and checks the
exact Config type and `operator==`. Equal identities share one local key
even when they pass different execution scalars. Unequal identities select
separate Graphs even when their hashes collide. Local keys expire at bind
teardown.

When a Calendar needs a persistent Config identity, the local entry retains
that id for later calls in the same bind. On the first lookup the Callable
compares its most recent Config for this Graph id by type and value. On a
miss it uses the Config hash to find candidates and checks exact equality.
The Callable can retain immutable Config values across binds. Each new
bind still invokes the orchestration entry and records its own Graphs.
Configs equal under `operator==` must return the same hash. Build it with
`simpler::hbg::config_hash`, passing every field `operator==`
compares, in the same order, to keep collision buckets small.

A Config must be copy-constructible and self-contained. The registry can retain
it beyond the submit call, so a pointer or `string_view` into caller storage can
dangle. The Graph body receives its own copy whether a worker records it or the
submitting thread records it inline. A cache hit skips the recording copy.

Construction parameters are separate from the execution scalars in
`GraphTaskArgs`: changing a Config selects a different Graph rather than
patching an existing one, while a boundary scalar is refreshed per invocation and
patches nothing.

An explicit identity is available for call sites that want to choose what counts
as the same Graph, rather than letting the Graph function's address decide:

```cpp
// A2/A3:
//   rt_submit_graph(GRAPH_KEY("qwen_decoder_layer_v1"), &layer, args, LayerConfig{4, false});
// A5, A6 and WSE:
rt_submit_graph(
    GRAPH_KEY("qwen_decoder_layer_v1"),
    &layer,
    args,
    LayerConfig{/*cohort_blocks=*/4, /*transposed=*/false},
    simpler::hbg::GraphSubmitOptions{0}
);
```

The explicit-key overload drops the Graph function pointer from the cache
identity, so two distinct Graph functions given one key share a single recorded
Graph. That is both what the overload is for and its one hazard, and the
hazard is silent: an explicit `GRAPH_KEY` must be unique for every distinct Graph
function in an orchestration callable, or one of them replays the other's
recorded topology.

`GraphSubmitOptions` is architecture-separated between runtimes without a
Calendar scheduler and runtimes with Calendar bucketed PGO:

- **A2/A3** (`src/a2a3/runtime/host_build_graph/common/orchestration_api.h`)
  exposes no `GraphSubmitOptions`; `rt_submit_graph` accepts only the Graph
  identity, boundary `GraphTaskArgs`, and optional `Config`.
- **A5, A6 and WSE** (`src/{a5,a6,wse}/runtime/host_build_graph/common/orchestration_api.h`)
  require `simpler::hbg::GraphSubmitOptions{bucket}` (`uint64_t calendar_hash`,
  with no default constructor and no omitted-options overload) as the final
  argument on every `rt_submit_graph` overload, following `Config` when present:

```cpp
rt_submit_graph(&layer, args, simpler::hbg::GraphSubmitOptions{bucket});
rt_submit_graph(&layer, args, config, simpler::hbg::GraphSubmitOptions{bucket});
```

On A5 an invocation can name earlier outer kernels or Graph calls as resource
predecessors. For example, this chain protects a producer, then two Graph
invocations, from a subsequent blocking consumer.

```cpp
const auto producer = rt_submit_task(producer_kernels, producer_args).task_id();
const auto g = rt_submit_graph(&layer, args, config, simpler::hbg::GraphSubmitOptions{bucket, &producer, 1});
const auto h = rt_submit_graph(&layer, other_args, config, simpler::hbg::GraphSubmitOptions{bucket, &g.task_id, 1});
rt_submit_task_with_resource_deps(consumer_kernels, consumer_args, &h.task_id, 1);
```

The Host consumes the list during submission, even for a cached or in-flight
definition. Each invocation owns its outer edges. A sub-task ID is valid
only within its recording. Cross-boundary order uses the existing phase
barrier, so the earlier phase must be able to finish independently.
Use completion dependencies for data. A6 and WSE reject nonempty resource lists.

On A5 `host_build_graph`, all three `CallConfig::calendar_pgo_mode` settings
look up the same two Calendar scopes per registered Callable. On a miss,
`"default"` trains both scopes, `"graph_only"` trains only sub-Graphs, and
`"disabled"` trains neither. Each untrained scope caches its static plan
immediately. Switching modes reuses cached plans without retraining.

1. **Top-level outer scope** requires one call to
   `rt_set_outer_calendar_hash(uint64_t)` in the outer orchestration
   unless the Worker or Callable sets `disable_pgo=True` to bypass both
   caches. It keys the outer phase skeleton (including fixed Graph invocation
   slots and cross-phase ordinary placement) and ordinary-phase `CalendarPlan`s.
2. **Sub-Graph scope (`(config_id, GraphSubmitOptions::calendar_hash)`)**:
   keyed by the collision-free `Config` identity (`graph_id`, `Config::hash()`,
   type, and `Config::operator==`) plus `calendar_hash`, with no
   argument-derived `GRAPH_ARGS` fallback. Each invocation still binds its own
   Graph arguments and counters independently of the Calendar bucket.

Setting `SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` (default `0` / unset) enables
reference-structure recording and per-field structure verification for both the
outer scope and the sub-Graph scope (including same-`Config` body invariance
across binds, even when Calendar PGO is disabled). When unset or `0`, non-DFX
binds skip reference-structure construction and comparison.

An invocation may declare explicit predecessors with
`GraphTaskArgs::set_dependencies`. They order that invocation's outer `GRAPH`
shell, including its first recording and an in-flight or cached reuse. Their
count and ids may change between invocations without changing the Graph.
The recording's formal parameters contain no such predecessors; recorded tasks
must still express their internal edges using their own local ids or boundary
tensor provenance. An accepted submission returns a valid outer `task_id` on
all three paths. That completion covers the whole body, never one internal task.

The Graph cache belongs to one orchestration run and is never persisted.
It uses `graph_key` directly for recording, reuse, upload matching, and Graph image
framing checks. Separate runs have independent caches, so orchestration
callable identity is not part of the key.

A caller that emits one C++ function per Graph wants `rt_submit_graph(function,
args)` on A2/A3 (or `rt_submit_graph(function, args, GraphSubmitOptions{bucket})`
on A5/A6/WSE) instead: the function's address is already the right identity.

There are no public `GraphArgs`, `GraphBindings`, `Patch`, or `ScalarRef`
types. The boundary is represented by `GraphTaskArgs`, which a Graph function
receives as `const GraphTaskArgs &`. It is sized independently of
`CoreTaskArgs`, and forwarding a boundary scalar into a task's `CoreTaskArgs`
crosses those two capacities without either naming the other: what
`args.scalar(i)` hands out identifies a parameter, not the `Arg` holding it.

`CoreTaskArgs` and `GraphTaskArgs` cross the orchestration/runtime shared-library
boundary. Their object layouts, including scalar-origin offsets, are identical
with `SIMPLER_DFX=0` and `SIMPLER_DFX=1`. Diagnostic operations may compile out,
while the argument storage retains its extent so a replay still inherits the
current invocation's scalar values.

Boundary scalars are formal parameters. `args.scalar(i)` answers parameter `i`
itself rather than its value, so forwarding it —
`task_args.add_scalar(args.scalar(i))` — makes the destination slot follow that
parameter on every replay. A slot names the parameter it came from, not the
`Arg` it was copied through, so provenance survives any number of intermediate
copies.

A boundary scalar offers no value read at all, and the type system says so: an
`InheritableScalar` has no conversion to a number, so `uint64_t v =
args.scalar(i)` and `static_cast<int32_t>(args.scalar(i))` do not compile, and
there is no `args.scalar<T>(i)` to reach for either.

That is not a restriction on what a body may compute with — it is where the
value comes from. **A Graph's fixed values live in its `Config`,** which the
body receives alongside the boundary:

```cpp
void layer(const GraphTaskArgs &args, const LayerConfig &config) {
    const int64_t cohort = config.cohort_blocks;   // fixed for the run
    sub_task.add_scalar(args.scalar(0));           // refreshed per invocation
}
```

The split is what each half is for. A boundary parameter is refreshed out of
the submitting invocation's own payload, so it is what a body *forwards*; a
Config value is folded into the Graph key, so two different Configs record two
Graphs and a body may read either one as an ordinary number. Taking a
number out of a boundary parameter instead would freeze the recording
invocation's value into the Graph and replay it for every invocation
after — which is why that read does not exist.

Holding a handle in a named local is safe: a handle carries its own origin, so
a slot it is forwarded into still names parameter `i` however many locals it
passed through. `auto` is the audit — `InheritableScalar` converts to nothing,
so a use that is *not* a pure forward fails to compile.

Because the diagnostic is the absence of a conversion rather than a
deprecation, it has no blind spot. A value read inside third-party template
code — `EXPECT_EQ(args.scalar(i), v)` is the case that motivated this — fails
there too, where a `[[deprecated]]` attribute would have been suppressed for
being instantiated inside a system header. To inspect a slot's raw bits without
reading it as a parameter — which a test may legitimately want — use
`pack_scalars()`, which hands out the slots rather than the parameters.

A derived value needs the same treatment as a read: `args.scalar(i) + 1` does
not compile, and there is no spelling that makes it. Compute it before
constructing the boundary and pass it as its own parameter, perform the
transformation in a kernel, or put it in the `Config` when it is fixed for the
run.

Boundary scalar slots are read-only: `scalar()` hands out the parameter, not a
mutable reference, so a binding cannot be overwritten after it is forwarded.

**Only a parameter of the Graph's own boundary is refreshed on replay.** The
Graph's scalar source refs index that boundary and nothing else, so a slot
that inherits anything else — a slot of some other `GraphTaskArgs`, or one built
inside the body — is recorded Graph data holding the value it resolved to at
record time. The runtime does not reject that; which slot a body inherits from
is the author's declaration, and this is the declared consequence. Two notes on
why it cannot be diagnosed instead:

- An address cannot tell "created inside this body" from "created outside it".
  The body's `Arg`s are stack locals while the boundary lives on the in-flight
  entry, so their relative addresses are a platform accident, not a guarantee.
- Whether the outside slot's value changes between invocations is invisible
  here. If it does, the Graph keeps replaying the recorded one.

## Supported varying and fixed data

- Boundary ChipTensor addresses may change for every invocation.
- A boundary scalar's value may change for every invocation — every one of them
  is refreshed out of the submitting invocation's own payload, and none takes
  part in the reuse condition. Their count is fixed by the recorded boundary
  contract. Unused boundary scalars are allowed and do not create internal
  scalar patches.
- A Graph boundary may contain no ChipTensor at all. A body that reaches its
  buffers through handles its `Config` carries passes none, and such a boundary
  records and publishes like any other. Every tensor such a body touches it
  produces itself: a tensor the caller owns but did not pass as a parameter is
  refused, whatever the boundary's count.
- Construction parameters — the Graph's `Config` — are part of Graph identity
  and may control the function's task count, kernel selection, or other
  structural choices. Two Configs that differ record two Graphs.
- Boundary ChipTensor shape, stride, dtype, size, direction, contiguity, and
  alias partition must match the first invocation.
- A parameter's view origin (`start_offset`) may move between invocations, but
  only by moving its whole alias partition: what the contract compares is each
  parameter's origin *relative to the lowest-numbered parameter sharing its
  buffer*. A recorded tensor derived from a parameter stores its origin relative
  to that parameter, so a uniform shift of the partition is absorbed when the
  tensor is rebound; a shift of one member against another is not, because the
  overlap geometry recording inferred from those origins is baked into the
  Graph. A sliding-window caller that hands the same cache a different
  slice each invocation therefore keeps reusing its Graph.
- The buffers a boundary names must be pairwise identical or disjoint. Two
  parameters either share a buffer exactly — same address and same size, as two
  views of one tensor do — or share nothing. This one is a **precondition, not a
  checked property**: hazard tracking groups by buffer address, so two buffers
  that partially overlap at different addresses would be called unrelated memory
  and the edges between them would be lost. A runtime-allocated buffer satisfies
  it for free, since one allocator hands out disjoint blocks; boundary storage is
  caller-owned, though, and a caller-provided device address
  (`ChipTensor.make(..., child_memory=True)`) is outside that guarantee, so for
  those the caller supplies the precondition. Proving it per invocation would
  cost an ordering of the addresses, which is the whole cost of a sort.
- Two things about a boundary's buffers *are* checked, because each is
  answerable from one address alone. None of them may be empty. And two
  parameters at one address must name one size — a parameter's recording-space
  window is reserved once per address and sized from the first parameter to
  claim it, so its group has to agree on how wide that is. Either refusal fails
  the run.
- Everything else about the body's shape is the author's declaration, not a
  checked property. A Graph key asserts that two invocations record the same
  topology: the same task count, the same kernel selection, the same edge set,
  and the same overlap geometry within an alias partition. The runtime validates
  none of it.
- Internal task scalars with no boundary source are fixed recorded Graph data.
- Boundary storage is caller-owned. `INPUT`, `INOUT`, `OUTPUT_EXISTING`, and
  `NO_DEP` are supported. A boundary `TensorCreateInfo` tagged `OUTPUT` is not.
- Early-resolve hints apply while recording the first invocation. Replayed
  sub-tasks use the saved completion topology without the hint.
- Every tensor a recorded task uses must come from the Graph's own boundary — a
  parameter, or a view derived from one — or from another sub-task's output.
  A tensor that entered the body any other way, such as a global or one produced
  before the Graph, is refused by name: recording is abandoned and the bind fails
  rather than baking a Graph that would rebind that tensor to someone else's
  buffer. Pass it as a boundary parameter instead.
- A recorded task may not name a GLOBAL task submitted before the Graph in its
  internal edges. Order the outer shell behind that producer through a boundary
  tensor or an invocation-level explicit predecessor. An external task id read
  directly inside the recorded body is still refused by name.
- A recorded task may carry a dispatch predicate. Submit resolves a predicate
  into an absolute GM address, which no Graph can hold, so the Graph
  stores the operand tensor plus the element index within it, and materialize
  rebinds the tensor and resolves the pair per execution. The operand may be a
  boundary ChipTensor or another sub-task's output, but not the consuming
  task's own output; the predicate itself creates no dependency, exactly as on
  the ordinary path, so the caller still declares one on the operand's producer.

Structural or alias mismatch latches `SIMPLER_ERROR_INVALID_ARGS` and names, in
one log line, which parameter moved and in which field. The invocation publishes
no shell and opens no recording, and no heap offset recorded for one shape is
ever reused for another.

**A mismatch fails the run; it is not a retry and not a fallback.** The
Graph cache holds one record per Graph key and nothing evicts or replaces
it, so a boundary that disagrees with its Graph disagrees with it for good.
Reporting that is the point: the alternative is an invocation that computes the
right answer while silently losing Graph reuse for the rest of the run,
which is a performance cliff with no symptom.

This is what bounds a `Config`. A value that genuinely is fixed for the run
costs nothing there: it is folded into the key once, and every invocation
carrying it finds the same Graph. A value that varies per invocation puts
a *new key* on every submission, so each one records its own Graph and the
cache fills with single-use entries — which costs more than the bodies it was
meant to skip. Pass such a value through the boundary instead; a boundary
parameter is refreshed on replay, so one Graph keeps serving every
invocation.

## Qwen decoder-layer example

The upper layer packages all ChipTensor I/O in `GraphTaskArgs`; the wrapper has no
separate `hidden`, `weight`, or `output` parameters:

```cpp
void qwen_decoder_layer(const GraphTaskArgs &args) {
    const ChipTensor &hidden = args.tensor(0).ref();
    const ChipTensor &attention_weight = args.tensor(1).ref();
    const ChipTensor &mlp_weight = args.tensor(2).ref();
    const ChipTensor &output = args.tensor(3).ref();

    const std::array<uint32_t, 1> hidden_shape{hidden.shapes[0]};
    TensorCreateInfo attention_out(
        hidden_shape.data(), static_cast<uint32_t>(hidden_shape.size()), hidden.dtype
    );

    CoreTaskArgs attention_args;
    attention_args.add_input(hidden, attention_weight);
    attention_args.add_output(attention_out);
    attention_args.add_scalar(args.scalar(0));  // forwarded token position
    TaskOutputTensors attention =
        rt_submit_aic_task(FUNC_ATTENTION, attention_args);

    MixedKernels mlp;
    mlp.aic_kernel_id = FUNC_MLP_AIC;
    mlp.aiv0_kernel_id = FUNC_MLP_AIV;

    CoreTaskArgs mlp_args;
    mlp_args.add_input(attention.get_ref(0), mlp_weight);
    mlp_args.add_output(output);
    rt_submit_task(mlp, mlp_args);
}

void submit_qwen_decoder_layer(const GraphTaskArgs &args) {
    // A2/A3 use rt_submit_graph(&qwen_decoder_layer, args).
    rt_submit_graph(&qwen_decoder_layer, args, simpler::hbg::GraphSubmitOptions{0});
}

void decode_three_layers(
    const std::array<ChipTensor, 3> &hidden,
    const std::array<ChipTensor, 3> &attention_weight,
    const std::array<ChipTensor, 3> &mlp_weight,
    const std::array<ChipTensor, 3> &output,
    const std::array<uint32_t, 3> &token_position
) {
    for (std::size_t layer = 0; layer < hidden.size(); ++layer) {
        GraphTaskArgs args;
        args.add_input(
            hidden[layer],
            attention_weight[layer],
            mlp_weight[layer]
        );
        args.add_output(output[layer]);
        args.add_scalar(token_position[layer]);
        submit_qwen_decoder_layer(args);
    }
}
```

All three layers submit one Graph task each. The first starts background
recording, while layers two and three immediately submit outer task shells for
the same in-flight identity. The first following non-Graph operation (or
orchestration completion) joins recording and finalizes all three shells with
the new Graph. Each invocation patches the current layer's
`token_position`; it is a boundary scalar refreshed on every submission
and is not part of the Graph key.

## Recorded Graph

Recording uses host-only C++ state:

- `std::vector` for sub-tasks, tensors, scalars, fanins, and pending uploads;
- `std::unordered_map` for the per-run Graph cache;
- `std::unordered_map` for the recordings in flight, keyed by Graph identity and
  holding each entry by `std::unique_ptr`, guarded by a mutex and completion
  condition while the recording threads publish their Graphs.

The cache stores at most 16 Graphs and allocates each entry to its actual
serialized size. Published and in-flight entries count against the same limit,
since an in-flight one has already claimed its identity. No fixed maximum-size
recording array is copied on a cache hit.

A recording addresses its body in a space of its own, starting at
`GRAPH_RECORD_BASE = PACKED_OUTPUT_ALIGN`. The boundary's formal parameters come
first, one address per buffer — parameters sharing a buffer share an address —
each claiming as much room as the argument it stands for. A sub-task's
packed outputs are bumped from the end of that region. Both are positions in the
recording's own space, not addresses of anything.

Moving the parameters into that space is what makes a recording closed. The body
derives every tensor it uses from a parameter or from another sub-task's
output, so no address the caller owns reaches the Graph — the caller's real
addresses travel with the outer shell's own arguments instead. The base is
non-zero so that no recorded object sits at address 0, which a task slot uses as
its "has no packed output" sentinel, and it is `PACKED_OUTPUT_ALIGN` specifically
because that is the finest granularity any recorded address takes.

Parameters sharing a buffer must land on one address, and parameters over
different buffers on different ones, because hazard tracking groups by buffer
address: splitting one buffer across two addresses drops the WAR/WAW edges
between its views, and merging two buffers onto one invents edges the body never
had. `graph_alias_partition` settles that grouping in one hashing pass over the
addresses — argument order is the scan order, so each parameter's representative
is simply the first parameter that reached its address. What the pass does *not*
do is prove the distinct addresses name non-overlapping memory; that is a
precondition the allocator supplies (see "Supported varying and fixed data").

**Classification is by provenance, not by address range.** Each boundary tensor
is stamped with `TaskId::Space::PARAM` and its parameter index, each recorded
output with `Space::SUB_TASK`, and views propagate the stamp — so a tensor's
`owner_task_id` says which of the two cases it is. A tensor owned by neither,
meaning one that entered the body without passing through the boundary, is
refused by name and the Graph is abandoned rather than recorded. Ranges could not
answer this: a recording's space starts just above zero and a real device address
is 48-bit, so the two overlap, and an address test would attribute a foreign
tensor to whichever parameter it happened to land on.

**A recorded tensor is its own relocation record.** Nothing travels beside it
saying where its storage comes from: its owner already says that, and only its
buffer address has to move. A parameter's is dropped — replay takes the buffer
from this invocation's argument — and a body tensor's is stored relative to the
Graph's compacted output region `[0, required_heap)`. After recording,
`compact_graph_heap` packs internal buffers by completion-lifetime order without
adding dependencies: offsets may be reordered by size and non-overlapping
lifetimes may share the same relative offset, while replay still adds only the
committed heap base to every internal tensor offset. Compaction obeys `GraphHostState::heap_respect_early_dispatch` (default `true`,
required on A2/A3 for speculative early dispatch and kept conservatively
enabled on WSE). On A5 and A6, where the Calendar scheduler has no speculative
early dispatch, bind sets it to `false` so recorded Graph compaction uses exact
DAG completion order to match top-level heap planning. Recorded Graph placement
allows 16 million conflict checks. If it exhausts that budget or grows the live
heap span, it keeps the original relative offsets.
Everything else in the tensor is carried absolutely, because the boundary
contract pins the fields a replay would otherwise have to supply.

Top-level planning on A5 and A2/A3 normally allows 16 million checks and
64 MiB of estimated host memory. If the aligned raw layout would exceed the
configured device heap on A2/A3, the top-level planner can spend up to
512 million checks and 512 MiB of estimated host memory to find a smaller
layout. The device capacity stays fixed. Bind checks the aligned span again
after planning, including when the planner falls back to the raw layout.

### First-miss host threading

`graph_begin` computes the Graph identity before the body is recorded. On a
cache miss, the calling thread allocates a zero-heap outer task shell, records
its boundary dependency edges, captures the boundary into the in-flight entry,
and returns. A recording thread reads that entry's parameter list, records the
sub-tasks in the recording's own address space, and builds and hashes the
Graph. The first call waits only
until that private job has been installed in the recorder queue; it does not wait
for the operating system to schedule the thread or for `graph_prepare` to bind
the private recording state. The keyed in-flight entry and zero-heap outer shell
already exist before the job is enqueued, so later same-identity submissions can
safely proceed immediately. The runtime reuses the pool across callables and
runs. Registration prewarms eight workers and parks them on a condition
variable. Each worker owns its recording
scratch as an ordinary object; a borrowed TLS pointer selects it while the worker
runs, without registering a TLS destructor. Synchronous fallback recordings lease
independent scratch from their GraphHostState and return it to a bounded cache on
retirement. No scratch retains an entry's boundary after retirement.

RuntimeModule acquires a host-service lease when loading an HBG runtime. Releasing
the last safe owner closes pool admission, drains accepted jobs including closure
destruction, joins workers and destroys scratch before dlclose. Releasing one of
several owners does not stop their shared pool. A later owner can create a fresh
pool if another loader reference kept the SO resident. Terminal abandonment retains
both the module reference and its service lease.

**Distinct identities record concurrently.** The recorder owns a fixed 16-slot
job queue. The eight prewarmed workers reuse their recording scratch and handle
up to eight concurrent recordings without creating threads during submission.
Each new in-flight entry reserves space for its boundary tensors and matching
metadata based on the number of tensor arguments in that call. A ninth or later
concurrent miss grows one worker per additional job, up to the 16-Graph
limit, so the prewarm does not turn into an eight-recording concurrency cap.
Growth happens inside the submission that needs it, so it lands on the submitting
thread: a workload whose Graph count exceeds the prewarmed count pays a
`pthread_create` (measured 32-74 us each) in the middle of its submission burst.
Recording touches no shared allocator state and each recording classifies Tensor
sources only against its own sub-tasks and its own boundary, so two
recordings cannot see each other's addresses even though both address their
bodies from `GRAPH_RECORD_BASE`: a tensor's provenance names a parameter or a
task of the recording that stamped it, and nothing resolves it anywhere else.
What serializes is only the per-identity rule: at most one recording per Graph
key, which the keyed in-flight map enforces.

`graph_begin` checks the published Graph cache first. A published Graph is
immutable, so replay can submit its shell without waiting for any recorder.
An identity that is neither published nor in flight opens its own recording.

On A5, a key stays in the in-flight map until commit, even after publication.
All submissions of that key during this interval defer their separate execution
storage to commit. This keeps reservations in submission order and prevents
recorder timing from changing the top-level heap placement cache key. A replay
after commit reserves its execution storage immediately.

The queue handoff hands `graph_prepare` the in-flight entry's own address,
carried through `GraphScopeResult::recording_handle`. Prepare therefore neither
searches for its recording nor reacquires the Graph cache mutex: until its
thread ends or aborts, later same-identity submissions only read the immutable
captured boundary under that mutex. Avoiding the redundant acquire prevents the
short main-thread submit loop from starving a recording thread before it can
enter its private state, and the handle makes recording into another identity's
state unrepresentable rather than merely unlikely.

Calls for the same identity while recording is in flight follow the same shell
submission path on the calling thread. Their task IDs and TensorMap producers
therefore enter the ordinary program-order sequence while its recording thread is
executing `record_sub_task` and `build_graph_image`.

**Ordinary submissions do not join the recorders either.** `rt_submit_task`,
`rt_submit_dummy_task` and `alloc_tensors` proceed while any number of Graphs
are recording, because an ordinary task depends on nothing a recording produces:
the outer shell entered the task sequence and registered its TensorMap producers
at `graph_begin`, so fanin against it is already correct, and the deferred heap
block the shell still needs is an independent bump reservation. The consequence is
that heap-address order stops matching task-id order — an ordinary task submitted
during a recording takes its block first — and nothing depends on that
correspondence: reservations are independent bumps, relocation is
address-window-based rather than order-based, and `host_build_graph` retires
nothing during a run.

Commit is therefore a barrier at exactly one point, orchestration completion. It
waits for **every** recording to leave `RECORDING`, then walks deferred shells in
original submission order and reserves each shell's execution storage. The
contiguous layout used by A2/A3 also reserves the Graph's `required_heap`
as part of that block. A5 Calendar sets each Graph's packed output range during
binding, when all Graphs are available. Image preparation resolves each
shell's Graph reference. The completion barrier waits on recording
*state*, not on the recorder pool: a job returns from `graph_end` before its own
captures are destroyed, so the host orchestration entry's scope guard joins the
jobs belonging to this bind's `RuntimeContext` separately, on both normal return
and exception unwinding, before the build state those jobs borrow goes out of
scope. Completion includes capture destruction. An independent bind can finish
while another bind's recorder is still running; both continue to share the pool's
worker and queue capacity. A scope transition is deliberately
not a barrier either: the main thread has already submitted the outer Graph shell
into that scope, while scopes executed by a recording thread are no-ops on the
real scope stack.

Making a barrier out of every ordinary submission is what a single-slot recorder
needed and what this design does not. What it costs depends on how an orchestration
interleaves: a loop whose body is nothing but Graph submissions drains only once,
after the loop, by which time the recording has had every later submission to
overlap with. A loop that allocates a cross-block tensor per iteration drains on
its *second* iteration instead, with the recordings just started. In a decode
measured in that second shape — four Graphs, one `alloc_tensors` per iteration
— the drain cost a third of the orchestration window, with the submitting thread
stopped and four recording threads running. With the barrier only at completion,
14% of that pass's submissions land inside the recording span instead of 0.2%, and
the recorders rather than the submitter become the tail.

Host phase records therefore show `graph_submit`, `submit_task` and
`alloc_tensors` on the main lane overlapping `record_sub_task` and
`build_graph_image` on the recording lanes.

At `graph_end`, the recorder packs the Graph into a contiguous, pointer-free
Graph image containing the following data.

- sub-task order and AIC/AIV/MIX/SPMD kernel metadata;
- `root_indices` plus both directions of the immutable topology:
  fanin CSR and fanout CSR;
- each sub-task's early-dispatch verdicts (`ED_FLAG_CANDIDATE` when every
  producer allows early resolve and the task itself carries no predicate, a
  dispatchable shape and at least one internal producer; `ED_FLAG_TRACKED` when
  some candidate names it as a producer). A terminal candidate also records
  `ED_FLAG_GRAPH_FRONTIER` and `ED_FLAG_TRACKED` for cross-Graph preparation.
  A candidate's fanin CSR row is stored
  sorted by producer index, so its tail names its deepest producer; every other
  row keeps record order. Materialization copies the recorded flags into each
  sub-task's slot, where the publish chain
  reads them: a candidate registers on its producers' chains and pre-stages
  once they have all published. The verdict covers non-root tasks only —
  qualification needs a producer to bet on, and a body root has none inside the
  body — so a root's verdict is not recorded here but decided at
  materialization;
- one packed-heap offset per sub-task;
- each sub-task's ChipTensors, stored relative to whatever replay rebases
  them against and carrying the owner that says which that is;
- fixed scalar values plus boundary-scalar source indices.

The recorded boundary itself — the parameters, their directions, and the alias
partition they form — is **not** in the image. It is held beside it, on the host,
because only the host reads it: it is what a later invocation is matched against,
while materialize takes the boundary from the outer task's own payload.

The header carries the object magic, the Graph key, and the image size. The
framing check requires the magic, a size that admits a `Graph`, a
`total_bytes` equal to the header's own, and a key equal to the header's before
any section offset is read out of the image.

All references are 32-bit offsets from the Graph image base. A tensor is stored as
`TensorData`, the 96-byte base the 64-byte-aligned runtime `Tensor` derives from:
the image is built in a byte vector, which has nowhere to put an over-aligned
element. The upload is therefore one contiguous copy with no raw Host pointers
and no relocation pass.

The recorder constructs the sub-tasks, their dependency rows and the packed argument
layout before publishing the Graph. A2/A3 and A5 consume that topology directly.
Their image readers check the frame and bound reads to the selected image.
Each invocation binds the recorded tensor and scalar references to its own boundary
arguments and checks its execution storage. At bind time the Host resolves
kernel IDs against the current registration. A2/A3 share the resulting child
entries across invocations of the same template in one launch. A5 binds
entries to the launch template and checks the task shapes supported by
Calendar. Reusing a recorded Graph does not preserve kernel addresses from
an earlier bind.

There is no cache schema version. The cache is per run and starts empty, so a
persistent-format version would currently have no effect.

## Cache hit and memory

For a cache hit, the Host Orchestrator:

1. validates the fixed boundary contract;
2. reserves one task-window slot;
3. reserves storage for execution state and arguments. A2/A3's packed block
   also includes the Graph's `required_heap` for internal intermediates.
   A5 Calendar chooses the packed output address after all Graphs are ready;
4. computes only external fanin and boundary tensormap effects;
5. emits one outer `GRAPH` task;
6. stores boundary values in the outer task's ordinary compact argument pools.

The outer Graph's tensor region holds ordinary `Tensor` values, one pool slot per
boundary parameter — the same element type and stride every other task's argument
pool uses. That uniformity is what lets the shared-memory restack walk every
task's tensors in one pass rather than switching element stride on the `GRAPH`
kind. Graph scheduling never dispatches the outer payload as a kernel payload;
device materialization reads the boundary from it directly.

Sub-tasks consume no task-table slots. One execution storage range holds their
descriptors, payloads, slot state, argument pools, fanin rows and completion states:
`[GraphExecution][ChipTaskStorage...][tensor pool][argument pool][fanin rows][fanin indices][task_states]`.
The state array is last because a byte needs no alignment, so appending it moves no other
region. A2/A3 places this storage in the shell's heap block, after `required_heap`
bytes of packed outputs. A5 Calendar uses a separate address in the shell for
execution storage and gives each serial Graph the same packed output address.

Each invocation has independent pools. A sub-task uses `tensor_offset` to
locate its descriptors. The argument layout depends on the scheduler.

- A2/A3 allocates `scalar_arg_count` words and uses each task's `scalar_offset`.
- A5 Calendar reserves `kernel_argument_words` words. Each child gets a
  64-byte-aligned vector of Tensor descriptor addresses followed by Scalar
  values, with a minimum of one line. A child with one Tensor and no Scalars
  still consumes 64 bytes. The materializer advances by each aligned span and
  binds the payload's Scalar reference to the tail of the same vector.
  The recorded `scalar_offset` indexes the constants and inheritance records.
  The child counts partition the two source arrays in order, independently
  of the Graph boundary signature. Host and AICPU check that both cursors
  consume their arrays exactly and agree on the aligned word total.
  Optional capture data follows the Graph header. Each child's nonzero
  `dump_source_offset` is relative to the start of this Graph.

The materializer copies the Graph's fanin CSR into the two regions following
the argument pool. Other threads use that invocation's private copy. A child
keeps `fanin_count` at zero and leaves its fanin delta unbound.

The Host computes the execution-storage size before allocating it. It records
the Graph image's position in the run's section as the outer
task's `graph_image_offset` and compacts the outer payload's tensor/scalar
regions with every other task's argument pools. The copied arena zone and
compact shared-memory image travel in one H2D on A2/A3. During Host-order
M discovery on A2/A3, the materializer constructs `GraphExecution` in the
invocation's execution storage. Active A5 callers initialize their separate
execution storage through the shared full-localization entry. Initialization
binds the execution to the Graph that offset names and to the outer
payload, then puts the execution pointer in the outer slot's `graph_context`. Sub-task storage
remains untouched until bounded materialization begins.

## Scheduler flow

Host orchestration builds the complete task image before device execution. At
the end of orchestration, the Host copies one bind image containing the
compacted shared-memory task window and argument pools, then launches the
Scheduler. Slot task and payload references remain self-relative.

### A5 HBG calendar execution

The Host builds a calendar template for each recorded Graph. Each invocation
has its own dispatch range and relocated arguments.
One AICPU thread relocates the arguments of every child task and binds all
dispatch replicas for an invocation. Different threads may finish preparing
invocations out of order. AICPU advances each cluster's ready watermark only
through consecutive invocations whose bindings and required calendar rows
are ready. A startup prefix embedded by the Host counts as assembled for
this check. For a Phase-0 Graph, the watermark may advance while the prefix
is still being copied. The leader waits for all partitions to finish copying
before issuing `START`.

AICore executes phases in calendar order. Before entering an invocation, it
waits for the range's predecessor gates and for the ready watermark to cover
that invocation. At each phase boundary, all lanes finish their assigned
deferred-completion waits and rendezvous at `SyncAll`.

When supervision is enabled for a calendar containing Graphs, the supervisor
counts one progress credit per phase boundary and one per retired lane.
It also waits for all registered deferred completions to settle. See the
[A5 range and defer contracts](../../../a5/runtime/host_build_graph/README.md)
and [WSE Graph replay](../../../wse/docs/deployment.md#graph-recording-and-replay).

### A2/A3 HBG launch-package materialization

Bind packs the run's framed Graph images into one section and appends it to the
AICPU launch arguments. RTS copies the section as part of the launch. Each outer
Graph task identifies its recorded image through
`TaskDescriptor::graph_image_offset`, an offset inside that section, and
`graph_context` stays null until M initializes the execution shell
in the outer heap.

Each reading AICPU thread decodes the section through its **own** view of its
launch arguments, by fixed-size copies into aligned locals: a launch package
belongs to the thread that entered with it, and the completion gate is a
last-one-out latch rather than a barrier, so no address in one thread's package
may be shared with a peer. The fanin CSR is copied by value into the execution's own storage tail
only when topology preparation runs. On A2/A3, all threads first reset their
own task-state ranges and join the initialization barrier. M then walks the
Host task list in submission order, initializes each shell, copies its fanin CSR
and release-publishes bounded prefixes of materialized sub-tasks. P/S independently
classify disjoint outer-task strides in bounded batches during their execution
loops. Classification has no all-thread join before dispatch.

Graph body intake is assigned by outer task id across S threads. Each owner
acquires `published_tasks`, registers the next bounded range of dependencies,
and release-publishes `admitted_tasks`. A not-yet-prepared Graph pauses only
that owner's Graph intake cursor; ordinary-task intake and dispatch continue.
M never registers wake lists or produces ready tasks. The shared
localization entry binds the shell and fanin CSR for A5 callers. `Graph::execution_storage_bytes` includes the CSR's rows and indices.
In simulation the runner publishes a run-owned host snapshot rather than a
thread launch package.

External readiness may arrive before a shell exists. The per-slot atomic latch
and shell-pointer publication preserve either ordering. Root routing and
speculative root staging are restricted to the admitted prefix. This keeps a
prepared-but-unadmitted root from holding cores before its release path exists.

This design does not overlap orchestration and scheduling within one run.
Prepared-successor pipelining can overlap preparation of run N+1 with device
execution of run N, while Graph cache hits reduce repeated orchestration work
inside a run.

A Graph is placed in two independent control flows, which reach the runtime by
different routes:

- Host-order discovery: the dedicated, core-less materializer M discovers and
  consumes each Graph continuously, even while external fanin is pending. No
  leader collects a Graph list ahead of execution. Each slice
  expands at most four sub-tasks, publishes its new range and checks stop/error
  state. M finishes that Graph before discovering the next Graph. Core-owning S threads remain available for dispatch.
- external fanin readiness: acted on inline by `push_ready_routed`, on the
  completion path, in the same call that releases an ordinary early-dispatch
  consumer. A shell occupies no core, so its readiness is a release rather than a
  dispatch and needs no queue of its own.

A2A3 runs with recorded Graphs require five active AICPU threads. Three
core-owning dispatchers (S) work alongside one completion resolver (P) and
one materializer (M). The host rejects the run if the probed pool contains
fewer than five usable CPUs. M reads
its own launch-package Graph image view and never participates in the S drain.
Normal termination requires both task completion and M's final publication tail;
actual materialization progress contributes to the scheduling watchdog.

Keeping release off the scheduler loop is load-bearing, not incidental. A
`sync_start` cohort that cannot fit enters the global drain, and every Scheduler
thread then skips the rest of its loop until the drain clears; a release path
placed behind that check could not free the cores such a drain waits on, which
is the deadlock recorded as #2256. The completion path runs on the resolution
thread, which never takes part in a drain.

Each execution has three lifecycle phases, independent of external readiness:

| Phase | Contract |
| ----- | -------- |
| `SUBMITTED` | The body is not fully materialized. It may be queued or partially materialized, and published sub-tasks may already run and complete. |
| `MATERIALIZED` | Every sub-task is materialized. External dependencies may still be pending, and tasks may be queued or running. |
| `COMPLETED` | Every sub-task has completed; the shell releases its external consumers. |

The phase and monotonic `external_ready` flag share one atomic control byte.
Root routing requires external readiness and a root index below
`admitted_tasks`; it does not wait for the `MATERIALIZED` phase.
`route_cursor` assigns each admitted index to exactly one routing caller.
Non-roots become ready through their internal producers' completion paths.

Both events try routing: the completion path signals external readiness, and
each S intake pass admits its newly prepared range.

`materialize_busy` serializes materialization slices. The task-storage base is
initialized during localization and remains immutable; `published_tasks`
bounds access to constructed entries; `admitted_tasks` bounds routing and
staging after dependency registration. Progress counters
distinguish queued, partially materialized, and partially completed work
without additional lifecycle phases.

Internal dependency readiness borrows the completion-state polling idea, but
dependency wiring remains an Orchestrator responsibility:

- recording constructs both fanin and fanout CSR in the immutable Graph;
- materialization builds each sub-task's runnable state from the Graph,
  moving each Tensor's buffer onto this invocation's argument or onto the graph
  heap this execution was given;
- on A2/A3, the Graph's S owner admits each prepared non-root by checking its
  dependencies. If any are pending, it registers the task on one producer selected from its
  saved fanin CSR, scanning the row from its tail so the bet lands on the
  producer likeliest to complete last. A row holds the consumer's deduplicated
  operand order, so the tail is exactly the deepest producer only on an
  early-dispatch candidate's row, which recording sorts by producer index;
  elsewhere the direction is a heuristic;
- a sub-task's completion truth is its execution's own `task_states` byte,
  the same shape the task header gives a GLOBAL task, so such tasks need neither
  a task-table slot nor a byte in the shared-memory array;
- producer completion closes and drains only its current wake-list rather than
  traversing the saved fanout CSR;
- a woken consumer with a single producer enters its shape queue directly; any
  other rescans its saved fanin CSR from its wake-scan cursor and either enters
  that queue or registers on the deepest incomplete producer. Completion is
  monotonic, so rows above the cursor stay complete and are never re-walked;
- `WAKE_LIST_SENTINEL` closes the completion/registration race: a failed
  registration observes completion and immediately rescans.

Early dispatch enters a body from two directions, and each is decided by a
different party:

- **Into the body.** The outer shell qualifies at submit, by the top-level rule
  minus the terms that describe dispatching to cores: a shell carries no
  predicate, has no resource shape and occupies no core, so its producers alone
  decide it. A qualified shell that its producers release early does not stage
  itself — it has nothing of its own to place — but stages the body's roots,
  each an ordinary AICore task. They ring on the ordinary route, when the
  shell's producers complete and `push_ready_routed` calls `signal_graph_external_ready`
  inline to open the external gate.
- **Across Graphs.** `GraphTaskArgs::set_prestage_roots(true)` opts an invocation
  into A3 root preparation from its unique predecessor Graph. The S intake owner
  registers the fully admitted successor. A terminal early-dispatch candidate in the predecessor
  signals its publication frontier; the later registration/frontier RMW observes
  the earlier event and sets a coalesced successor notification. P never scans
  prior resources in this callback. The successor S keeps a run-owned pending
  list, checks one Graph per intake pass and retries blocked placement without
  requiring another completion event. Before queueing roots, all earlier unfinished Graph bodies
  must be fully admitted. M publication alone does not establish dependency
  registration or permit staging. Every kernel in the direct predecessor Graph must
  have placed all its blocks or completed, even when it uses a different core type
  from the successor roots. In other earlier Graphs and ordinary outer tasks, the
  placement check covers work using a core type demanded by those roots. Other
  direct outer producers must be completed. The proof stops at the first
  blocking placement. External-ready completion still routes roots and rings
  staged doorbells immediately, even before S services a notification. Multiple
  Graph predecessors or a second successor retain ordinary scheduling without
  entering the pending list. Each run owns its handoff state. Host marks a
  predecessor for whole-body placement tracking only when a successor requests preparation.
  The hint does not complete a task or release a doorbell;
  external readiness remains the only computation gate. A5 ignores this hint.
- **A root's own verdict.** Materialization, not recording, decides it, and the
  decision is three terms rather than the recorded conjunction: the shell must
  be a candidate or explicitly permit cross-Graph preparation; and the root must
  be neither `DUMMY` (no dispatchable shape to index
  a per-shape early-dispatch queue with) nor predicated (an early release
  returns before the predicate test). Deciding it at materialization is what
  keeps the flag off a slot a reader can already see.

Which early-dispatch queue a released candidate enters is chosen by the task's
own `sync_start` attribute, never by its cohort: a `sync_start` candidate needs
an all-or-nothing stage and parks in the single shape-agnostic queue, every
other candidate in its per-shape one. A sub-task reaches that fork by the
same path a top-level one does.

### What a `sync_start` cohort is scoped to

A cohort is **one task's blocks**, never a set of tasks. Everything the
rendezvous reads — `staged_core_mask`, `running_slot_count` and
`early_dispatch_state` — lives in that one task's `TaskPayload`, so
`try_launch_sync_start_cohort` decides a launch from that task alone. A body
root and a top-level task therefore never rendezvous with each other, and two
`sync_start` roots in the same body do not either. This holds however the
members were staged: the scope is the task, not the submission site.

What changes for a root inside a body is only **which event supplies each half**
of the rendezvous. Both halves must still hold before any doorbell rings, and
both mean the same thing they do at top level:

- *every gated core occupies a running slot*. For a top-level candidate Tier 0
  stages the cohort once its producer has published. For a body root Tier 0
  stages it once `stage_graph_roots_early` has enqueued it, which happens on the
  shell's early release rather than on any publish of its own.
- *the producer released*, i.e. `early_dispatch_state == DISPATCHED`. At top
  level that is the producer completing. For a body root it is the shell's
  producers completing, which lets `signal_graph_external_ready` open the external gate
  and `graph_route_ready_roots` route the root — both inline on the completion
  path, in the same `push_ready_routed` call that handles a top-level release.

A root has no producer inside the body, so the second half is the shell's
dependency rather than its own — which is the same dependency the shell stands
for. The all-or-nothing contract is unchanged; only its trigger moved.

The one thing two cohorts do share is the **global drain**, and it is a mutual
exclusion rather than a rendezvous: `sync_start_pending` admits one
capacity-short cohort at a time, whether it came from a body or from the top
level. A cohort that loses that race is cancelled back to the ordinary ready
path, not merged into the winner.

A body root that needs the whole device is legal and does not deadlock against
its siblings, for three independent reasons. Early staging runs only on an idle
pass with every ready queue drained, so it never takes cores from ready work.
Gated staging counts pending slots as available (`include_pending`), so a cohort
can stage behind running tasks instead of waiting for them to retire. And
sibling roots carry no waits-for edge between them — they are all gated on the
same external event — so no cycle exists for them to close. The worst outcome is
a lost pre-stage: a cohort that cannot be placed is cancelled and takes the
ordinary `ready_sync_queues` path, where the ready drain serves it.

The runtime wake-list registration is a transient polling subscription, not
dependency discovery or Graph rewiring. Fanout CSR remains in the Graph
as part of the complete recorded topology and for DFX, but readiness does not
walk it.

```text
outer GRAPH
  -> activate root_indices[]
  -> producer completion drains its current wake-list
  -> each waiter polls saved fanin completion state
  -> ready waiter enters its ordinary shape queue
     or registers on another incomplete producer
  -> final internal completion completes the outer GRAPH
```

Sub-tasks count as zero tasks of the run itself. The last one to complete
finishes the one outer Graph task, publishes that task's `task_states` byte, wakes
external consumers, and contributes one to the host-visible completion count.

Localization or materialization failure is fail-fast: the Scheduler latches an
error instead of leaving an already-submitted outer Graph unable to complete.

## Current unsupported cases

Each condition below is detected before an outer shell is accepted. All of them
latch a fatal and name themselves in one log line; none falls back to submitting
the body as ordinary tasks. A Graph that cannot be opened is a failure, not a
slower path:

- a Graph boundary carrying more than `GRAPH_MAX_TENSOR_ARGS`
  (128) Tensors or `GRAPH_MAX_SCALAR_ARGS` (64) scalars;
- nested Graph submission;
- variable ChipTensor shape, stride, dtype, size, direction, or contiguity;
- a boundary whose alias partition changed, or whose members moved relative to
  each other within a partition;
- a boundary naming an empty buffer, or naming one address at two buffer sizes;
- runtime-allocated boundary outputs;
- more than `MAX_RECORDED_GRAPHS_PER_RUN` (16) distinct Graph keys, including
  unpublished recordings; a published key retained in flight counts once;
- insufficient task-window capacity or insufficient heap for an immediate reservation;
- a boundary drawing more than the argument pools hold, or a Graph owning
  more than `INT32_MAX` heap bytes;
- a submission against a key whose recording failed.

The first six latch `SIMPLER_ERROR_INVALID_ARGS`, the next three
`SIMPLER_ERROR_SUBMIT_CAPACITY_EXCEEDED`, and the last
`SIMPLER_ERROR_EXPLICIT_ORCH_FATAL` — the recording thread latched its own
failure where it happened, and this line connects it to the submission it takes
down.

A deferred shell can obtain a task ID before the host checks its heap capacity.
If a reservation exceeds the remaining virtual heap, `graph_commit` latches
`SIMPLER_ERROR_SUBMIT_CAPACITY_EXCEEDED`. Both immediate and deferred checks
log the Graph key and `heap=<aligned bytes required>/<bytes available>`.

The following constructs are discovered only while a thread records the
first Graph. Because its outer shell is already in the task/dependency
sequence, they assert in debug builds and fail the orchestration in release
builds:

- an explicit dependency naming a task outside the Graph;
- a ChipTensor that reached the body without coming through the boundary,
  including a dispatch predicate's operand tensor;
- a dispatch predicate whose operand is the predicated sub-task's own output;
- a dispatch predicate whose index vector leaves the operand tensor's extent;
- runtime allocation inside the Graph body;
- more than 1024 sub-tasks;
- insufficient heap capacity while deferred shells are finalized.

An AICPU execution-pool or materialization failure happens after the outer
Graph has already been submitted. It therefore latches a Scheduler fatal error
instead of falling back; leaving the outer task pending would otherwise wedge
completion.

Explicit dependencies between recorded sub-tasks are preserved when they
are otherwise supported; ordinary ChipTensor dependencies are always preserved.

## DFX

With L2 swimlane level 4:

- `Graph Execution` spans an outer Graph execution;
- the A2/A3 materializer M lane shows `graph_prepare` slices separately from
  the S threads' normal dispatch;
- existing Scheduler and Worker lanes show the expanded internal tasks.

The scene coverage under `tests/st/{a2a3,a5}/host_build_graph/graph_execution`
includes AIV fanin/fanout DAGs, architecture-native AIC/AIV decoder-style DAGs,
and three-slot multi-block MIX/SPMD Graphs. Every scene invokes the same fixed
Graph three times: one recording execution followed by two outer-Graph
submissions. The full-model example at
`examples/a2a3/host_build_graph/qwen3_14b_decode` records one Qwen3-14B decoder
layer and replays its Graph for the remaining 39 layers.
`tests/st/{a2a3,a5}/host_build_graph/graph_predicated_dispatch` covers dispatch
predicates on both operand sources, giving each invocation its own gate buffer
and gate scalar so a replay that reused the recorded operand address would read
the recording invocation's gates.
