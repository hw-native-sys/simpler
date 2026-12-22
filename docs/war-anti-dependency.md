# WAR (Write-After-Read) Anti-Dependencies

**Decision record for issue #1306.**

When a pure `INPUT` reader of a buffer is followed by a later task that
overwrites that same buffer, the runtime does **not** guarantee a
write-after-read (WAR) ordering on its own. This is a deliberate performance
trade-off, not a bug. Express the ordering explicitly — the recommended way is
a manual `add_dep`, not promoting the reader to `INOUT`.

## The scenario

```text
R : reads  X   (add_input(X))        ── task R
W : writes X   (add_inout(X) / add_output(X))  ── task W, submitted later
```

`W` overwrites `X` while `R` may still be reading it. Correctness requires
`W` to wait for `R` (WAR / anti-dependency). The automatic dependency
generator does not create this edge for a pure `INPUT` reader.

## Why the runtime does not track this automatically

Automatic dependency inference in
[`dep_compute.h`](../src/a5/runtime/tensormap_and_ringbuffer/runtime/dep_compute.h)
uses TensorMap to find overlapping producers. Several writers can remain
visible for the same region, so lookup cost depends on the bucket chain.

- **RAW** (read-after-write) — an `INPUT` waits for all overlapping writers,
  even when its descriptor carries a parallel group.
- **WAW** (write-after-write) — an ordinary `INOUT` waits for overlapping
  writers and replaces fully covered entries. A
  [grouped INOUT](orchestrator.md#parallel-inout-writes-in-auto-scope)
  skips the modifier dependency on writers in the same nonzero group and
  retains prior entries for later readers.

Tracking **WAR** for pure readers is fundamentally different: a writer would
have to find *every reader that is still in flight*, which means keeping a
reader set per buffer and walking it on every write. Recording each pure read
as its own tensormap entry and walking the whole same-buffer chain on every
write is an `O(chain)` cost paid on the orchestration hot path — for an edge
that most workloads never need, because their reads are already ordered ahead
of the overwrite by the RAW/WAW chain that produced the new data.

The orchestrator contract states this directly:
[`docs/orchestrator.md` §7 "Semantics"](orchestrator.md#semantics) — *"WAR is
not tracked directly … Simultaneous read and write races are a user bug, not a
scheduler concern."* This document is the how-to for the cases where you own
that WAR ordering.

## Expressing the WAR edge — two options

### Option A — promote the reader to `INOUT`

In AUTO scope with TensorMap tracking enabled, register the reader as an
ordinary `INOUT` (group 0). It waits for all overlapping writers and becomes
a producer that a later overlapping `INOUT` must wait for.

If `X` carries a nonzero group, changing only the argument tag can drop
the dependency on earlier writers in that group and leave a later writer
in the same group free to overwrite `X` during the read. Clear the group
on the reader's descriptor and keep it alive through submission.

```cpp
auto ordered = X.with_parallel_group(0);
CoreTaskArgs reader;
reader.add_inout(ordered);
rt_submit_aic_task(FUNC_READ_X, reader);
```

If the later writer uses `add_output(X)` on an existing tensor
(`OUTPUT_EXISTING`), use Option B because it skips the modifier lookup.

**Cost — unnecessary read serialization.** Promoting several readers of the
same region to group 0 `INOUT` serializes them. Each reader becomes a
TensorMap writer, so the next reader takes a WAW edge on it.

### Option B — manual `add_dep` (recommended)

Capture the reader's task id and make the later writer depend on it
explicitly. This creates exactly the WAR edge and nothing else — the reads
stay pure `INPUT` and run concurrently.

```cpp
// Reader: keep it a pure INPUT.
CoreTaskArgs r_args;
r_args.add_input(ext_X);
r_args.add_inout(ext_Y);
TaskOutputTensors r = rt_submit_aic_task(FUNC_READ_X, r_args);

// Later writer: depend on the reader so the overwrite waits for the read.
// add_dep() lives on the convenience wrapper CoreTaskArgsWithDeps<N>.
CoreTaskArgsWithDeps<> w_args;
w_args.add_inout(ext_X);
w_args.add_dep(r.task_id());          // <-- the WAR edge R -> W
rt_submit_aic_task(FUNC_WRITE_X, w_args);
```

`add_dep` is the convenience layer over the primitive
`CoreTaskArgs::set_dependencies(ptr, count)`; both are documented in
[`arg_with_deps.h`](../src/a5/runtime/tensormap_and_ringbuffer/orchestration/arg_with_deps.h).
Multiple readers each contribute one `add_dep(reader.task_id())` on the writer
and still run in parallel with each other — only the writer waits.

At L3 and above, the Python API offers the same two dependency names as L2
with opaque host task handles. This WAR edge is ordering-only, so it uses
`add_dep_wait` rather than the retaining `add_dep`:

```python
reader = orch.submit_next_level(reader_handle, reader_args, cfg, worker=rank)
writer_args.add_dep_wait(reader)
orch.submit_next_level(writer_handle, writer_args, cfg, worker=rank)
```

The handle is valid only in the run that returned it. Host `TaskArgs` stores an
unbounded dynamic list, so there is no `CoreTaskArgsWithDeps<N>`-style fixed
capacity.

**`add_dep` is a task-to-task edge only — it is invisible to the host-side
`set_tensor_data`.** `set_tensor_data(X)` is a host write, not a task in the
graph, so a "writer depends on reader" edge places no constraint on it. Left to
itself, it looks up all overlapping producers of `X` in TensorMap and waits
for each producer and its retained consumers
(`wait_for_tensor_ready` with `wait_for_consumers=true`, see
[`runtime_core.cpp`](../src/a5/runtime/tensormap_and_ringbuffer/runtime/runtime_core.cpp)).
`add_dep` writes no TensorMap entry for `X`, so `set_tensor_data` cannot
discover a reader wired only through `add_dep`. A host-side write that must
wait for such a reader names it in `set_tensor_data`'s `deps` argument.
The accessor waits for every declared task and its retained consumers.
Reuse the task id already captured for `add_dep` — see
[`SCALAR_DATA_ACCESS.md`](../src/a5/runtime/tensormap_and_ringbuffer/docs/SCALAR_DATA_ACCESS.md)
§3.3. Ordering-only (`DEP_WAIT`) consumers must be named directly: their
producer releases the fanout reference at wiring, before the reader completes.

That guard is a `tensormap_and_ringbuffer` property. `host_build_graph` has no
host-side WAR guard to be visible to: its orchestration runs to completion before
the device starts, and `set_tensor_data` rejects any tensor with a producer
outright (see
[`SCALAR_DATA_ACCESS.md`](../src/a5/runtime/host_build_graph/docs/SCALAR_DATA_ACCESS.md)).

## Recommendation

Prefer **Option B (`add_dep`)**. It is precise (one edge, no side effects on
the tensormap), and it preserves read parallelism. Use **Option A (group 0 `INOUT`)**
only when the tensor is semantically read-modify-write anyway, or when the
reader must also be visible to every accessor in the graph without threading
its id through each `set_tensor_data` call (see the `set_tensor_data` note in
[`orchestration_api.h`](../src/a5/runtime/tensormap_and_ringbuffer/orchestration/orchestration_api.h)).

| Concern | Option A: group 0 `INOUT` | Option B: `add_dep` |
| ------- | ------------------------- | ------------------- |
| Creates the WAR edge | For a later tracked `INOUT` | ✓ |
| Keeps readers concurrent | ✗ (readers serialize as WAW) | ✓ |
| Visible to host `set_tensor_data` | ✓ | ✓ when the id is passed in `deps` |
| Extra tensormap entry per read | ✓ | ✗ |
| Effort | change the tag and clear any group | capture id + one `add_dep` |

## See also

- [`docs/orchestrator.md` §7](orchestrator.md#semantics) — TensorMap RAW/WAW/WAR
  semantics.
- [`docs/manual-scope.md`](manual-scope.md) — manual scopes, where automatic
  dep tracking is off and `add_dep` is the primary ordering tool.
