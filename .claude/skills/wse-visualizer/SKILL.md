---
name: wse-visualizer
description: Build a standalone interactive HTML report of a Simpler WSE layer from deployment source and matching wsesim captures. Use for WSE operator dependencies, tensor flow, per-Device task graphs, physical Core placement, cross-Core transfers or reproducing L1_SWA-PR3778.html. For hardware-independent tensor math use compute-graph.
---

# WSE visualizer

Explain three questions separately. Which tensors cross an operator boundary?
Which tasks must finish before another can run? Which physical Cores provide each slice?

For the complete, runnable **L1_SWA-PR3778** example, follow
[the capture and replay recipe](references/l1-swa.md). It includes an offline
renderer and acceptance values. It needs no previously generated report.

## Establish provenance

- Record the exact Simpler commit, layer, runner, parametrized case, input variant,
  history, placement and profile. Resolve a PR to a commit before analyzing files.
  Use a separate checkout if the target differs from the skill checkout.
- Trace the layer selector, test, runner, tensor contract, program, orchestration,
  operator bindings and kernels at that revision. Follow imported stages and
  persistent inputs back to their producers. A helper function may enqueue zero
  or several tasks. A layer number may select another layer's runner.
- Reuse a matching capture or run the original case with chip swimlane enabled.
  Keep each case, dispatch, rank, replay and predecessor separate. Check the
  actual test result and original numerical checks before claiming a pass.
  Label a source-only diagram or family reference explicitly. Leave missing
  measurements unknown. Never present another layer's counts as observed.

## Build the three views

1. **Tensor flow.** Trace each read back through argument bindings to the last
   writer. Record producer, consumer, tensor name, shape, dtype, valid range,
   state version, and local alias or remote access. Draw independent branches,
   joins, residuals, cache updates and reused inputs. Distinguish Host inputs,
   upstream resident tensors and intra-operator reductions.
2. **Task dependencies.** Key each launch by run, rank, dispatch and task ID.
   Retain repeated kernel IDs and Device-only tasks. Resolve every direct
   `pred → succ` from that dispatch's `deps.json`. Show a transitive reduction
   for reading and the full direct-edge matrix for inspection. Preserve
   reachability and distinguish explicit orchestration, Tensor-derived edges,
   historical Core-reuse edges and physical placement. For single-Device
   DSv4.1 captures, verify the direct waits against Calendar records.
   Do not add a `core_tail_` edge from
   shared Core ownership or submission order. A Block/Core overlap is a
   placement fact and does not by itself establish a Task dependency. A task
   wait alone cannot establish a tensor transfer.
3. **Placement and movement.** Join `KERNEL_BEGIN` to each task by block index.
   Check the dispatch identity, full group membership and directory rank before
   using a trace. Match each SRAM Device ID to the run's ordered Device list.
   Verify one Core and all distinct expected PEs for each Block. Preserve Block
   order, including permutations. Trace both bindings for each receiver role.
   Count each valid read once per receiver, including replicas and scales.
   Classify source/destination pairs as same Core, other Core on the same Device,
   or another Device. Separate pure synchronization participants. Identify which
   transfers the estimate excludes and label all inferred payloads as logical bytes.

For a new case, use [capture.py](scripts/capture.py) for runs matching its
single-dispatch schema. `read_run(Path(case_dir))` returns evidence and per-rank
task records, ordered owners, direct edges and reduced edges. Adapt a **scratch
copy** of [the layer adapter](scripts/l1_swa.py) and [HTML template](assets/report.html)
outside the skill. Rebuild the node registry, flow, receiver equations, layout,
links, legends and evidence checks for the target. Keep task IDs as keys when
kernel IDs repeat. The L1 adapter assumes one launch per kernel per rank and
the default L1 layout. Re-derive these assumptions before changing revisions.

## Task placement in the tensor flow

Keep the existing detail view as the default. In the tensor-flow sidebar add
“Task details” and “Task placement”. Select tasks directly on the graph.
Keep the selected tab when changing nodes. Branches have no serial step order.
Leave the dependency diagram, matrix and transfer explorer independent.

- For every task node show all participating Devices together, including empty
  grids for absent ranks. Label logical rank and physical Device separately.
  External predecessor resources have no local deployment. Show their details only.
- Use the selected node's matching task IDs in each dispatch. The bundled L1
  template can select by kernel because its adapter checks uniqueness. When a
  kernel repeats, bind each node to explicit task instances and filter the grid
  by those IDs. Check coverage against the captured tasks, including transfers.
- Invert ordered Block owners into a list per physical Core. Count Tasks,
  Blocks and unique (Device, Core) pairs separately. Toggle Core and Block
  labels. Hover or focus to preview, click to pin all assignments on a Core.
  Retain the user's Device and Core across redraws. If it is inactive, show
  a participating Core temporarily and restore the pin when it participates again.
  Report PE counts only for verified participants.
- Show recorded transfers for compute kernels too. Mark their receiver and
  provider roles alongside computation. Keep other active Cores as compute.
- Classify communication roles using the selected task's full receiver and
  provider sets. Preserve overlapping roles. Label synchronization-only Cores
  only when proven by the implementation. With partial evidence use a neutral
  participant label. Keep the original transfer byte accounting separate.

## Render and verify

- Write one self-contained HTML in the requested language and destination.
  Inline CSS, data, SVG and JavaScript. Keep source links pinned to the commit.
  Exclude local usernames, absolute paths, raw memory and fixture contents.
  Treat capture values as data. Escape embedded JSON and use text nodes for labels.
- Show run, submit, wait, dispatch, task, block and check totals with their evidence.
  Provide Device selection, clickable task details, tensor and dependency diagrams,
  a complete matrix, transfer totals, receiver selection, physical Core grids
  and a source-by-destination byte matrix.
- Compare counts per rank against the run summary and graph checks. For every
  boundary, independently reconcile the three locality buckets, matrix sum and
  total bytes received. Check the first and last receiver and a nontrivial remap.
  Count receiver roles separately from unique Cores and scheduled Blocks.
- Open the file offline. Exercise every Device, graph mode, node and transfer.
  Compare both grid label modes with the ordered owners for every task.
  Check switching branches, pinned Core details and return to the default tab.
  Verify selected sources and destination against the capture. Inspect wide and
  narrow layouts, browser errors, missing links and overflow. Deliver the HTML
  path, exact revision, evidence scope and any remaining unknowns. Keep captures,
  generated reports and browser artifacts out of the repository.
