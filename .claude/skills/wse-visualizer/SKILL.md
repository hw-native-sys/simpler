---
name: wse-visualizer
description: Build a standalone interactive HTML report of a Simpler WSE layer from deployment source and matching wsesim captures. Use for WSE operator dependencies, tensor flow, per-Device task graphs, physical Core placement, Block roles, in-kernel communication, calendar swimlanes, task wait origins, PE counter retries, cross-Core transfers or reproducing L1_SWA-PR3778.html. For hardware-independent tensor math use compute-graph.
---

# WSE visualizer

Explain three questions separately. Which tensors cross an operator boundary?
Which tasks must finish before another can run? Which physical Cores provide each slice?

Default to **one offline report per dispatch**. Follow the
[renderer and annotation contract](references/task-lanes.md). Run
[scripts/task_lanes.py](scripts/task_lanes.py) on the capture first, then
derive a separate spec from the matching source and render again. Keep
case-specific extraction scripts and specs beside the output. Reuse them
only after checking the revision, placement, inputs and launch order.

1. Lead with tensor flow. On a Task click distinguish declared calls,
   verified tensor handoffs, Core reuse and automatic dependency sources.
   Show the real direct waits even when another path exists.
2. Keep planned and measured Core lanes in a second section. Explain D
   (logical Device), T (Task), K (kernel), B (Block), C (physical Core)
   and PE. Key launches by Device and Task, then Block. Resolve placement
   before describing a Core. For each distinct role follow reads, compute,
   synchronization and outputs through deployment and Kernel branches.
   Populate block evidence. Label unknowns. Check at least a receiving and
   a non-receiving Block where applicable. Include concise diagnostics.
3. Link transfers to physical receiver and source grids. Distinguish
   traffic across tasks from communication within a task.
4. Finish with simulation and source evidence. Deliver links to the
   HTML and trace with the exact evidence level and remaining gaps.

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
   reachability and distinguish ordering, Core reuse and data dependencies.
   A task wait alone cannot establish a tensor transfer.
3. **Placement and movement.** Join `KERNEL_BEGIN` to each task by block index.
   Check the dispatch identity, full group membership and directory rank before
   using a trace. Match each SRAM Device ID to the run's ordered Device list.
   Verify one Core and all distinct expected PEs for each Block. Preserve Block
   order, including permutations. Trace both bindings for each receiver role.
   Count each valid read once per receiver, including replicas and scales.
   Classify source/destination pairs as same Core, other Core on the same Device,
   or another Device. Separate pure synchronization participants. Identify which
   transfers the estimate excludes and label all inferred payloads as logical bytes.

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
  Verify selected sources and destination against the capture. Inspect wide and
  narrow layouts, browser errors, missing links and overflow. Deliver the HTML
  path, exact revision, evidence scope and any remaining unknowns. Keep captures,
  generated reports and browser artifacts out of the repository.
