# Perfetto semantic acceptance

Read this when exporting or merging simulator swimlanes. Run these checks on the final operator trace and retain the concise results in the work directory/report. Numerical, playback and Perfetto acceptance are separate claims.

Group IDs are local to a physical Device. Join evidence by Device, local Group ID, dispatch/run identity, binding generation and round; the same numeric ID on two Devices never denotes one barrier. Read current native `wse_barriers.*.jsonl` dispatch records, including their headers, footers and real kernel boundaries. Startup waits remain distinct from Block/Group waits inside a kernel. For unavoidable inter-Device communication phases, retain real Host completion boundaries and map each measured publication/consumption invocation to its logical source entry. Do not present a Device-local release as cross-Device readiness.

## Ordinary traces need no full-memory capture

Build the kernel/execution views from complete native scheduling, DMA and sync records of the ordinary run. DynamoRIO and application-access replay are optional and require an explicit request. Report native trace completeness independently from per-access capture/replay; for ordinary runs the latter is not requested. Use the real native run/dispatch identity when there is no memory capture ID, and never relabel ordinary events as instrumented evidence.

## Map every event and its metadata consistently

- Remap `pid` on **all** events that carry it, including process/thread metadata, kernels, DMA, scheduler events, group waits and both flow endpoints. Remapping must not be conditional on a flow `id`: kernels and metadata commonly have no such field.
- Every used PID has exactly one consistent `process_name`; every used TID has a named thread belonging to that same PID. Check `(event.pid, event.tid)` against `thread_name` metadata for **every** thread-bearing event, including flows. Unique TIDs and paired flows alone do not catch wrong PID ownership.
- Preserve one explicit `(instance, physical device_id, local Core, PE or DMA role, display layer)` mapping for each lane. Reticle names must agree with observed endpoints. Different devices must not overwrite one another's process metadata. L1/L2 display layers are different views of the same execution, not additional physical reticles.
- Check every flow endpoint resolves to the correct named physical lane. Group wait intervals use the enclosing original kernel's physical PE execution lane and lie inside that kernel interval; DMA submit/engine endpoints refer to the actual issuer Core/PE and its DMA engine.
- Preserve original timestamps/durations, source identities and flow pairing while correcting namespace or labels. Verify a display-only correction against the pre-correction records; do not silently change computation or introduce execution events.

## Inspect meaning as well as structure

Retain full semantic kernel names, for example `project_window_q` and `project_window_kv`, plus original entry, source/native child, invocation and physical endpoint details. Generic `kernel_entry`, `T0` or internal `q`/`kv` abbreviations alone do not identify the computation. Task IDs can repeat in different ChipCallables.

Check all participating endpoint mappings structurally. Also inspect representative PE lanes across every participating reticle: their kernel, group waits, DMA endpoints and synchronization flows must tell a consistent story. When a graphical Perfetto/browser view is unavailable, state the exact structural and DOM checks performed; do not claim visual inspection. A native-player DOM test proves that player's tested controls, not the root Perfetto process/lane assignment.

Report numerical acceptance, capture completeness, replay-control acceptance, Perfetto semantic checks, and graphical inspection separately. Do not summarize an unchecked category as “all swimlanes passed.”

## Explain configured and active reticles

Record configured `device_ids`, placement formulas and observed active Core/PE counts separately. Show every configured reticle in the deployment overview, including idle Cores. In the run guide, explain configured reticles with no tasks that therefore have no captured kernel intervals or visible execution tracks. Do not fabricate kernel/synchronization spans to make an idle reticle appear active, or change placement merely to populate a graph.

The previous consecutive WO mapping `device=owner//30, core=owner%30` used three reticles and left device 3 idle. That historical observation is not acceptance of the balanced four-reticle target. Its replacement distributes logical ranks across four devices, for example `device=device_ids[r%4], core=r//4`: 16 compute/allreduce and 20 gather owners per reticle, 80 used Cores overall. Verify actual events, source/destination owners and ordered group endpoints on all four devices; do not infer this coverage from a renamed process or a drawn fourth panel. Other operators and composed layers require their own declared placement and any justified affinity constraints.

## Preserve the source concurrency graph

Active-owner totals and balanced placement do not prove concurrency. Compare source dependencies with actual grouped submissions, completion waits and kernel/group records. Originally independent reticles must not be split into sequential invocations solely to fit eight system IDs. For C1 FA, all four reticles'20 active Cores/80 PEs each must belong to one grouped attention invocation: reject a device0/1-only batch that must complete before a device2/3-only batch. Validate the merged ordered groups and their round counts alongside tensor ownership and the original five-Core reductions.

Inspect actual active-compute intervals across reticles and identify which delays are required by producers. Guard-only entries are not compute participation. An OS launch skew alone does not establish a dependency violation; an explicit Host completion edge between ready subsets does. Report measured overlap/skew separately from source-graph fidelity and hardware performance. Do not shift timestamps, join independent captures or accept numerical PASS as proof of faithful parallel deployment.

## Separate kernel and execution JSON views

For this workspace deliver `kernel.perfetto.json` and `execution.perfetto.json` in each operator directory. These are the two files for the one swimlane report category; keep deployment/replay/run HTML as the other three categories. They are Chrome trace JSON suitable for direct Perfetto import. Do not merge operators or add an unrequested native-format trace.

- Kernel view contains only actual `wse.kernel` entry intervals plus naming/sorting metadata. Entry begin/end includes waits inside that entry; do not call it pure arithmetic time or invent stage timings inside it.
- Execution view contains observed scheduling, DMA submit/begin/complete, Block/calendar/system-group synchronization and paired flows. Omit the scheduler’s duplicate `Kernel running` complete spans. Preserve all other observations. Do not move synchronization out of the entry in the implementation merely to split the display.
- Use the same original monotonic origin and unmodified timestamps/durations in both views. Maintain stable physical lane IDs across views; check group intervals against their enclosing original kernel on that PE across the files. Retain original request/group IDs, ordered members and flow endpoints. Different operators remain isolated.
- Standard Chrome JSON groups process/thread tracks only. Use one named process per reticle, ordered named Core/PE threads, and Core-shared DMA engine threads. It cannot encode true System → Reticle → Core → PE collapsible nesting. Explain this format limit in the Chinese README; never add unsupported parent fields and claim they create hierarchy. Configured idle lanes may be declared in metadata and hidden by the UI; do not fabricate activity to make them visible.
- Keep semantic kernel names verified against compiled source/registration, not just q/kv/T0. Preserve original display names in provenance when relabeling. Describe whether fewer names reflect original entry boundaries rather than fewer executions.

The stdlib helper `scripts/split_perfetto.py SOURCE DESTINATION --operator NAME` converts a complete observed trace with named physical lanes and a measured `CLOCK_MONOTONIC` origin. Optional `--entry-name STAGE=ENTRY` records a source-verified semantic name. It never reruns computation. Keep its source trace and diagnostics in the work directory. Use custom adapters where native metadata differs, preserving the same contract.

Acceptance must compare every retained event to the complete source, allowing only documented lane/name/provenance changes; require complete disjoint partitioning except excluded duplicate scheduler spans. Check original origin, timestamp, duration and all existing arguments, named physical ownership and every flow pair. Keep replay players’ compact native traces unchanged so their event indices remain valid. State whether checks were structural or actual UI import; do not claim UI testing when the user imports the JSON themselves.

Verify local Block waits against raw records rather than assuming the native exporter rendered them. Calendar `block_join` events describe task completion and are not in-entry `BlockGroup.sync()` waits. If the exporter omits their intervals, pair actual `BLOCK_SYNC_ARRIVE`/`BLOCK_SYNC_RELEASE` by task, block, Core, PE and round; append measured complete spans on the same physical PE with original sequence numbers and bounds. Prove complete raw-pair coverage, all selected PEs arriving before release, and containment in the original kernel. Preserve existing event IDs/times/arguments, rebuild the split source partition, and refresh report hashes. Do not rewrite native replay traces merely to add these independent execution-view spans.

## Acceptance of authorized merged-PE groups

When compatible PE lanes were combined to fit eight native system IDs, show the actual merged membership and every selected physical PE, including a PE with no useful tail work. Validate that all members arrive before release in every epoch, every member reaches the same round sequence, waits remain within their original kernel entry, and source buffers are reused only after all consumers acknowledge. Compare original logical Core rank/PE and reduction order independently from the flattened native rank. Record the stronger barrier scope and tested tail/zero/reuse cases in run/deployment reports. Do not keep reporting the old independent-lane round counts as if no synchronization change occurred. No additional hardware group IDs or fabricated events are permitted.
