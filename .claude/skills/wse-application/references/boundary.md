# Signatures, deployment and resource reclamation

## Check all three interfaces

These details describe Simpler `07f936505` with `wsesim` and `host_build_graph`. Check the target branch's public signatures and actual Kernels. See `python/simpler/wse/_arena.py` for pools, `simpler_setup/kernel_compiler.py` for compilation and `src/wse/runtime/host_build_graph/common/orchestration_api.h` for graph construction. Cases under `tests/st/wse/host_build_graph/` provide layouts, variants and numerical references.

| Boundary | What to check |
| -------- | ------------- |
| Entry | Match `build_hbg_callable` external signature, Host TaskArgs and Entry decoding slot by slot. WSE Chip limits are 1024 Tensors including pools and 512 Scalars. |
| Each Kernel | Match `CoreCallable.build`, per-Block CoreTaskArgs and Kernel decoding. At most 32 Tensors, 16 Scalars and 32 total inline arguments. Check dtype, layout, alignment, access ranges, threading and completion. |
| Binding | Within a ChipCallable, `0 <= func_id < 2048`. Submit by registered ID. Worker.register returns a separate handle. |

Use `D.IN → T.INPUT → add_input` for inputs, `D.OUT → T.OUTPUT_EXISTING → add_output` for existing write-only destinations and `D.INOUT → T.INOUT → add_inout` for read/write operands. D and T stand for `simpler.task_interface.ArgDirection` and `TensorArgType`, respectively. Place all Tensors before the `D.SCALAR` arguments. Pass the agreed bit patterns to Python's `args.add_scalar` and encode floating-point values per the ABI. At Entry, `a.tensor(i).ref()` and `a.scalar<uint32_t>(j)` use separate zero-based indices. In the Kernel's `int64_t *args`, Scalars immediately follow the Tensor descriptor pointers. Entry receives references as inputs. Never infer write permission from `a.tag(i)`.

For two weight branches with three shards sharing one input per Core, order `x[0:3], left[0:3], right[0:3], y, ws[0:3]`. With a pool per shard Core, 13 external Tensors become 16 native. Call `rt_wse_bind_sram(13)`. Use `x[r]` and the corresponding weights at rank r. Authorize the receiver and supply any required pools. For unequal counts use prefix sums of actual branch lengths. Across devices encode only authorized local slots.

**Check order.** Generate Python argument order and C++ slot constants from shared fields or compare names, first slots, counts, directions and ranks. Swapping same-Core IN slots 3 and 6 of identical shape and dtype passes count, direction and window checks. With `left[0]=2` and `right[0]=7`, `left + 3*right` gives 23 or 13 if swapped. Probe asymmetrically or observe branches separately.

- Expose required inputs, weights, final or observed outputs, cross-graph Cache, page tables, deployment and dynamic values. Count writable state and explicit Workspace in the external signature by actual direction. Count injected pools separately. Only contiguous read-only constants sharing Core, lifetime and permissions may share a root. For FP32[128], `root.slice(0, 0, 64)` and `root.slice(0, 64, 128)` split at 256 B. Bind distinct Cores, independent borrows and writable state separately. Report capacity gaps without fake types, raw addresses or private argument tables.
- Build only reachable static variants. Include all legal dynamic branches and reject unknown options in Entry before submission. Never switch by global layer number. Merge IDs only for identical signatures, binaries and execution requirements. Assign new IDs to distinct implementations and update leaf constants. Check omissions, collisions and directions.
- Separate compilation, registration and data lifetimes. Key caches by platform, sources, headers, configuration, signatures and mappings. Recompile changed Entry wiring. For Kernel or binding changes, recheck references, reassemble and register again. Reuse handles for new inputs or valid lengths within one Worker and deployment contract. Rebuild each Run's graph. For new Cores or budgets check static constraints and pool selectors, redeploy as needed and retire each old handle or allocation after last use.
- Without a pool use `ChipCallable.build(signature=signature, func_name=name, binary=entry_binary, children=children, platform="wsesim")`. The [example](example.md) also shows the internal pool helper, which sets the platform. Register the chosen C export. An optional `extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &)` and its `expected_arg_count` cannot replace Entry checks.

## Track resource ownership

- Deploy shards in rank order. Record `(worker, allocation generation, device, core, byte range, permissions, last reader)`. Each `alloc_local` on `worker.device_memory()` takes distinct Cores and returns original addresses in order. `addr.tensor(shape, dtype)` creates a View. `get_base_addr(coreid=c)` only queries a window. Use `rt_global_tensor(domain_id, byte_offset, shape, ndims, dtype)` for GM only with mapping authorization.
- Before Entry decoding check counts, then Scalar ranges, endpoints, shapes, types, strides, permissions, alignment, aliases, valid lengths, bounds and budgets. Check page tables, positions and contents share a generation before replacing borrowed bindings. Read-only constants can persist. Registration reuse neither restores Cache nor clears outputs or notifications.
- Derive `slice`, `view` or valid contiguous `reshape` from the original root. Preserve storage identity, address space, dtype, version and read-only access. Never rebuild from an address, change versions or cast away dependencies. For nonempty positive strides the last element is `start_offset + Σ((shape[i]-1)*stride[i])`. Check overflow and end byte. Stay inside the authorized parent View, excluding row gaps. Test read-only slices with nonzero offsets and guards for missing or doubled offsets.
- For batch protection, import `SramBinding` from `simpler.wse.sram_init`. Inside `with SramBinding(worker) as batch:`, use `field = batch.input(x, child=0, core=c, address=addr, data=raw_bytes)`. Use `batch.output` for outputs and `batch.workspace` for scratch space. `view` only validates the endpoint and assigns no role. For writable fields, supply the address within the original allocation that matches the Tensor start exactly. Exiting the context completes preparation. If initialization fails partway through, prepare the entire batch again.
- Before any competing `alloc_local` or upload, protect borrowed Host-initialized SRAM. Live suballocations already reserve their extent. For a root window, call `batch.input(x, child=0, core=c)` on the original Tensor during preparation, without address or data. This calls `memory.bind_input` and reserves the span against allocation for the Worker lifetime. A writable `batch.view` does not. Exclude explicit writes yourself. If protection is unavailable, plan disjoint storage or reject. Test offset 0 on a fresh Worker.
- For L2, pass `field.tensor` after preparation, call `run = batch.launch(handle, args, config)` and `batch.wait(run)`, then call `batch.close()` after acceptance checks. For L3, use `batch.launch(root)`. Inside the Host root callback `root(orch, args, config)`, call `orch.submit_next_level_group(handle, args_list, config, workers=children)`. Supply one TaskArgs per participant in the order of children and follow the group's submission and completion protocol. Keep child Worker numbers distinct from physical device IDs. Do not carry the L2 private pool over to L3.
- Between independent Runs, wait for the producer to finish and validate its results before handing off external destinations and their ownership records. Runs stay separate even if they share a batch. Return borrowed storage or call `free_local` only after the last reader, forwarder and asynchronous user finish. Only the owner may free storage. Reclaim promptly when there are no consumers. Isolate writable ranges across concurrent requests. Unregister unused programs and close Workers you own.
- If launch is explicitly refused, roll back this attempt's reclaimable reservations. If a Run fails after launch, withhold its results and invalidate partially updated INOUT state or restore it from a verifiable commit point. On timeout, retain the original Run and ranges and wait again. `done` does not prove reclamation. If reclamation is uncertain, quarantine the resources and drain through the framework or close the Worker. Never release resources unconditionally in a `finally` block.

## Switch batches and retain indirect inputs

Only one SramBinding may manage a Worker at a time. Check `python/simpler/wse/sram_init.py`.

- A new batch cannot take over while the previous one is ready (prepared but never launched). Use it or explicitly close it first. If it launched, wait until the Run is finalized and reclamation is confirmed. Use `batch.wait(run)` for L2. L3 also depends on the framework's completion callback. Never replace a batch while reclamation is uncertain.
- Entering a new batch closes the previous batch if eligible and runs its resource callbacks before preparing the new one. A failure in the new batch cannot restore the previous one. Preparation failure, closure and replacement can all trigger cleanup registered through `batch.callback`. Keep cross-batch outputs, weights and borrowed objects under an outer owner. Do not attach their release to the producing batch. Register inputs again in the new batch with the original Tensor. Never reuse the previous batch's SramOperand. Only the owner releases these resources, after the last consumer finishes.
- During preparation, call `batch.indirect_input(field)` on an operand of this batch. It assigns no role, grants no write permission and creates no dependency. **Direct L2** checks the identity of the allocation or root window actually retained by this Run's TaskArgs before launch. Suballocations and protected borrowed inputs have their own retained extents. For a root-window View with an address, the union of ranges retained by direct arguments in that window must cover `[offset, offset + span)` without gaps, including stride gaps. Passing the address table alone is insufficient. For a target of `[64,128)`, retaining only `[64,96)` fails. Submit the actual authorized inputs and count them in the external signature.
- **L3** validates these inputs per child before the Host root callback and retains them separately through Run completion. The batch submits no compute Task for this step. Each child program must still declare the actual operands, access permissions and communication completion conditions. On either path, holding resources cannot establish arrival or computation order.

## Track each source across layers

In DSv4.1, Full produces the main Cache, index, original candidates and initial Selection. Reindex uses its own layer's inputs and weights to select again, reads Full's index and original candidates and updates the Selection reference. Reuse reads the current main Cache and the latest Selection. Each layer updates its own Window and passes on activations and their associated fields. Pass read-only page tables and mutable caches with their respective access directions.

Record the source and last reader after each branch switch. Updating a reference does not authorize overwriting the previous storage. If a join also makes writes from other branches visible, preserve equivalent publication and wait conditions for each branch when splitting it. Never slice at graph construction as if a valid length known only at runtime were constant. A notification covering a whole range requires writes to the entire declared range. Depending on the operator, use complete records, separate counts and payloads, or a private protocol that guarantees visibility.

## Acceptance checklist

1. Compute independent reference results for each branch and the whole graph from the logical inputs. Test standalone and composed execution, remapped placements, different requests in succession and multiple variants in one graph. Use distinguishable inputs for each rank. Check actual submitted IDs, endpoints, graph edges, synchronization group members and sources for each generation. Never derive expected results from actual intermediate outputs.
2. Check dtype, layout, quantization scales, rounding points, boundary lengths, tail Blocks and every replica. Compare integers and indices exactly. For floating point, apply the operator's `abs(got-ref) <= atol + rtol*abs(ref)` criterion and exceptional-value rules. Report the first mismatch, maximum error and count outside tolerance. Check page tables, Cache update ranges, read-only regions and guard regions. Budget separately for observed outputs.
3. Include negative cases for missing or conflicting IDs, wrong directions, incorrect member order, wrong Cores, illegal aliases, insufficient budgets, a full read after a prefix-only write, conflicts across Blocks, repeated write-only operations with no dependency path, overlapping or missing notification coverage and wrong rounds. Check the graph rejection reason or observe a bounded failure. Verify that contents stay unchanged if launch never starts. Verify readiness and reuse through explicit events. Never infer them from timing.
4. Test valid prefixes, concurrent shard reads, last-reader handling, failed replacement, waiting again after timeout and closure. Report accuracy, reclamation and performance separately.

### Collect evidence for a direct L2 Run on WSEsim

Replace submission and waiting in the [example](example.md) with the snippet below. Keep the subsequent readback and reference checks. Use a separate directory for each Run to exclude stale files.

```python
import json
from pathlib import Path
from tempfile import mkdtemp
from simpler.task_interface import CallConfig

out = Path(mkdtemp(prefix="wse-")).resolve()
cfg = CallConfig()
cfg.enable_dep_gen = True
cfg.output_prefix = str(out)
print(out)
run = worker.submit(handle, args, cfg)
run.wait()
deps = json.loads((out / "deps.json").read_text(encoding="utf-8"))
cal = json.loads((out / "calendar.json").read_text(encoding="utf-8"))
kernels = {int(t["task_id"]): t["kernel_ids"] for t in deps["tasks"]}
succ = {tid: set() for tid in kernels}
for edge in deps["edges"]:
    succ[int(edge["pred"])].add(int(edge["succ"]))

def reaches(src, dst):
    todo, seen = list(succ[src]), set()
    while todo:
        tid = todo.pop()
        if tid == dst:
            return True
        if tid not in seen:
            seen.add(tid)
            todo.extend(succ[tid] - seen)
    return False

for core, rows in enumerate(cal["cores"]):
    for b in rows:
        tid = b["task"]
        print(core, tid, kernels[tid], b["block"], b["thread_pes"], b["waits"],
              b.get("arrival_waits", []), b.get("tensor_waits", []))
```

- Join records by Task ID. Never substitute an index into the `tasks` array or a Kernel ID. The same Kernel may run multiple times. Distinguish invocations by Core, Block, View and `transfers`. Pass actual Task IDs to `reaches(src, dst)` to check ordinary dependency paths, including intermediate transfers. Check independent branches in both directions. On the managed path, `AutoSram::track_block` combines inferred dependencies and manual predecessors in one list. Both can appear as `source=explicit` in the export. Check `set_dependencies` at the call sites before attributing serialization to manual edges.
- Each row in `cores[core]` represents one Block. Verify the order of participating PEs and the direct predecessors in `waits`. For managed graphs, also check `bindings[].blocks[].views`. For framework-managed remote transfers, match `arrival_waits` to `transfers` by task, destination Core and `counter_id`. For this round, `bytes = rows × row_bytes` and `target` is the cumulative threshold. For direct Kernel writes with notification, also check the producer Block, slot and threshold in `tensor_waits`. Ordinary edges alone are insufficient. At `f9a76b5ab`, `waits` records logical dependencies and `sync_waits` lists the completion words actually checked. Row order can satisfy local dependencies. Asynchronous pushes still require arrival checks.
- The two JSON files show the graph and schedule. For runtime evidence, check that `wait` succeeded, inspect actual event order in `wse_events.jsonl` and verify the outputs. To test a nonzero offset, allocate 96 B for an FP32[8] output, fill all bytes with 0xA5 and submit `addr.tensor((8,), DataType.FLOAT32, byte_offset=32)`. After completion, read back the whole allocation. The middle 32 B must match the reference result and the 32 B on each side must still contain only 0xA5.
