# Trace design decisions across execution paths

## Who owns each value?

Fix the revision, scope and variants. Follow every real entry through standalone, nested and multi-layer paths. Trace readers back to writers. Search Host helpers, generated headers, build lists, includes, source paths and consumers repository-wide. Preserve behavior, fixed symbols, slots, widths, layouts, participation, errors and completion guarantees. Keep indivisible records at the leaf. Separate untouched neighbors from old mechanisms you use, rename or recreate.

Trace each version per path from producer through all readers and forwarders, including indirect reads, to last use and safe reuse. The innermost common parent declares the intermediate and authorizes its target View before submission. Renaming a container or letting a child fill an empty one with its own destination grants no authority. External storage can back the View. Entry decodes the boundary, checks totals and coordinates shared groups. Descendants own their private Views.

**Change the reader.** Remove debug readback. Does the temporary still cross Entry? A standalone output can stay local when nested. Add a sibling reader and lift just that result to the common parent. For cross-Run use identify the external owner, generation and completion fence. Justify copies by location, layout or lifetime.

## Who has to change?

| Change one assumption | Evidence to inspect |
| --------------------- | ------------------- |
| Replace a leaf with two Kernels | Build collects definitions, signatures and variants. Host prepares external arguments, placement, weight shards, encoding and initialization. Protect borrowed storage without wiring siblings in Python. Trace generated fields and caller checks. Even static tables need stable public meaning. Reject child slot tables even with columns removed. Use owner-validated Views with provenance and lifetime instead of deriving private addresses. |
| Repack private Workspace within budget | Trace a field from sizing to slicing. Host supplies per-Core budgets, possibly published static totals. C++ owners use one layout calculation for both steps and report requirements to direct parents. Keep private formulas local. Check capacity and alignment against the authorized span. Only a fixed public ABI can require an exact length. |
| Change a compute Kernel slot | Follow both callers to Block construction, PE selection, operand order and submission. Check actual registrations, signatures and execution constraints across programs and revisions. Precision, format or algorithm can justify distinct binaries and IDs. Share one submission implementation for the same contract. Cite any ABI, placement or protocol difference requiring separate launches. |
| Vary one request field per class in turn | Fix Worker, signature, deployment and algorithm. Include read/write location metadata. Check build artifacts and reuse keys. Per reusable entry, verify one registration, two submissions on one handle and new results. Justify static specialization by contract. |
| Switch layer or deployment | Bind each call from one immutable mapping or reject a mismatch at Build. Compare actual IDs, precision and weight formats. Never select by mutable global or thread-local layer number, even if IDs coincide. |

Physical suballocation and upload are valid. For prefilled tables, identify the required ABI and initializer. Have the owning module derive them from authorized, already bound storage and ordered members. Retain the tables and indirect targets until their last use. Never prefill unplaced logical addresses. Probe a shorter valid range and verify authorization, version and bounds. A read-only alias must stay read-only.

**Replace a neighbor's algorithm and stage count.** Its private fields, stages and ID selectors must stay out of your signatures and resources. The common parent can choose named algorithms and submit boundary transfers. Build may emit named IDs and public slot constants. Keep raw IDs and compute or custom communication slots at leaves. Do not drive private stages, register children in a composition or recreate child `ChipTaskArgs`, `NativeBindings`, `graph.call` or per-Core tails. Reject implicit thread-local routing and explicit chains of predecessors across operators. [Trace each edge](tasks.md#audit-predecessor-dependencies). Keep waits and publication local to delivery. Who reads too early without the wait? Accept equivalent protocols with proven inputs, visibility at each reader and correct results.

**Challenge parallelism.** Predict branches from inputs before reading the capture. Delay one side or permute Cores. Check paths both ways and the first reader at each join. Match every receive range to unique or complementary writers and every indirect source to a live producer, especially when participant, shard and receiver counts differ.

## Check whether byte fields can pass directly to the Kernel

In `src/common/host_build_graph/tensor.h`, `view`, `slice` and `reshape` preserve dtype. Check whether the ABI expects encoded bytes or native elements.

- **Byte protocol.** Check format, offset, length, alignment, permissions and Kernel decoding. `auto field = bytes.slice(0, begin, end);` remains UINT8. Include the root offset in the address.
- **Native fields.** Prefer a typed Host binding on authorized storage. For 32 B of contiguous FP32 use `addr.tensor((8,), DataType.FLOAT32, byte_offset=offset)`. Check byte offset, alignment, remaining capacity and encoding. Count the Entry slot and declare real access. Compatible fields may share a typed root and use element slices. In the graph write a matching target directly or use a decoding or conversion Kernel.
- **No native descriptor.** For an unplaced byte root and native-only Kernel, change the root contract or implement conversion. Otherwise report the gap. Bounds checks cannot restore root identity, version or dependencies to a pointer rebuilt with `make_tensor_external`. Never change dtype, widen bounds, grant overlapping writable roots or hide slots to bypass limits.

## Check each slot across Blocks

For each `(block, rank, core, PE, role)`, including barrier-only Blocks, list rounds and each slot's `address_space`, dtype, tag, shape, stride, start_offset and actual access ranges.

1. `src/wse/runtime/host_build_graph/host/submission.cpp` first compares Tensor and Scalar counts. For `WSE Block Tensor signature or address space mismatch` check each slot against Block 0 for `address_space == AddressSpace::DEVICE` and matching dtype. Look for shifted slots or byte scratch replacing a native field. This check ignores direction, shape and role.
2. Compare registration, Kernel role branches and Block tags separately. Writers must cover their declarations. Barrier-only Blocks must join every agreed round without pretending to write. Never pad with empty Tensors, unrelated inputs or false INOUT. If all Blocks share operands by ABI, declare aggregate access once in the common list. One Block can write a complete ordinary OUT while others synchronize. Verify writer and visibility. This excludes DATA_DRIVEN outputs.
3. Prefer `block_args` for distinct shards. For a role missing a slot, consider separate role Kernels with different signatures and a shared explicit group. Check changes to `block_idx`, `block_num`, rank, synchronized start and completion. Under `src/wse/platform/sim/host/group_service.cpp` distinct Blocks in one explicit barrier round need distinct Cores. No participating Task may wait directly or indirectly for another member to finish that round. Report any required role variant or protocol change.

## Verify ordering with and without a pool

In direct Auto Scope inspect pool binding, even when every argument is external.

| Path | What the framework infers and what to check |
| ---- | ------------------------------------------- |
| No pool bound | TensorMap registers OUTPUT_EXISTING and INOUT. INPUT and INOUT look up overlapping writers on the same root. Preserve base, version and View. Do not assume protection for read then overwrite, successive pure writes, unwritten reads or Block conflicts. Prefer separate destinations or prove ordering after the last reader. |
| Pool bound | AutoSram tracks ordinary external Views too. It checks byte conflicts and coverage, orders AUTO write-read and read-write pairs and requires an existing path between overlapping pure writes. Check notification waits separately. |

Check `src/common/host_build_graph/host/dep_compute.h`, `tensormap.h` in the same directory and `src/wse/runtime/host_build_graph/host/auto_sram.cpp`. Neither path can infer all indirect accesses from a table address.

**Audit manual accesses when a pool is bound.** Find every use of `manual_dep` and `add_no_dep`. Cross-check the actual byte ranges against the list of transfers.

- Managed logical Tensors reject both modes. The framework rejects any untracked external access that overlaps the actual source or destination ranges of a framework transfer. This includes read-read overlap, accesses already ordered by a control path and same-address transfers. Use tracked Views for the actual accesses or give the private protocol disjoint storage. A predecessor cannot eliminate aliasing.
- Before a manual read of an external OUT, writers must cover the full range being read. Every corresponding writer in the graph must have a direct or indirect dependency path to the reader. Check missing writes and missing paths separately. Prefer restoring ordinary tracking.
- The framework treats `NO_DEP` as a non-INPUT slot and checks write permission. A read-only IN cannot serve as a placeholder. The framework also rejects an untracked external OUT. Even if switching to INOUT passes the permission check, never invent accesses or omit necessary synchronization.

Keep private exchange in one operator. The caller supplies inputs, destinations and authorized resources. Prepare tables and submit sends and receives internally. The device protocol must establish destination visibility and consume source tickets. Graph construction does not wait for execution. Deliver via the actual written targets. Send completion alone cannot prove arrival. A table-only ABI needs an existing authorization, publication and retention protocol covering real targets. Never hide managed accesses. Change storage or Kernel contracts where permitted, otherwise report the unresolved path without a compatibility wrapper.

Update builds, contracts, callers and tests together. Recheck every former caller of deleted functions, including rejection tests. Review structure before costly runs. Build and run standalone, nested and affected out-of-directory cases. Check expected edges, notifications, barriers and last uses. Test missing arrivals, barrier-only participants, delayed readers, wrong dtype and same-Core overlap. Mark evidence gaps unverified.
