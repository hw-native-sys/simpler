# Refactor from the dataflow

Search both ways from operator symbols, builds, tests and standalone Entries. Include nested layers, other graphs, generated consumers, repository-wide `#include` chains and source path references. Record each path's input origins, variants, outputs, owners and acceptance criteria.

Read the Kernel's actual argument decoding and visible effects. Preserve fixed symbols, slot order, directions, widths, layouts, participants, error and completion guarantees. Keep indivisible records at the leaf. Redesign private interfaces together with every consumer. Never hide a new interface in a record or table.

## Trace a submission back to Build and Host

Follow `worker.submit` to its argument sources and `worker.register` to its program on both paths. Inspect old prepare routines, nested bindings and generated child argument headers, including renamed equivalents.

| What the existing code produces | Where it belongs |
| ------------------------------- | ---------------- |
| Sources, compiler settings, variants, signatures, IDs | Leaves supply definitions. Build merges direct dependencies and may generate named IDs and top-level slot constants. |
| Weight shards, encodings, external initial values | Keep conversions from logical data and placement to named shards or bytes. Host allocates, uploads, retains and assembles only Entry TaskArgs. |
| Child slot tables, root argument indices, private offsets, predecessors | Remove generation and decoding layers. Parents pass named Views. Leaves assemble compute Kernel arguments. A direct parent may construct CoreTaskArgs for a boundary transfer. Never reconstruct ChipTaskArgs or NativeBindings in children. |
| Required ordered members and communication tables | Keep specialized preparation in the leaf. Use actual placement and bound Workspace. Initialize per protocol and retain tables and targets through last use. Never store unplaced logical addresses. |

Build an Entry for each execution boundary. Never register child programs inside a composition or recreate per-operator `graph.call`, submission forwarders or last-Task chains. Audit `TaskId`, `task_id()`, `set_dependencies` and `previous_round` through aliases, return values and fields. [Check each edge](tasks.md#audit-predecessor-dependencies), including joins that publish another branch's writes.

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

Update affected builds, callers, tests and contracts together. Remove replaced paths and search again for obsolete symbols and wrappers. Build and run standalone, nested and affected out-of-directory cases. Compare ordinary edges, notification or barrier events and last-use ordering with the intended paths. Test a missing arrival, a barrier-only participant, a delayed reader, wrong dtype and same-Core overlap. Mark missing evidence as unverified.
