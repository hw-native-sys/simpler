# Measure synchronization in wsesim

The platform initializes one contiguous chip-wide synchronization SRAM at Worker
creation. The kernel prefix and calendar suffix each have a fixed extent.
Every PE obtains the kernel region from its Core's GlobalContext. For example,
`get_kernel_sync_region(args).at(0, sizeof(uint32_t), alignof(uint32_t))` resolves
the first word. A producer can issue an ordinary release store there and a
consumer an acquire load. The Host calendar assigns words for predecessors,
Block completion in the other region. Reusable runtime-start, Block and explicit
Group barriers retain per-member epochs separately from address-based sync words. DMA completion slots
occupy its tail. Instrumentation rejects a captured kernel access crossing
into the calendar region.

A notified DMA credits payload bytes after each copy. The submit record
reports the request total in `notify_bytes` and identifies the notification target.

- `dst_counter_offset` locates a raw counter in the destination Core's
  application SRAM. The protocol checker includes writes to that word when
  checking protected data. The same offset in kernel sync SRAM refers to a
  different word.
- `sa_key_offset` is relative to the Device's kernel sync base. The key
  identifies the [receiving Core's SA counter](collectives.md#combining-dma-and-sa-on-one-counter).
  DMA updates the counter without writing to the key's address.

The completion timestamp includes the final increment. The checker warns
when a completion-only capture lacks the timing or address information
needed to rule out a write to the protected window.

## Capture one execution

The exchange runs a producer on Core 2 PE 2. In the cross-core case Core 6 PE 3 reads
four bytes after observing a flag at offset zero in synchronization SRAM.

```sh
python -m pytest tests/st/wse/host_build_graph/sync_memory/test_exchange.py \
    --platform wsesim --manual include --device 0 --enable-chip-swimlane 2 --enable-sync-trace --enable-memory-trace
```

The runner prints each case’s output directory. Opening its `merged_swimlane.json` shows memory and
synchronization from that same execution. With only `--enable-sync-trace`, PE track observations
show synchronization-word accesses as well as runtime-start, Block and explicit
Device and same-domain cross-Device Group barrier evidence, even with chip swimlane recording off. Dispatch-owned
`wse_barriers.*.jsonl` files preserve exact run/task/Device/Core/PE bindings.
The simulator creates an exclusive file per recording. Each PE capture lists its
own files in `metadata.barrier_files`, so repeated submissions with the same
dispatch fields can share a directory. The barrier's `epoch` counts rounds
within the group. Version-2 records also carry the root Device and participating
Device count. The reader reports older versions as mismatched because they
lack the evidence needed to identify a shared round. Recapture with the
current runtime to obtain version 2. A shared Group round joins across its parent submission; local
Groups, startup and Block rounds keep their exact dispatch scope. The merged
export reports shared-round completeness in `metadata.domain_barrier_evidence`.
The merged trace marks the last arrival, separates startup from in-kernel waits and
reports incomplete or mismatched evidence. Protected-data ordering needs data evidence as well.
The workload declares its producer, consumer and protected region in `memory_annotations.json`.

| Artifact | What to inspect |
| -------- | --------------- |
| `memory_accesses.json` | `sync_accesses` contains retired kernel instructions. `remote_bytes` counts data traffic between cores. |
| `chip_swimlane_records.json` | `calendar_sync` contains synchronization-word operations performed by the calendar, including the role, address, width, target and observed or written value. |
| `merged_swimlane.json` | Open in Perfetto. L1 shows execution order. L2 shows calendar synchronization, kernel word accesses with repeated polling compressed, and evidence-backed protocol links on the actual producer and consumer PE tracks. L3 shows each captured kernel access. Level 4 uses the same PE tracks and samples as level 3. |
| `wse_memory_report.html` | Open locally to see the protocol verdict and inspect instruction values, offsets, widths and PEs alongside the captured data traffic. |

## Where the values come from

The native client brackets the executed AArch64 instruction inside the PE invocation. It records the effective address and source registers before execution, then reads destination registers after the instruction completes. `monotonic_ns` and `end_ns` bound this observation using the same clock as the PE swimlane. `observed` is the value returned in a register. `written` is the store operand, or the result of applying the executed atomic operation to its returned old value. A conditional write carries `success`; a failed CAS reports the observed value and has no write. The client can also account for successful and failed atomic data accesses to ordinary local or global memory.

Supported synchronization operands are naturally aligned 1-, 2-, 4- and 8-byte integer words. These include ordinary scalar loads and stores, acquire/release loads and stores, scalar LSE CAS, swap and arithmetic or bitwise updates, and scalar exclusive load/store. A discarded result can leave the observed or written value unavailable. A conditional operation whose status cannot be reconstructed, an unsupported operand intersecting the window, or a fault in a PE kernel invalidates the capture. DynamoRIO can translate exclusive sequences internally. The artifact describes the instrumented execution, including its timing and retry behavior.

## Check a producer and consumer

The caller can declare which word publishes which data interval. For the example the declaration is

```json
{
  "sync_protocols": [{
    "name": "X ready", "offset": 0, "bytes": 4, "target": 1,
    "producer": {"core_id": 2, "pe_id": 2},
    "consumer": {"core_id": 6, "pe_id": 3},
    "data": {"memory": "local", "core_id": 2, "offset": 0, "bytes": 4}
  }]
}
```

An offline task view or a single dispatch extracted from a multi-Device capture provides partial evidence and yields a warning. A DMA write to the protected range can overlap the exchange anywhere between its recorded engine begin and completion.

For a multi-Device recording, the checker considers writes from every Device
from the producer's first write through the consumer's last read. It matches
the target Device and Core for SRAM, or the physical domain for GM, then
checks the byte ranges. A possible overwrite suppresses the protocol link
and leaves the measured events visible.

The check covers one producer invocation and one consumer invocation, with one lifetime for the protected interval. It requires the all-access mode and measured data operands. If any protected access is grouped as a PTO memory instruction, add `--tile-detail operands`. The checker takes the union of the actual operand byte intervals, including holes and repeated addresses. A logical Tile footprint and an aggregate byte count leave coverage unresolved. A protocol link identifies the unique release that can explain a successful acquire of the declared value in this run.

| Verdict | Evidence |
| ------- | -------- |
| OK | Measured producer writes cover the data before release. The consumer observes the published value before its first protected read, and the range remains intact through its last read. |
| Error | The consumer reads the data before observing the target, the declared producer publishes before filling the range, or the unique observed publication comes from another PE. |
| Warning | The source of the observed value is ambiguous, a competing write may overwrite the data, capture coverage is insufficient, multiple invocations reuse a slot, or a relaxed access leaves ordering unresolved. The report preserves the observations. |

The simulator allows ordinary loads and stores. Fences outside the captured memory instruction and application protocols with other ordering rules require additional evidence to establish a dependency. Without a declaration, the report still shows kernel accesses to synchronization SRAM. The calendar contributes its own role directly from the runtime.
