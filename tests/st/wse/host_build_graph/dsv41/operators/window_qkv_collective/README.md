# Window QKV with a tagged DMA AllReduce

This standalone wsesim variant keeps the Window QKV query math in a local header and reuses the original
tensor layout, input packing and accuracy reference. Select it by importing
`dsv41.operators.window_qkv_collective.program` from the DSV41 test package.
Existing callers continue to select the original operator.

## KV path

| Stage | window_qkv | window_qkv_collective |
| ----- | ---------- | --------------------- |
| Projection | Write KV_SUM and publish rows through the peer endpoints | Write a separate 8 × 512 FP32 partial in local SRAM |
| Reduction | Submit the Reduce phase of sum_inplace | Submit one tagged AllReduce from PE 0 of each core |
| Replication | Submit the Gather phase of sum_inplace | The same AllReduce writes KV_SUM on every core |

The four PEs on each core compute disjoint columns. The projection task must
finish before the collective task starts. Both tasks share the partial tensor,
which costs an additional 16 KiB per KV core. The collective group contains
40 members across four devices. Rank equals four times the local core index
plus the device's position in the launch list.

## Static tags and DMA Push

The KV kernel binds one common row in `kernels/orchestration/layout.h`.
Each entry pairs a tag ID with a byte offset in the receiver's local layout.
Separate simulator metadata specifies column capacities, the tensor anchoring
the local layout and the reduction inbox. This example uses tensor argument 0
at offset `HIDDEN`.

```cpp
// kernels/orchestration/layout.h
namespace layout {
constexpr uint32_t TAG_KV_SUM = 18;
constexpr wse::DmaTag tags[][1] = {{{TAG_KV_SUM, KV_SUM}}};
// Simulator bounds follow table column order.
constexpr uint64_t capacities[] = {8 * 512 * sizeof(float)};
}  // namespace layout

namespace pto {
constexpr CollectiveApi<layout::tags, layout::capacities> dma_collective_async{
    {0, layout::HIDDEN}, {layout::ARENA_BYTES, 40 * 512}
};
}  // namespace pto

// kernels/incore/kernel.cpp
const auto group = wse::init_group(args, 0);
const auto src = group.address(a.partial);
constexpr DmaOp op{DmaAccess::Write, DmaDelivery::Unicast, DmaAtomicOp::None,
                   DmaReduceOp::Sum, DmaType::F32};
pto::dma_collective_async(
    src, 16384, DmaCollective::AllReduce, group, op,
    DmaTrafficClass::Deterministic, layout::TAG_KV_SUM
);
group.sync();
```

1. The simulator maps each device, core and group ID to a receiver row.
   The row can be shared or selected by group and rank. Each receiver supplies
   its local layout origin. The DMA engine resolves the tag and adds the
   block displacement, then checks the resulting range.
2. Each source pushes stripe `i` to rank `i` at inbox displacement
   `source_rank * 512`. Ranks 0 through 31 each own a stripe. All 40 ranks
   contribute. Self copies stay local. Each KV core reserves 20 KiB for the
   inbox in addition to the 16 KiB partial.
3. An internal group barrier makes every contribution visible. Each owner
   adds its 40 inputs in rank order and pushes the result to the other 39
   ranks at displacement `i * 512` in their result regions.
4. The caller's explicit `group.sync()` drains local work and waits for all
   senders before reading results or reusing buffers. Longer reductions
   synchronize before reusing inbox slots between waves.

## Simulator scope

The functional backend uses the submitting Core's DMA engine for every
remote payload within one physical domain. Simulator threads model asynchronous
progress and arithmetic. This example waits immediately and measures no overlap.

Use one PE per core and one outstanding collective per PE. Synchronize
before changing groups, reusing a tag or overwriting buffers. Source, result
and inbox must remain separate and live until completion. Rooted operations
use rank zero. Non-root Broadcast and Scatter callers pass `pto::kDmaUnused`
as the source. The simulator expands logical multicast into individual pushes.

For Gather and AllGather the byte count is the contribution per source.
For Scatter and ReduceScatter it is the size per destination. Broadcast,
Reduce and AllReduce use the full vector size. Reductions support F32 and
I32 Sum, Max and Min.

AllToAll takes a positive byte count B per source-destination pair.
Each rank sends and receives N contiguous blocks of B bytes. Source rank i
reads block j at offset `j * B` and writes at offset `i * B` on destination j.

Only AllGatherV and AllToAllV use a sender-local `DmaLayout`. Each block
specifies a source byte offset, a byte displacement relative to the target
tag and a byte count. AllGatherV sends one common block to all members.
AllToAllV specifies one block per destination rank. Both allow zero-byte
blocks. Nonempty writes to a target must be disjoint.

## Run

From the repository root with the wsesim runtime built and PTO-ISA available,
run the operator and communication cases together.

```sh
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/window_qkv_collective \
    tests/st/wse/host_build_graph/collective \
    --platform wsesim --manual include --device 0-3 --max-parallel 1 \
    --require-pto-isa --enable-chip-swimlane 2 -v
```

The tests check the original numerical reference, all 40 replicas against
rank-ordered FP32 sums, repeated execution with poisoned buffers and tagged DMA
completion. Separate 10- and 40-member cases exercise all ten operations, including
reversed receive slots, gaps, zero-length pairs and tag reuse across two groups on the same cores.
