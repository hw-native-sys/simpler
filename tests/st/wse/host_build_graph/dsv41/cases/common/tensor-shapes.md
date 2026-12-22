# DSv4.1 source tensor contracts and physical partitioning

The source deployment uses 4 reticles × 30 Cores, with 4 PEs per Core. Each entry lists logical tensors, intra-Core shards, delivery and observed shapes.

## Task completion

Within a Simpler Run, a consumer of another grouped dispatch uses
`TaskArgs.add_dep` on its completion. Inside a native graph, use
`set_dependencies` for local ordering and Group rendezvous for remote
visibility and final consumption. Independent Runs must establish
producer completion before consumers access the same storage.

With synchronization recording enabled, [task_barrier.py](task_barrier.py)
checks physical participants and paired kernel end and begin events across
these boundaries. The event order describes the recorded execution.
The deployment's explicit dependencies provide the ordering guarantee.

## Retrieval scan and selection

[C1](../c1_retrieval/tensor-shapes.md) and [C2](../c2_retrieval/tensor-shapes.md)
use the same [Retrieval operator](../../operators/retrieval/kernels/orchestration/deploy.py).
Three packed words per Device map the 30 logical blocks to physical Cores.
Both the launch placement and the 15-Core synchronization groups use this map.
One K138 invocation uses 30 groups of five Tensors followed by three
scalars. Each Block binds its byte arena for in-place updates and reads
Q bytes, BF16 weights, U32 split pages and an I32 candidate view.
The low bit of the Block scalar selects the token's 60-PE Group.
In the L2 graph the remaining bits encode Group 4 for cache publication
and final consumption. Independent calls leave these bits clear.
Only a scoring stripe reads Q and weights in this graph. Other stripes
use the local control word for the unused input slots. Dense C2 participants
with no work use only a 16-byte control record. Other roles have 128
bytes of control and a role-specific allocation. Each active stripe
has an 80-byte pair of K and scale Endpoints.

For dense Scan, let `v` be the visible position count and
`B = ceil(v/8)`. Stripe `s` handles blocks from `floor(B*s/15)` through
`floor(B*(s+1)/15)-1`. Its summary contains at most 512 I32 position IDs
and the corresponding BF16 scores. The merger writes its local contribution
directly and gathers nonempty remote contributions in stripe order.
When the merger differs from the public owner, only the valid header
prefix returns to the owner. Dense C2 keeps a preinitialized -1 tail.
C1 retains a complete 2,052-byte I32 header at each of ten attention
receivers, including its original root. K138 transfers only the bounded
prefix. The unused tail is initialized once with -1. Candidate rescoring
determines valid summary lengths from the actual input header on the
device. The candidate count and 2,048-entry capacity remain observable
at each of the 15 Cores of that query.

The [L2 graph](../layers/l2_c2_full/tensor-shapes.md) connects the
local K138 completion to paged K134 with an explicit TaskId dependency.
Only the primary owner of a nonempty cache segment reads its selected IDs.

For a Host pool, the ordered U32 `table` supplies the page numbers.
Optional `page_bindings` assign the final SRAM locations at all 80
receivers. Initialization writes only each active primary's required
prefix, even if the same storage was used for an earlier table.
Replay reads these protected prefixes without an upload. An L20 resident
pool already has verified prefixes and shares them with L24 and L25.

## Standalone operators

- [c1_compressor](../c1_compressor/tensor-shapes.md)
- [c1_reindex_fa](../c1_reindex_fa/tensor-shapes.md)
- [c1_retrieval](../c1_retrieval/tensor-shapes.md)
- [c1_reuse_fa](../c1_reuse_fa/tensor-shapes.md)
- [c2_compressor](../c2_compressor/tensor-shapes.md)
- [c2_retrieval](../c2_retrieval/tensor-shapes.md)
- [c2_reuse_fa](../c2_reuse_fa/tensor-shapes.md)
- [engram](../engram/tensor-shapes.md)
- [ffn](../ffn/tensor-shapes.md)
- [gate](../gate/tensor-shapes.md)
- [hc_ffn](../hc_ffn/tensor-shapes.md)
- [hc_qa](../hc_qa/tensor-shapes.md)
- [lm_head](../lm_head/tensor-shapes.md)
- [q](../q/tensor-shapes.md)
- [weights](../weights/tensor-shapes.md)
- [k](../k/tensor-shapes.md)
- [qa_norm](../qa_norm/tensor-shapes.md)
- [sparse_attn](../sparse_attn/tensor-shapes.md)
- [swa](../swa/tensor-shapes.md)
- [window_cache](../window_cache/tensor-shapes.md)
- [window_qkv](../window_qkv/tensor-shapes.md)
- [wo_input](../wo_input/tensor-shapes.md)
- [wo_projection](../wo_projection/tensor-shapes.md)

## Representative source layers and LM Head

- [l0_swa](../layers/l0_swa/tensor-shapes.md)
- [l20_c1_full](../layers/l20_c1_full/tensor-shapes.md)
- [l24_c1_reindex](../layers/l24_c1_reindex/tensor-shapes.md)
- [l25_c1_reuse](../layers/l25_c1_reuse/tensor-shapes.md)
- [l2_c2_full](../layers/l2_c2_full/tensor-shapes.md)
- [l3_c2_reuse](../layers/l3_c2_reuse/tensor-shapes.md)
- [lm_head](../layers/lm_head/tensor-shapes.md)

## Additional source scenarios

- [Indexer Q and Weights](../indexer_qw/tensor-shapes.md)
- [Resident LI chain](../li_chain/tensor-shapes.md)

- [c1_cache_writeback](../c1_cache_writeback/tensor-shapes.md)
- [c1_candidate_capacity](../c1_candidate_capacity/tensor-shapes.md)
- [c1_reindex_history](../layers/l24_c1_reindex/tensor-shapes.md)
- [c2_cache_writeback](../c2_cache_writeback/tensor-shapes.md)
- [c2_compressor_two_batches](../c2_compressor/tensor-shapes.md)
- [c2_cross_page_top512](../c2_retrieval/tensor-shapes.md)
- [expert_skew_empty](../ffn/tensor-shapes.md)
- [wo_mx32_boundary](../wo_projection/tensor-shapes.md)

## Coordinates, encoding and runtime addresses

Each reticle has 5 rows × 6 columns, with physical number `30*r + 6*row + col`. The 8 LI queries occupy the left or right three columns of a reticle in order; stripe ranks traverse all five rows of one column first. FA uses the first two columns of each query, and the first Core in each column is the corresponding 32-head group root. Routed slots occupy the first 24 Cores of the first three reticles; shared uses 90–119 and 24,25,54,55,84,85. FFN Down uses 80 Cores jointly for routed experts and 40 Cores for the shared expert.

BF16 in tables means 16-bit values on the device; the Host may expand them to FP32 for comparison. MX-FP8 data uses E4M3, and MX32 scales use E8M0 bytes. Multi-Core outputs follow source logical owner order. The backing Device is the ordered allocation at the endpoint’s child index. Capacity, valid counts and padding are described separately; when reading an index table, first decode its little-endian I32 valid count, then read that many IDs.

The native layer manifest `native-layer.json` lists the actual address, size,
backing identity, Device, child and Core for every output owner. Each shared
home-GM pool row occupies 320 bytes. The `index_cache_basis` field describes
the quantization used by the producer for all packed historical K pages.
L20 and L24 archives retain a result for each exact handoff comparison
and each component of `layer_precision`. The file reader checks the complete
set of outputs, source revision, memory bounds, physical owners, reference
and payload digests, and reruns the CPU comparisons before exposing bytes.

Standalone [L20](../layers/l20_c1_full/recipes.py) and
[L24](../layers/l24_c1_reindex/recipes.py) replay tools use Recipes
`2239704f489094605cf6db9bf9d5837841754c1c` and one visible A5.
Set `DSV41_FIXTURES` to an external fixture directory. The L20 replay
writes its handoff archive only on success. L24 accepts that run directory
through `--predecessor` and checks the report, revision and archive digest.
Without this option, L24 uses the verified native L20 run under
`DSV41_RUN_ROOT`. The WSE cases require no vendor replay packages.

For a segment table supplied by the Host, PE `p` copies the half-open byte
range `[n*p//4, n*(p+1)//4)` of each segment of length `n`. For regular
compressor layouts, `gather_segments` generates whole segments in PE order.
PE `p` handles segment indices `p, p+4, ...` so it can consume its own column
stripe. Empty slices and ranks without output participate in the same group
barriers. Native copies use 1×128 M16 byte tiles with a dynamic valid column count and RowMajor memory views.
Visible sources use the original SRAM, including other Devices in the same
domain. A reader outside that domain needs an explicit read grant on the
published GM interval. Wait for all readers before reusing their input.

## Single-entry expert fusion

The six backbone layers reuse the [FFN deployment](../../operators/ffn/kernels/orchestration/deploy.h). Up directly reuses the public 24/24/24/36 member lists, matching Gate; routed experts have 96 columns per Core, and the shared expert has 64 columns per Core and spans reticles. Down has logical Cores 0–79 each compute three routed experts, with 64 columns per expert per Core; Cores 80–119 compute the shared expert, with 128 columns per Core. Gate/Up, activation and quantization remain Tile-resident; communication reuses platform interfaces. All four stage synchronizations cover 480 PEs. Input/output dtypes, shapes and root Cores remain unchanged; internal offsets match the new contract routed80-shared40-fp32-v5. See [FFN tensor contract](../ffn/tensor-shapes.md).
