# Source tensor contract: c1_compressor

## Source 120-Core deployment

The working group uses the first 80 entries of the Runtime owner table and supports permutations from logical rank to physical owner. Each working Core receives local BF16 `X[8,64]` and transposed weights `Wpacked[64,512]`. Each batch dispatches only the single 80-Core, four-PE Task 81 (`compress_wkv_c1_k64`) across three native phases (projection, ordered N32 reduction, and 126-segment row gather plus normalization/main-cache writeback). Resident inputs use `gather_segments` with one 1024 B segment per contiguous K64 shard or eight 128 B segments per strided shard.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Task 81 Wkv projection and reduce-scatter | X BF16[8,5120], Wkv BF16[512,5120] | 80 Cores partition K64, with N128 per PE across four PEs. A single shared load supplies X to all four PEs. Each PE executes eight N16 output blocks. The same PE continues reducing the same column range; N32 blocks stagger reduction owners by PE. | The reduction phase of `sum_inplace` accumulates each N32 block in logical rank order 0–79. Ranks 0–7 each use `gather_segments` to move the 126 off-owner 128 B N32 chunks (skipping `(row=0, col=0..31)` and `(row=6, col=448..479)` already in place) into their own FP32 row in the projection buffer. |
| Task 81 standalone RMSNorm | FP32[1,512] projection row and FP32[512] gamma | Ranks 0–7 each process one row, with the four PEs retaining the projection's N128 partitioning. | Each of the four PEs writes BF16 N128 directly to its row owner's `latent_out[1,512]`; verification checks the eight actual row owners directly. |

A same-domain reduction owner reads each N32 partial directly from
the producer's SRAM. All batches on a Core share the first arena’s weights and gamma.
Only the eight row owners receive gamma and any cache writeback fields. Each launch
updates the live X shards or binds the resident X transfer.

Standalone cases include `fixed_batch`, `two_batches` and `permuted_two_batches`. Two-batch cases allocate separate arenas per batch and retain final states using suffixes `_0` and `_1`.

L20 Task 81 reads local BF16 `norm[8,64]` from MLA prolog and gathers one complete FP32 row at each of logical ranks 0–7. PE0 performs RMSNorm in the original L20 accumulation order, publishing an unrotated BF16[1,512] row. The K pipeline gathers its own 64 columns according to `row_records`.

The four PEs on each row-owning Core encode adjacent groups of 128 channels. PE3 rotates the last 64 dimensions in a local SRAM temporary buffer. Each row is mapped through the page table with 128 rows per page to a 320 B record in shared GM; the first 256 B hold 32 code groups and the last 64 B hold 32 BF16 scales. Each row-owning Core allocates a native main-pool descriptor and a 128 B rotation buffer.

Task 81 executes projection, ordered 80-Core N32 reduction, and 126-segment `gather_segments` row assembly. Result delivery writes only non-source blocks on the corresponding row owner. In standalone cases, each PE reads its published FP32 N128 once, rounds to BF16 RNE and reuses it in the Tile. The four PEs exchange N128 squared sums through four shared M16 tiles. A singleton TMOV mask selects the publishing PE for each FP32 partial. Each PE adds in column order, computes the reciprocal RMS within the Tile, then multiplies by FP32 gamma and writes its own column segment using BF16 RNE.

Each collected batch owns a separate arena. See [task completion](../common/tensor-shapes.md#task-completion).

Projection Cube Tiles use M32 and N8; FP32 reduction and gathering use M32; RMSNorm uses M16. SRAM tensors remain row-major.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[1, 512]` | bf16 | Working-group ranks 0–7 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_compressor/kernels/orchestration/deploy.py)

## Precision

The independent CPU projection uses FP64 accumulation and rounds to FP32.
RMSNorm uses epsilon `1e-20`. The per-owner comparisons are followed by one
logical precision check across all registered outputs. For the logical projection the
absolute and relative tolerances are both 0.001, with zero errors allowed.
For normalized BF16 output they are 0.0001 and 1/128, with at most
`round(0.005 * elements)` errors across the eight actual row owners.
