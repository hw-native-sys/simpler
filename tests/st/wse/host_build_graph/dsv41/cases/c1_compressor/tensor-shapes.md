# Source tensor contract: c1_compressor

## Source 120-Core deployment

The working group uses the first 80 entries of the Runtime owner table and supports permutations from logical rank to physical owner. Each working Core receives local BF16 `X[8,64]` and transposed weights `Wpacked[64,512]`. The compute and gather tasks each dispatch 80 blocks. The source deployment binds the task barrier to the same 80-member work scope. The other 40 resident Cores are outside this group. Resident inputs use `gather_segments` with one 1024 B segment per contiguous K64 shard or eight 128 B segments per strided shard.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Task 81 Wkv projection and reduce-scatter | X BF16[8,5120], Wkv BF16[512,5120] | 80 Cores partition K64, with N128 per PE across four PEs. A single shared load supplies X to all four PEs. Each PE executes eight N16 output blocks. The same PE continues reducing the same column range; N32 blocks stagger reduction owners by PE. | The reduction phase of `sum_inplace` accumulates each N32 block in logical rank order 0–79. Ranks 0–7 each use `gather_segments` to assemble their own FP32 row in the projection buffer. |
| Task 81 standalone RMSNorm | FP32[8,512] projection results and FP32[512] gamma | Ranks 0–7 each process one row, with the four PEs retaining the projection's N128 partitioning. | Each of the four PEs writes BF16 N128, forming `latent_out[rank,:]` on the same owner. |
| Task 82 standalone Q and latent gathering | Indexer Q logical shards and published latent rows | Q shard `s` occupies a slot on rank `s%80`, indexed by `s//80`. Each token contributes 16 B of codes and 1 B of scale. Each rank publishes only its live shards. | Each of the 80 working Cores uses `gather_segments` for U8[8,2176] Q and BF16[8,512] latent. Each PE gathers Q for two tokens and moves 256 B from each remote latent row. |

A same-domain reduction owner reads each N32 partial directly from
the producer's SRAM. All batches on a Core share the first arena’s weights and gamma.
Only the eight row owners receive gamma and any cache writeback fields. Each launch
updates the live X and Q shards or binds the resident X transfer.

Standalone cases include `fixed_batch`, `two_batches` and `permuted_two_batches`. Two-batch cases retain final states per batch using suffixes `_0` and `_1`.

L20 Task 81 reads local BF16 `norm[8,64]` from MLA prolog and gathers one complete FP32 row at each of logical ranks 0–7. PE0 performs RMSNorm in the original L20 accumulation order, publishing an unrotated BF16[1,512] row. The K pipeline gathers its own 64 columns according to `row_records`.

The four PEs on each row-owning Core encode adjacent groups of 128 channels. PE3 rotates the last 64 dimensions in a local SRAM temporary buffer. Each row is mapped through the page table with 128 rows per page to a 320 B record in shared GM; the first 256 B hold 32 code groups and the last 64 B hold 32 BF16 scales. Each row-owning Core allocates a native main-pool descriptor and a 128 B rotation buffer.

One grouped submission per batch covers the optional input gather and all compressor phases. After local projection and again after N32 block reduction, one PE per Device joins Group 7. Result delivery writes only non-source blocks on the corresponding row owner. In standalone cases, each PE reads its published FP32 N128 once, rounds to BF16 RNE and reuses it in the Tile. The four PEs exchange N128 squared sums through four shared M16 tiles. A singleton TMOV mask selects the publishing PE for each FP32 partial. Each PE adds in column order, computes the reciprocal RMS within the Tile, then multiplies by FP32 gamma and writes its own column segment using BF16 RNE.

For each collected batch the Host initializes Q shards. Task 81 publishes the BF16 latent rows.
A third Group 7 fence orders Task 82 on all 80 owners after native phase 2 on all four Devices.
Each collected batch owns a separate arena. In projection-only mode with `following`,
the first Run completes all peer reads before the next upload can reuse the FP32 projection.
See [task completion](../common/tensor-shapes.md#task-completion).

Projection Cube Tiles use M32 and N8; FP32 reduction and gathering use M32; RMSNorm uses M16. SRAM tensors remain row-major.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[8, 512]` | bf16 | 80 working Cores |
| `q_gather` | `[8, 2176]` | u8 | 80 working Cores |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_compressor/kernels/orchestration/deploy.py)

## Precision

The independent CPU projection uses FP64 accumulation and rounds to FP32.
RMSNorm uses epsilon `1e-20`. The per-owner comparisons are followed by one
logical precision check across all registered outputs. For the logical projection the
absolute and relative tolerances are both 0.001, with zero errors allowed.
For normalized BF16 output they are 0.0001 and 1/128, with at most
`round(0.005 * elements)` errors. Query bytes and agreement across all
80 copies of each collected output are exact for every batch.
