# Source tensor contract: c1_compressor

## Source 120-Core deployment

The working group uses the first 80 entries of the Runtime owner table and supports permutations from logical rank to physical owner. Each working Core receives local BF16 `X[8,64]` and transposed weights `Wpacked[64,512]`. The compute and gather tasks each dispatch 80 blocks. By default, 120 Cores are resident, and the remaining 40 Cores participate in Runtime stage barriers.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Task 81 Wkv projection and directed SUM | X BF16[8,5120], Wkv BF16[512,5120] | 80 Cores partition K64, with N128 per PE across four PEs. Each PE reuses one X Tile to execute eight N16 output blocks. The same PE continues reducing the same column range; N32 blocks stagger reduction owners by PE. | Each N32 block is accumulated in logical rank order 0–79. Logical ranks 0–7 each gather one complete FP32 row in local `compressor_k[rank,:]`. |
| Task 81 standalone RMSNorm | FP32[8,512] projection results and FP32[512] gamma | Ranks 0–7 each process one row, with the four PEs retaining the projection's N128 partitioning. | Each of the four PEs writes BF16 N128, forming `latent_out[rank,:]` on the same owner. |
| Task 82 standalone Q and latent gathering | Indexer Q logical shards and published latent rows | Q shard `s` occupies a slot on rank `s%80`, indexed by `s//80`. Each token's shard contains 16 B of codes and 1 B of scale; one M32 Tile reads and writes the 17 valid bytes. | Each of the 80 working Cores gathers complete U8[8,2176] Q and BF16[8,512] latent. Each PE gathers Q for two tokens and moves 256 B from each remote latent row. |

Standalone cases include `fixed_batch`, `two_batches` and `permuted_two_batches`. Two-batch cases retain final states per batch using suffixes `_0` and `_1`.

L20 Task 81 reads local BF16 `norm[8,64]` from MLA prolog and gathers one complete FP32 row at each of logical ranks 0–7. PE0 performs RMSNorm in the original L20 accumulation order, publishing an unrotated BF16[1,512] row. The K pipeline gathers its own 64 columns according to `row_records`.

The four PEs on each row-owning Core encode adjacent groups of 128 channels. PE3 rotates the last 64 dimensions in a local SRAM temporary buffer. Each row is mapped through the page table with 128 rows per page to a 320 B record on Bailu; the first 256 B hold 32 code groups and the last 64 B hold 32 BF16 scales. Each row-owning Core allocates a 56 B main-pool descriptor and a 128 B rotation buffer.

Task 81 performs an 80-Core same-PE lane synchronization after projection and another after N32 block reduction. Result delivery writes only non-source blocks on the corresponding row owner. In standalone cases, each PE reads its published FP32 N128 once, rounds to BF16 RNE and reuses it in the Tile. The four PEs exchange N128 squared sums using four Core4 GMOV operations, each with one 128 B M16 Tile containing one valid FP32 value. Each PE adds in column order, computes the reciprocal RMS within the Tile, then multiplies by FP32 gamma and writes its own column segment using BF16 RNE. Per batch, projection reads on each row owner decrease from 4 KiB to 2 KiB.

At the start of Task 82, Q source shards and each owner's BF16 latent source row have already been published. Source data is read-only during gathering; PEs write non-overlapping shards, and the Runtime stage boundary publishes results.

Projection Cube Tiles use M32 and N8; FP32 reduction and gathering use M32; RMSNorm uses M16. SRAM tensors remain row-major.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `latent` | `[1, 512]` | fp32 | Working-group ranks 0–7 |
| `latent_out` | `[8, 512]` | bf16 | 80 working Cores |
| `q_gather` | `[8, 2176]` | u8 | 80 working Cores |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c1_compressor/kernels/orchestration/deploy.py)
