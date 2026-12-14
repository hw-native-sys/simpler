# Source tensor contract: c2_compressor

## 120-Core source deployment

The standalone operator submits one `c2_compress` task (ID 61, 80 logical blocks, 4 PEs per block). L2 directly binds upstream BF16 `norm[8,64]`. Logical blocks map to physical Cores using the deployment's `owners`.

| Stage | Partitioning | Delivery and synchronization |
| ----- | ------------ | ---------------------------- |
| K/G projection | X BF16[8,5120], with two weight branches, each BF16[512,5120]. Each of 80 Cores holds K64; each PE reuses the X tile and computes 8 N16 tiles over contiguous N128 | Each branch's FP32[8,512] partial sum is first written locally and becomes readable after an 80-Core same-lane synchronization |
| Directed FP32 reduction | Ranks 0–31 handle K, and ranks 32–63 handle G; 32 Cores per branch each process 4 N32 blocks of the same input row. Each PE takes one N32 from its contiguous N128 range and accumulates in logical rank order 0–79 | Write K/G shards directly into the pooling-row owner's left/right input slots. Each row owner holds FP32[2,2,512], with axes left/right token,K/G,channel. Pooling inputs are locally readable after a 64-Core same-lane synchronization |
| Pooling and normalization | Ranks 0–3 each complete an entire row; each PE handles contiguous N128. Apply BF16 RNE after gated pooling. The Core's 4 PEs exchange N128 squared sums using Core4 GMOV; RMSNorm epsilon is `1e-6` | Each PE writes its two normalized N64 tiles to final cache owners. N64 shard `k` of logical row `r` is written to row `r` on rank `k` |
| Main KV writeback | When a main-pool binding is present, each of the four row-owning Cores handles one row. Each PE locally stages normalized contiguous N128, and PE3 rotates the last 64 components | Look up the main-pool page table using `start//2 + row`; each PE writes eight quantized groups in place. Each row has a 48 B descriptor, 1024 B BF16 staging buffer and 128 B rotation buffer |
| Two batches and state | The first pair at an odd start reads the initial carry on rank 0, and unpaired row 7 is reduced into carry for the next batch. An even start retains row 6, the left item of the last pair | Perform an 80-Core same-lane synchronization between batches before reusing projection partial sums and row-input buffers. In the last batch, reduction Cores write FP32 K/G back to 8 state owners |

## Outputs

| Tensor | Effective shape per block | dtype | Logical block |
| ------ | ------------------------- | ----- | ------------- |
| `c2_state` | [2,64] | FP32 | 0–7, each holding K/G state for 64 contiguous channels |
| `latent_k64` | [4,64] | BF16 | 0–7, each holding 64 contiguous channels of 4 compressed tokens. The underlying allocation is [8,64] for L2's M8 cache-projection reads |

L2 Indexer's K projection reads directly from Compressor's `latent_k64` owners and SRAM offsets. Standalone Indexer cases partition Host latent into K64 shards at deployment. A two-batch invocation bound to main KV writes eight rows at consecutive compressed positions; the second batch begins computing with carry retained from the first batch.

`fixed_batch` starts at position 11, `two_batches` processes two consecutive batches starting at positions 11 and 19, and `even_start` starts at position 10. Each case compares K/G state and normalized K64 shards across 8 logical output blocks, totaling 3072 elements.

## Standalone simulation comparison

The following comparison uses pinned platform `pto-wse-sim fd5c159` (120-Core Runtime, 8 Host threads), before and after expanding directed reduction from 32 Cores (K/G reduced serially on the same Core) to 64 Cores (ranks 0–31 reduce K, ranks 32–63 reduce G). Outputs of the two versions are byte for byte identical; all three cases pass golden validation of 3,072 elements. With a reversed owner mapping, `two_batches` is byte for byte identical to the default mapping after alignment by logical block (1,056,000 steps).

| Case | Simulation steps (32 Cores → 64 Cores) | Step reduction | Remote payload reads (B) | Remote payload writes (B) | Total local application SRAM reads and writes (B) |
| ---- | -------------------------------------: | -------------: | -----------------------: | ------------------------: | ------------------------------------------------: |
| `fixed_batch` | 733,440 → 645,120 | 12.04% | 2,588,672 → 2,588,672 | 35,328 → 35,840 | 14,578,296 → 14,679,048 |
| `two_batches` | 1,228,800 → 1,056,000 | 14.06% | 5,177,344 → 5,177,344 | 70,656 → 71,680 | 29,331,080 → 29,530,448 |
| `even_start` | 729,600 → 645,120 | 11.58% | 2,588,672 → 2,588,672 | 39,424 → 39,936 | 14,579,184 → 14,680,400 |

The following compares `8ae0b1a` before mainline synchronization with 32-Core reduction version `30cf4d8`. Both versions use the same inputs, `pto-wse-sim ebede117`, a 120-Core Runtime and 24 Host threads. After reassembling baseline half-rows by logical row, normalized results and K/G states are byte for byte identical in all three cases.

| Case | Simulation steps | Remote payload reads (B) | Remote payload writes (B) | Total local application SRAM reads and writes (B) |
| ---- | ---------------: | -----------------------: | ------------------------: | ------------------------------------------------: |
| `fixed_batch` | 770,403 → 729,600 | 2,622,208 → 2,588,672 | 7,392 → 35,328 | 14,588,888 → 14,577,624 |
| `two_batches` | 1,310,403 → 1,228,800 | 5,244,416 → 5,177,344 | 14,784 → 70,656 | 29,352,160 → 29,329,184 |
| `even_start` | 766,659 → 729,600 | 2,622,208 → 2,588,672 | 7,392 → 39,424 | 14,583,032 → 14,578,256 |

Directed delivery replaces pooling's cross-Core reads with writes from reduction Cores, shifting remote payload traffic from reads to writes. At an even start, the last batch also writes row 6 to state owners. After 64-Core reduction distributes K/G across different reduction Cores, rank 32 writes the first N32 G shard of token 0 to rank 0, increasing remote writes by 512 B per batch in exchange for halving the reduction-stage critical path.

[Physical coordinates and runtime addresses](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/c2_compressor/kernels/orchestration/deploy.py)
