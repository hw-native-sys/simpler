# Source tensor contract: c2_compressor

## 120-Core source deployment

The standalone operator submits one `c2_compress` task (ID 61, 80 logical blocks, 4 PEs per block). L2 directly binds upstream BF16 `norm[8,64]`. Logical blocks map to physical Cores using the deployment's `owners`.

| Stage | Partitioning | Delivery and synchronization |
| ----- | ------------ | ---------------------------- |
| K/G projection | X BF16[8,5120], with two weight branches, each BF16[512,5120]. Each of 80 Cores holds K64; each PE reuses the X tile and computes 8 N16 tiles over contiguous N128 | Each branch's FP32[8,512] partial sum is first written locally and becomes readable after an 80-Core same-lane synchronization |
| Directed FP32 reduction | Ranks 0–31 handle K, and ranks 32–63 handle G; 32 Cores per branch each process 4 N32 blocks of the same input row. Each PE takes one N32 from its contiguous N128 range and accumulates in logical rank order 0–79 | Write K/G shards directly into the pooling-row owner's left/right input slots. Each row owner holds FP32[2,2,512], with axes left/right token,K/G,channel. Pooling inputs are locally readable after a 64-Core same-lane synchronization |
| Pooling and normalization | Ranks 0–3 each complete an entire row; each PE handles contiguous N128. Apply BF16 RNE after gated pooling. The Core's 4 PEs exchange N128 squared sums using Core4 GMOV; RMSNorm epsilon is `1e-6` | Each PE writes its two normalized N64 tiles to final cache owners. N64 shard `k` of logical row `r` is written to row `r` on rank `k` |
| Main KV writeback | When a main-pool binding is present, each of the four row-owning Cores handles one row. Each PE locally stages normalized contiguous N128, and PE3 rotates the last 64 components | Look up the main-pool page table using `start//2 + row`; each PE writes eight quantized groups in place. Each row has a native main-cache descriptor, 1024 B BF16 staging buffer and 128 B rotation buffer |
| Two batches and state | The first pair at an odd start reads the initial carry on rank 0, and unpaired row 7 is reduced into carry for the next batch. An even start retains row 6, the left item of the last pair | Perform an 80-Core same-lane synchronization between batches before reusing projection partial sums and row-input buffers. In the last batch, reduction Cores write FP32 K/G back to 8 state owners |

## Outputs

| Tensor | Effective shape per block | dtype | Logical block |
| ------ | ------------------------- | ----- | ------------- |
| `c2_state` | [2,64] | FP32 | 0–7, each holding K/G state for 64 contiguous channels |
| `latent_k64` | [4,64] | BF16 | 0–7, each holding 64 contiguous channels of 4 compressed tokens. The underlying allocation is [8,64] with four live rows |

L2 K gathers only the four live rows from each `latent_k64` owner and leaves the M128 operand tail zero. Standalone Indexer cases partition Host latent into K64 shards at deployment. A two-batch invocation bound to main KV writes eight rows at consecutive compressed positions; the second batch begins computing with carry retained from the first batch.

`fixed_batch` starts at position 11, `two_batches` processes two consecutive batches starting at positions 11 and 19, and `even_start` starts at position 10. Each case compares K/G state and normalized K64 shards across 8 logical output blocks, totaling 3072 elements.

Each batch executes four dependent native phases on the same 80 members. Same-Device peers use application SRAM. Foreign directed writes use the common GM inbox, and the next phase completes those writes before use. The completed batch fences partial and row-input reuse.
