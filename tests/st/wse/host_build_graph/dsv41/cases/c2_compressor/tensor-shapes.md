# Source tensor contract: c2_compressor

## 120-Core source deployment

The standalone operator submits one `c2_compress` task (ID 61, 80 logical blocks, 4 PEs per block). Resident BF16 `norm[8,64]` inputs use `gather_segments` with one contiguous segment or eight strided rows per shard. Logical blocks map to physical Cores using the deployment's `owners`.

| Stage | Partitioning | Delivery and synchronization |
| ----- | ------------ | ---------------------------- |
| K/G projection | X BF16[8,5120], with two weight branches, each BF16[512,5120]. Each of 80 Cores holds K64. One shared X load feeds both branches on all four PEs. Each PE computes eight N16 tiles over contiguous N128 | Each branch's FP32[8,512] partial sum is first written locally and becomes readable after an 80-Core same-lane synchronization |
| FP32 reduce-scatter | Ranks 0–31 handle K, and ranks 32–63 handle G; 32 Cores per branch each process 4 N32 blocks of the same input row. Each PE takes one N32 from its contiguous N128 range and accumulates in logical rank order 0–79 | The reduction phase of `sum_inplace` operates on contiguous K and G rows. Pooling owners use `gather_segments` to assemble FP32[2,2,512] inputs ordered by token, branch and channel |
| Pooling and normalization | Ranks 0–3 each complete an entire row; each PE handles contiguous N128. Apply BF16 RNE after gated pooling. The Core's 4 PEs exchange N128 squared sums through masked TMOV to shared M16 tiles and add them in PE order 0, 1, 2, 3. RMSNorm epsilon is `1e-6` | Each PE stores its two N64 tiles in the local normalized row. Only the final batch publishes normalized rows. Rank `k` then uses `gather_segments` to collect N64 shard `k` from each of the four row owners |
| Main KV writeback | When a main-pool binding is present, each of the four row-owning Cores handles one row. Each PE locally stages normalized contiguous N128, and PE3 rotates the last 64 components | Look up the main-pool page table using `start//2 + row`; each PE writes eight quantized groups in place. Each row has a native main-cache descriptor, 1024 B BF16 staging buffer and 128 B rotation buffer |
| Two batches and state | The first pair at an odd start reads the initial carry on rank 0, and unpaired row 7 is reduced into carry for the next batch. An even start retains row 6, the left item of the last pair | Rank 0 gathers the carry before the next batch reuses the projection buffers. In the last batch, eight state owners gather their own FP32 K/G slices |

Only ranks 0–3 receive gamma and the optional main-cache descriptors.
Each receives rotation rows for its own output positions. Every batch
still writes its main-cache rows when the pool is bound.

## Outputs

| Tensor | Effective shape per block | dtype | Logical block |
| ------ | ------------------------- | ----- | ------------- |
| `c2_state` | [2,64] | FP32 | 0–7, each holding K/G state for 64 contiguous channels |
| `latent_k64` | [4,64] | BF16 | 0–7, each holding 64 contiguous channels of 4 compressed tokens. The underlying allocation is [8,64] with four live rows |

L2 K gathers only the four live rows from each `latent_k64` owner and leaves the M128 operand tail zero. Standalone Indexer cases partition Host latent into K64 shards at deployment. A two-batch invocation bound to main KV writes eight rows at consecutive compressed positions; the second batch begins computing with carry retained from the first batch.

`fixed_batch` starts at position 11, `two_batches` processes two consecutive batches starting at positions 11 and 19, and `even_start` starts at position 10. Each case compares K/G state and normalized K64 shards across 8 logical output blocks, totaling 3072 elements.

Each batch executes four dependent native phases on the same 80 members. All four Devices share one domain and read the producer's application SRAM directly. The gather depends on completion of the producer phase across all four Devices. The completed batch fences partial and row-input reuse.

The standalone operator uses RMSNorm epsilon `1e-6`. [C2 Full](../layers/l2_c2_full/tensor-shapes.md) builds this kernel with `DSV41_LAYER_RMS_NORM_EPS=1e-20f` to match the Flash checkpoint.
