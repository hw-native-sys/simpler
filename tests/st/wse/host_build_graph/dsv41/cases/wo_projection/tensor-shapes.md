# WO projection tensor contract

## Source and native deployment

The source uses eight activation groups with eight projection owners each. Logical owners 0-63 produce full-width partials; owners 0-79 receive their final 64-column output. The native placement is `device_ids[rank % 4]`, Core `rank // 4`: 16 compute owners and 20 output owners on each Device.

| Operation | Source input | Partition and result |
| --- | --- | --- |
| WO-A | MX-FP8 codes `[8,8,4096]`, E8M0 scales `[8,8,128]`; Wa FP8 `[8,1024,4096]`, scales `[8,1024,128]` | Eight N128 column slices per activation group; each PE computes N32; local U is `[8,128]` |
| MX32 quantization | Local U, retained in PE tiles | Four PE shards are joined with the original GMOV sequence into FP8 `[8,128]` and E8M0 `[8,4]` |
| WO-B | Wb FP8 `[5120,8192]`, E8M0 `[5120,256]` | Each owner uses K128; PE p computes N32 blocks with block index modulo 4 equal to p; FP32 partial `[8,5120]` remains local |
| Directed reduction | 64 producer partials | Output owner o sums columns `[64o,64o+64)` in source rank order 0-63, then casts once to BF16 `[8,64]` |

The source single-entry cross-Core barrier becomes two native submissions: compute/publication and directed reduction. All four Devices participate in each submission. GM publication, slot binding and remote reads belong to shared common helpers; no direct cross-Device SRAM access is assumed. The 80 final shards preserve the original output-owner order and original `operator_precision` checks.

The original `fixed_batch` and `native_grouped_projection` cases and the `cross_core_peaks` scenario alias are validated without changing dimensions or comparison thresholds. The alias uses the same inputs as `native_grouped_projection`.
