# Source tensor contract: hc_ffn

## Source 120-Core deployment

80 Cores each hold H64. Residual updates and mHC mixing use the same hidden-dimension shard; 32 FP32 statistics are reduced by row, and the FFN normalized output [8,64] remains on its original Core for Gate.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Residual update and mHC | attention_out BF16[8,5120], residual BF16[8,4,5120], FP32 coefficients[8,24], Fn[24,20480] | 80 Cores each hold H64; each Core has post_z [8,4,64], with output flattened in token,branch order to [32,64] | Each PE handles two rows for post and norm; the statistics stage partitions work by query and branch tile. FP32 statistics are SUM-reduced by row, and each of the 80 owners retains coefficients [8,24] |
| FFN norm | Mixed BF16[8,5120] and gamma BF16[5120] | Each row uses the RMS over the complete hidden dimension; after normalization, each Core retains only its own H64 | Xffn BF16[8,64] directly serves as the local Gate K shard |

Cases in this source run: `fixed_batch` PASS.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `post_z` | `[32, 64]` | bf16 | 0–79 |
| `xffn` | `[8, 64]` | bf16 | 0–79 |
| `ffn_coeff` | `[8, 24]` | fp32 | 0–79 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/hc_ffn/kernels/orchestration/deploy.py)
