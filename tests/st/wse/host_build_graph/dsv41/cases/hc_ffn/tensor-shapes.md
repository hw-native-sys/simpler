# Source tensor contract: hc_ffn

## Source 120-Core deployment

80 Cores each hold H64. Residual updates and mHC mixing use the same hidden-dimension shard; 32 FP32 statistics are reduced by row, and the FFN normalized output [8,64] remains on its original Core for Gate.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Residual update and mHC | `attention` BF16[8,5120], `residual` BF16[8,4,5120], `coeff` FP32[8,24], Fn[24,20480] | 80 Cores each hold H64; each Core has post_z [8,4,64], with output flattened in token,branch order to [32,64] | Each PE handles two rows for post and norm; the GEMM writes two token rows of statistics per PE. FP32 statistics are SUM-reduced by row, and each of the 80 owners retains coefficients [8,24] |
| FFN norm | Mixed BF16[8,5120] and gamma BF16[5120] | Each row uses the RMS over the complete hidden dimension; after normalization, each Core retains only its own H64 | Xffn BF16[8,64] directly serves as the local Gate K shard |

The Fn weight has logical shape `[24,20480]` and Host shape `[24,4,5120]`.
Each logical rank packs its 64 hidden columns as HF32-in-FP32 `[4,64,32]`, padding the last eight output columns.
Logical ranks index data shards. The Host assigns each rank to a physical Core, with 20 Cores per Device.

HC Post starts with the attention output times the post coefficient.
It accumulates residual streams 0–3 in order using FP32 fused multiply-add
and converts the result to BF16 before the FFN pre-mix.

For each pair of tokens, the kernel computes one K64 dot product per
stream and adds the four FP32 results in a balanced tree. Each statistics
owner widens the 80 FP32 contributions to FP64 during reduction and stores
the result in the original FP32 slot. The peer transfers and synchronization
sequence are unchanged. The coefficient calculation divides by the RMS
directly and rounds each sigmoid to FP32 after the division. This limits
rounding error in the post-mix factor before it scales the expert output.

Host BF16 inputs accept raw `uint16` bits or numeric values converted to BF16.
The coefficients, scale, bias and Fn inputs are cast to FP32 before encoding.
Before launch each rank receives its packed Fn, scales, bias, 64 gamma values,
Host activation shards and 80 ordered statistics endpoints in local SRAM.
The frame reserves 45,248 bytes plus 4,096 bytes for residual, 1,024 for attention
and 768 for coefficients when each is supplied by the Host or a remote producer.
A local resident input uses its original allocation directly. After all producer
Devices reach the Group barrier, four PEs transfer disjoint quarters of each
remote shard with `peer::copy_bytes`. A second barrier orders local computation
after those transfers. The statistics AllReduce operates on 1,024 bytes per rank.

The Simpler CPU reference runs Recipes HC Post and HC Pre, then applies standalone RMSNorm to the BF16 pre-mix output. HC Pre and RMSNorm use `1e-20` for RMS and Sinkhorn uses `1e-6`.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per rank | dtype | Logical rank |
| ------------------ | ----------------------- | ----- | ------------ |
| `post_z` | `[32, 64]` | bf16 | 0–79 |
| `xffn` | `[8, 64]` | bf16 | 0–79 |
| `ffn_coeff` | `[8, 24]` | fp32 | 0–79 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/hc_ffn/kernels/orchestration/deploy.py)
