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
stream and adds the four FP32 results in a balanced tree. Each PE widens its two rows of FP32 statistics to FP64 before the
80-Core butterfly AllReduce and rounds the result once into the original
FP32 slots. The order of summation follows the butterfly partners. The coefficient calculation divides by the RMS
directly and rounds each sigmoid to FP32 after the division. This limits
rounding error in the post-mix factor before it scales the expert output.

FFN RMSNorm reads the FP64 sum of squares directly from the AllReduce
output. Each PE computes the mean square, adds epsilon and takes the
reciprocal square root in FP64 tiles. It rounds the inverse RMS once to
FP32 before scaling the BF16 pre-mix and applying gamma. This avoids
intermediate rounding near BF16 midpoints and reuses the existing
AllReduce buffer and per-PE scratch.

Host BF16 inputs accept raw `uint16` bits or numeric values converted to BF16.
The coefficients, scale, bias and Fn inputs are cast to FP32 before encoding.
Before launch each rank receives its packed Fn, scales, bias, 64 gamma values,
and Host activation shards. C++ orchestration builds one 3,204-byte table per Core. It contains
the local rank, 80 ordered Device and Core pairs and 80 complete buffer records. The frame reserves
38,976 bytes for fixed inputs and outputs. Host inputs add 4,096 bytes for
residual, 1,024 for attention and 768 for coefficients when present.
Local resident inputs use their original allocations.

Each K234 Block takes the weight region as input, the workspace as INOUT
and three activation inputs. It publishes separate `post_z` (4096 bytes),
`xffn` (1024 bytes) and `ffn_coeff` (768 bytes) outputs. Draft uses slices
of the same physical Core windows for these outputs and the downstream
K238 and K136 inputs.

Each rank needs a 64-byte workspace header. Statistics, scratch for computation,
pre-normalization values and AllReduce resources occupy 15,680 bytes.
C++ orchestration reserves another 5,888 bytes for three remote input slots,
bringing the total to 21,632 bytes. The kernel receives the rank, Group ID
and a mask selecting which slots to fill. Local inputs are read directly.
Each Device launches 20 Blocks.
Each owner reads its remote inputs before computing. After all threads finish widening their rows, one thread per Core issues
a single AllReduce over 2,048 bytes of FP64 statistics across 80 Cores.
All threads wait for the result before converting their rows back to FP32.

The Simpler CPU reference runs Recipes HC Post and HC Pre, then applies standalone RMSNorm to the BF16 pre-mix output. HC Pre and RMSNorm use `1e-20` for RMS and Sinkhorn uses `1e-6`.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per rank | dtype | Logical rank |
| ------------------ | ----------------------- | ----- | ------------ |
| `post_z` | `[32, 64]` | bf16 | 0–79 |
| `xffn` | `[8, 64]` | bf16 | 0–79 |
| `ffn_coeff` | `[8, 24]` | fp32 | 0–79 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/hc_ffn/kernels/orchestration/deploy.py)
