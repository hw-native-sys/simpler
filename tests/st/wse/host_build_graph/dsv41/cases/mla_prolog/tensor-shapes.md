# Standalone MLA Prolog

Run the entire eight-token operator on one WSE Device from the repository root.
The test creates its own fixtures and requires no predecessor layer.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/mla_prolog/test_mla_prolog.py \
    --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --require-pto-isa --manual include
```

[The system test](test_mla_prolog.py) runs the component
chain and checks the outputs against the original reference. It reads the
actual 120-Core calendar and verifies that KV projection and cache
preparation stay independent of QA and Query computation. Shared gathers
can wait for both branches at their consumption points.

## Inputs and reference

[golden.py](golden.py) starts from BF16 residuals `[8, 4, 5120]`, FP32 mixing inputs,
weights and normalization parameters generated with seed 41080. The
[shared fixtures](../common/golden/generated_inputs.py) supply the two projections,
RoPE angles, KV normalization weights and initial window. All CPU stages consume
CPU results. QA normalization uses ordered K64 projection sums for the QR bytes.
The standalone HC and QA RMS epsilon is `1e-6` and the window RMS epsilon is `1e-20`.

## Draft incremental history

The dedicated entry accepts normalized BF16 C[8,5120] and one layer's
projection, RoPE, gamma and cache. The graph is K231 → K18 → K20 → K221.
Each K231 source Core issues WSE AllToAllV with one 1024-byte H64 shard.
Source `2r` writes offset 0 and `2r+1` writes offset 1024 into receiver
`r`'s K128 input. Every offset is relative to the actual physical Core window.
Each of the 40 receivers waits for 2048 remote bytes and publishes the
complete output view as a K18 input. The history branch computes no queries.
K221 writes the accepted prefix into 80 resident windows. The query branch
uses K229 for hidden delivery and appends seven temporary records to the
same windows in the same graph. Draft RMSNorm uses `1e-20` and mHC mixing
uses `1e-6`.

## Resident outputs

The [deployment](../../operators/mla_prolog/kernels/orchestration/deploy.py) schedules
K1 from K201 and K229 from K201. Hidden delivery runs on the 10 KV Cores per Device
and gathers two QA NORM shards. QA Projection occupies the disjoint 20-Core QA
group while KV Projection consumes the gathered Hidden. K201 closes its 80-Core
Group so remote BF16 NORM shards are visible before K229 reads them. Logical rank `r` selects Device index `r % 4` and entry
`r // 4` in that Device's ordered Core list. The final two outputs use the
[FA owner groups](../../common/topology.py) directly.

| Views | Owners | Shape per owner | Comparison |
| ----- | -----: | --------------- | ---------- |
| `y`, `norm` | 80 | BF16 `[8, 64]` | Reconstructed hidden vectors under HC and RMS rules |
| `q`, `qscale` | 80 | U8 `[8, 64]`, `[8, 2]` | Exact activation codes and scales |
| `qa`, `coefficients` | 80 | BF16 `[8, 1280]`, FP32 `[8, 24]` | HC rules and identical replicas |
| `qr_codes`, `qr_scale_shards` | 80 | U8 `[128]`, `[4]` | Ten exact shard pairs per token |
| `qr_input`, `qr_scales` | 64 | U8 `[8, 1280]`, `[8, 40]` | Exact gathered QR on each Q projection Core |
| `projected_query` | 64 | BF16 `[8, 512]` | All heads under QKV rules |
| `kv_codes`, `kv_scales` | 40 | U8 `[8, 128]`, `[8, 4]` | Exact KV projection inputs |
| `kv_sum` | 40 | FP32 `[8, 512]` | KV accumulator rule and identical replicas |
| `kv_shards` | 32 | U8 `[136]` | 128 codes and four BF16 scales per shard before slot updates |
| `query` | 80 | BF16 `[32, 512]` | Five copies of each token's half of the heads under QKV rules |
| `window` | 80 | U8 `[256, 544]` | Exact window including untouched slots, plus decoded payload and scale checks |

For a composed Query placement, the 16 Query Blocks may use any 16 members of
that Device's 20-Core QA cohort. QR delivery places these receivers first and
keeps the other four members for synchronization. Each of its 64 tables has
80 ordered QR entries. Each KV receiver's Hidden table holds just the two
consecutive K64 shards it consumes. A compact Query table holds its own
half's 32 projected heads in head order.

The duplicate-slot regression flips one bit in a copy of token 0's first KV
shard after readback. The final windows remain unchanged. The final check must
report the damaged shard.
