# Standalone MLA Prolog

Run the entire eight-token operator on four aligned WSE Devices from the repository root.
The test creates its own fixtures and requires no predecessor layer.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/mla_prolog \
    --platform wsesim --runtime host_build_graph --device 0-3 --require-pto-isa --manual include
```

[application.py](application.py) declares the cases, build and deployment entries and
the `operator_precision` final check. [test_mla_prolog.py](test_mla_prolog.py) runs
the [native program](../../operators/mla_prolog/program.py) twice on the same binding
and records precision, placement and replay count in `validation.json`.
Pass `--enable-chip-swimlane 2` to check per-PE dispatch and parallel QA/KV placement.

| Case | Coverage |
| ---- | -------- |
| `component_chain` | Standard WQ-B projection, entry 17 |
| `compensated_component_chain` | Compensated WQ-B projection, entry 137 |
| `duplicate_window_slots` | Tokens 0 and 7 both target slot 17. Token 7 supplies the final record. |
| `swapped_cores` | Permuted QA and KV placements on the first Device with unchanged logical ranks |

The separate `test_changed_input_rebind` rotates the residual and mixing inputs by one token.
It prepares the same SRAM layout on the original Worker, reuses the compiled handle,
and checks all 17 outputs against the CPU reference and a fresh Worker.
Every invocation checks the captured dependencies. KV projection and cache preparation
remain independent of QA and query computation. The full-die gathers can wait for
both branches because they reuse the same Cores.

## Inputs and reference

[golden.py](golden.py) starts from BF16 residuals `[8, 4, 5120]`, FP32 mixing inputs,
weights and normalization parameters generated with seed 41080. The
[shared fixtures](../common/golden/generated_inputs.py) supply the two projections,
RoPE angles, KV normalization weights and initial window. All CPU stages consume
CPU results. QA normalization uses ordered K64 projection sums for the QR bytes.
The standalone HC and QA RMS epsilon is `1e-6` and the window RMS epsilon is `1e-20`.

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
