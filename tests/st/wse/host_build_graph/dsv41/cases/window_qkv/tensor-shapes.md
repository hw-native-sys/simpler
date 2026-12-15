# Source tensor contract: window_qkv

The Host rounds original cos/sin to BF16 using round-to-nearest-even, then writes them into rotation in FP32 layout for shared use by Q, the window and WO inverse rotation. Standalone cases check Q per shard (atol=0.002, rtol=1/128) and kv_sum (atol=1e-5, rtol=1e-4), requiring zero out-of-tolerance elements and NRMS≤0.008. All 40 kv_sum replicas must agree, while MX codes and scales are compared exactly.

## Source 120-Core deployment

Q uses 64 Cores, each projecting one 512-dimensional head, with 128 columns per PE. Each of the 40 KV Cores holds K128, with four PEs partitioning N128; 40 partial sums of [8,512] are added and delivered to window normalization.

Standalone cases register `project_window_q` (ID 17, 64 blocks) and `project_window_kv` (ID 18, 40 blocks), with four PEs per block. Logical blocks 0–39 execute KV projection and reduction. The complete layer registers `hc_qa` (ID 16), `window_kv` (ID 18) and `window_q` (ID 17) in that order. The complete-layer KV task launches 120 blocks; logical blocks 80–119 execute projection and reduction.

The complete layer's `window_q` binds QA normalization, QR sharding and Q projection in one device argument block. Logical Cores 0–79 normalize and publish QR shards, and all 80 Cores participate in two platform Gathers. Cores 0–63 compute Q-B and RoPE after gathering the complete contiguous matrix and synchronizing within the Core. The complete layer's `window_kv` uses another device argument block to bind KV quantization, projection, reduction and cache postprocessing. Both branches read their own local copies from the same RoPE-coefficient binding.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Q projection and rotation | QR MX-FP8 [8,1280], E8M0 [8,40]; Wq MX-FP8 [32768,1280], with 40 K32 scales per row; cos/sin FP32 | Cores 0–63 each compute one head [8,512], with 128 columns per PE. Rotate the last 64 dimensions in pairs | query BF16 [8,64,512]; head h is written to logical block h for Q AllGatherV collection |
| KV shard gathering | RMSNorm output BF16 [8,5120], with [8,64] on each of the first 80 Cores | The complete layer creates a three-Core group for each KV Core r, gathering 1,024 B each from HC Cores 2r and 2r+1. Standalone cases initialize the two shards in the same order | Each Core's replica is arranged as [2,8,64], occupying 2 KiB per KV Core |
| KV quantization | Core r in the KV group reads its two adjacent local shards | Each PE uses one local MGATHER to assemble the 8 K32 groups of two tokens into one M32 Tile, finds the peak per row, encodes scales in the Tile, generates reciprocals and quantizes | Each Core produces E4M3 [8,128] and E8M0 [8,4] for KV projection |
| KV projection and SUM | Normalized input MX-FP8 [8,5120], E8M0 [8,160]; Wkv MX-FP8 [512,5120] | Ranks 0–39 in the KV group each take K128, with 128 output channels per PE across four PEs | Per-Core FP32[8,512] partial sum; 40-Core SUM, with each consumer Core reading the same rows and columns by position |

The complete layer executes AllGatherV separately after `rope_q`. Each FA Core gathers 1,024 B from each of 32 projection source Cores according to token and half-head group, assembling contiguous BF16 [32,512]. Each PE reads 8 heads. The indexing frontend reads QR codes and scale shards produced by normalization according to token, column and physical owner.

In complete-layer deployment, Core `80+r` consumes the two BF16 shards published by hc_qa, reads them in place, quantizes and projects them, then reduces across the last 40 Cores. KV results and rotation parameters on Cores 80–111 are delivered to window normalization.

## Projection reuse and synchronization

Each PE reuses the FP8 activations and E8M0 scales of each K128 panel for four N32 output tiles. Q processes 10 panels in order, retaining four FP32 accumulators in tile registers; the last 64 columns undergo RoPE before writeback. Each KV PE loads only one set of activations and scales.

Q gathering and KV quantization publish data within the Core using all four PEs before projection. KV projection writes by column and publishes all columns through intra-Core synchronization before SUM. After SUM, KV projection synchronizes all four PEs on Cores preparing cache in the same task, ensuring that local result rows have been fully written before cache reads. Complete-layer deployment assigns this synchronization to the first 32 KV blocks (80–111). The standalone KV case and complete-layer Cores 112–119 rely on Runtime task completion to deliver results.

The pinned version's common helpers still contain two exit barriers that could be simplified. KV `sum_inplace` performs a 40-Core lane synchronization before returning, while its local consumers already have the intra-Core synchronization or task-completion guarantees above. Upstream `hc_qa` `gather_rows` performs a three-Core-group lane synchronization before returning, while KV reads the gathered results only in the next task. Both sites can be revalidated after the platform supports skipping exit barriers by call site. Entry synchronization and the middle SUM synchronization still publish data needed by remote reads.

The following device final-state views are for the standalone case. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `query` | `[8, 512]` | bf16 | 0–63 |
| `kv_codes` | `[8, 128]` | u8 (E4M3 codes) | 0–39 |
| `kv_scales` | `[8, 4]` | u8 (E8M0 codes) | 0–39 |
| `kv_sum` | `[8, 512]` | fp32 | 0–39 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [MLA Prolog deployment](../../operators/mla_prolog/kernels/orchestration/deploy.py)

## Standalone task regression

Run the following commands separately in the baseline and candidate source directories. Pass the same pinned-platform `WSE_SIM_ROOT`, 120-Core `RT120` (runtime directory) and `SDK` to both runs; use a fresh absolute path for each `OUT`.

```bash
export OPENBLAS_NUM_THREADS=1
python examples/build/build.py dsv41/operators/window_qkv --blocks 120 \
    --runtime-manifest "$RT120/manifest.json" --toolchain "$SDK" --out "$OUT/application"
python tools/soc_sim.py run "$OUT/application/scenario.json" --all-cases \
    --host-threads 24 --timeout 3600 --out "$OUT/run"
```

In each side's `run/{synthetic,fixed_batch}/prepared-scenario.json`, check entries, IDs, block counts, PE counts and `owners` in `launch_plan.tasks`. Device, protocol and numerical checks in `verification.json` must all pass. Align logical blocks using the table above, check input and golden digests, then compare all four kinds of final-state tensors byte for byte. When using the `wse-remove-init-tasks` skill, set `COMPARE_FINAL` to the path of its `scripts/compare_final.py`:

```bash
for case in synthetic fixed_batch; do
    python "$COMPARE_FINAL" "$BASE_OUT/run/$case" "$CAND_OUT/run/$case" || exit 1
done
```

## WQ-B projection modes

Entry 17 uses the standard projection in the standalone operator, L0,
L2 and L3. Standalone L20, L24 and L25 and the resident chain compile
entry 17 with the compensated projection. Resident L25 selects entry 137
explicitly. Both compensated paths use the same TwoSum correction over
ten K128 panels before BF16 conversion and RoPE. The standard path adds
each panel result to the previous FP32 sum. KV uses a single panel in
both builds.
