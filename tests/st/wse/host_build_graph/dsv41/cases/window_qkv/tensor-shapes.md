# Source tensor contract: window_qkv

The Host rounds original cos/sin to BF16 using round-to-nearest-even, then writes them into rotation in FP32 layout for shared use by Q, the window and WO inverse rotation. Standalone cases check Q per shard (atol=0.002, rtol=1/128) and kv_sum (atol=1e-5, rtol=1e-4), requiring zero out-of-tolerance elements and NRMS≤0.008. All 40 kv_sum replicas must agree, while MX codes and scales are compared exactly.

## Source 120-Core deployment

Q uses 64 Cores, each projecting one 512-dimensional head, with 128 columns per PE. Each of the 40 KV Cores holds K128, with four PEs partitioning N128; 40 partial sums of [8,512] are added and delivered to window normalization.

Standalone cases register `project_window_q` (ID 17, 64 blocks) and `project_window_kv` (ID 18, 40 blocks), with four PEs per block. Logical blocks 0–39 execute KV projection and reduction. The complete layer registers `hc_qa` (ID 16), `window_kv` (ID 18) and `window_q` (ID 17) in that order. The complete-layer KV task launches 120 blocks; logical blocks 80–119 execute projection and reduction.

Source revision `3523b69` builds standalone ID 17 with
`DSV41_WQ_B_COMPENSATED`. The L20, L24 and L25 layer builds enable the same
compensated Wq_b accumulation.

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

## Source projection reuse and synchronization

Each PE reuses the FP8 activations and E8M0 scales of each K128 panel for four N32 output tiles. Q processes 10 panels in order, retaining four FP32 accumulators in tile registers; the last 64 columns undergo RoPE before writeback. Each KV PE loads only one set of activations and scales.

Q gathering and KV quantization publish data within the Core using all four PEs before projection. KV projection writes by column and publishes all columns through intra-Core synchronization before SUM. After SUM, KV projection synchronizes all four PEs on Cores preparing cache in the same task, ensuring that local result rows have been fully written before cache reads. Complete-layer deployment assigns this synchronization to the first 32 KV blocks (80–111). The standalone KV case and complete-layer Cores 112–119 rely on Runtime task completion to deliver results.

The following device final-state views are for the standalone case. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `query` | `[8, 512]` | bf16 | 0–63 |
| `kv_codes` | `[8, 128]` | u8 (E4M3 codes) | 0–39 |
| `kv_scales` | `[8, 4]` | u8 (E8M0 codes) | 0–39 |
| `kv_sum` | `[8, 512]` | fp32 | 0–39 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [MLA Prolog deployment](../../operators/mla_prolog/kernels/orchestration/deploy.py)

## Simpler WSE placement and validation

| Entry | Rank | Device-list index | Local Core |
| ----- | ---- | ----------------- | ---------- |
| Compensated Q 137 (standalone default) or Q 17 | 0–63 | rank % 4 | rank // 4 |
| Standalone KV 18 (default) | 0–39 | rank % 4 | 20 + rank // 4 |
| MLA Prolog KV 18 (default) | 0–39 | rank % 4 | 20 + rank // 4 |
| MLA Prolog cache preparation 20 | 0–31 | rank % 4 | 20 + rank // 4 |

The table shows default Core IDs. Deployment can use an ordered per-Device
Core list for each projection. Host SRAM endpoints and the native placement
and KV Group members use that same list. MLA takes the first 16 QA/HC blocks
for Q and the first eight KV blocks for cache preparation. The lists preserve
logical shard order when physical placement changes.

MLA Prolog uses a single grouped submission. The binding checks that QA and KV occupy disjoint Core sets on each Device. After HC completes, each reticle schedules 20 QA Norm Cores and 10 KV projection Cores at the same calendar tick. A Device Group barrier makes both results visible across the die. QR code and scale gathers feed Q projection while KV reduction runs on its own Cores. Another barrier protects the reduced stripes before the KV gather. Cache preparation finishes before the final barrier and replica exchange.

Q and KV bind disjoint SRAM views. KV synchronizes its four PEs after local
quantization and again after projection. Each PE then publishes its own
128-column stripe through the common transport. The cross-Device reduction
and gather each wait for the preceding grouped task. The KV PEs synchronize at
the end of gather. Cache preparation waits for gather completion and reads the
first 32 local KV result views directly.

### Arithmetic and regression checks

The source Q projection uses `TMATMUL_MX_ACC`. Its model, SuperScalarModel
`34c11013`, computes each K128 panel from zero and then adds the previous
accumulator. PTO-ISA `b226bae3` initializes the panel FMA with the previous
accumulator. The native Q kernel computes each panel with `TMATMUL_MX` and adds
it with `TADD` at the source panel boundary. Mode 137 uses the existing TwoSum
path. Mode 18 uses one K128 panel per rank and preserves the FP32 reduction order.

The independent test runs both original cases through the default compensated
entry and also runs the synthetic case with explicitly uncompensated Q.
It poisons the output and published partial buffers before replay, then checks
precision with finite inputs. With chip swimlanes enabled, each replay also
checks that all three KV stages execute on
Cores 20–29 on every reticle.

Run the independent projection and cache cases and the MLA composition with
aligned four-Device allocations. The same command accepts `--device 4-7` to
exercise the nonzero shared-GM domain.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/{window_qkv,window_cache,mla_prolog} \
    --platform wsesim --runtime host_build_graph --device 0-3 --require-pto-isa --manual include
```

## WQ-B projection modes

Entry 17 always runs the standard projection and adds each K128 panel
to the previous FP32 sum. Entry 137 always runs the TwoSum compensated
projection over the ten panels before BF16 conversion and RoPE. L0, L2,
and L3 select entry 17. L20, L24, L25, and the resident chain select
entry 137, which is also the standalone default. Entry 18 runs KV with
one K128 panel per rank.
