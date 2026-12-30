# Source tensor contract: window_qkv

The Host rounds original cos/sin to BF16 using round-to-nearest-even, then writes them into rotation in FP32 layout for shared use by Q, the window and WO inverse rotation. Standalone cases check Q per shard (atol=0.002, rtol=1/128) and kv_sum (atol=1e-5, rtol=1e-4), requiring zero out-of-tolerance elements and NRMS≤0.008. All 40 kv_sum replicas must agree, while MX codes and scales are compared exactly.

## Source 120-Core deployment

Q uses 64 Cores, each projecting one 512-dimensional head, with 128 columns per PE. Each of the 40 KV Cores holds K128, with four PEs partitioning N128; 40 partial sums of [8,512] are added and delivered to window normalization.

The standalone and MLA entries share [Q and KV deployment](../../operators/window_qkv/kernels/orchestration/deploy.h). One Device runs a 64-Block Q task and a 40-Block KV task across four reticles. A local 1600-byte table on each KV Core identifies all 40 partial-sum views before launch. Kernel 18 loads its operands, quantizes, projects and performs the ordered Reduce and Gather in one task.

Draft history uses the same K18 projection and reduction without a Q task.
Each K18 Block has an explicit 2048-byte hidden input matching the K231
receiver output. The history projection subcall has 40 writable KV frames, 40 read-only peer tables, a Group ID
and five packed physical Core words. A full QKV call adds 64 Q frames,
the Q projection selector and eight placement words. Per-layer weights are
shared by both calls. Distinct RoPE tables select history and query positions.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Q projection and rotation | QR MX-FP8 [8,1280], E8M0 [8,40]; Wq MX-FP8 [32768,1280], with 40 K32 scales per row; cos/sin FP32 | Cores 0–63 each compute one head [8,512], with 128 columns per PE. Rotate the last 64 dimensions in pairs | query BF16 [8,64,512]; head h is written to logical block h for MLA Prolog K216 (`16×wse::gather(4) → 2×wse::alltoall(8) → 16×wse::broadcast(5/6)`) collection |
| KV shard gathering | RMSNorm output BF16 [8,5120], with [8,64] on each of the first 80 Cores | The MLA hidden delivery gathers 1,024 B each from HC Cores 2r and 2r+1 for KV owner r. Standalone cases initialize the two shards in the same order | Each Core's replica is arranged as [2,8,64], occupying 2 KiB per KV Core |
| KV quantization | Core r in the KV group reads its two adjacent local shards | Each PE uses one local MGATHER to assemble the 8 K32 groups of two tokens into one M32 Tile, finds the peak per row, encodes scales in the Tile, generates reciprocals and quantizes | Each Core produces E4M3 [8,128] and E8M0 [8,4] for KV projection |
| KV projection and SUM | Normalized input MX-FP8 [8,5120], E8M0 [8,160]; Wkv MX-FP8 [512,5120] | Ranks 0–39 in the KV group each take K128, with 128 output channels per PE across four PEs | Per-Core FP32[8,512] partial sum; 40-Core SUM, with each consumer Core reading the same rows and columns by position |

The complete layer executes MLA Prolog K216 (`16×wse::gather(4) → 2×wse::alltoall(8) → 16×wse::broadcast(5/6)`) separately after `rope_q`. Each FA Core receives 1,024 B from each of 32 projection source Cores according to token and half-head group, assembling contiguous BF16 [32,512]. Each PE reads 8 heads. The indexing frontend reads QR codes and scale shards produced by normalization according to token, column and physical owner.

In complete-layer deployment, Core `80+r` consumes the two BF16 shards published by hc_qa, reads them in place, quantizes and projects them, then reduces across the last 40 Cores. KV results and rotation parameters on Cores 80–111 are delivered to window normalization.

## Source projection reuse and synchronization

Each PE reuses the FP8 activations and E8M0 scales of each K128 panel for four N32 output tiles. Q processes 10 panels in order, retaining four FP32 accumulators in tile registers; the last 64 columns undergo RoPE before writeback. Each KV PE loads only one set of activations and scales.

KV quantization uses a Block barrier before projection. Each PE drains its projected columns before entering the 40-rank `wse::allreduce<float>(..., SUM)`. The collective completes before any cache consumer reads the result.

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

After HC normalization, MLA delivers the hidden shards to the KV owners. QA projection and KV projection then run on disjoint Cores. QA Norm waits for QA projection. QR collection waits for QA Norm, then the Q projection uses the gathered codes and scales in place. Cache preparation depends only on the KV result and reads the first 32 local KV result views directly.

### Arithmetic and regression checks

The source Q projection uses `TMATMUL_MX_ACC`. Its model, SuperScalarModel
`34c11013`, computes each K128 panel from zero and then adds the previous
accumulator. PTO-ISA `b226bae3` initializes the panel FMA with the previous
accumulator. The native Q kernel computes each panel with `TMATMUL_MX` and adds
it with `TADD` at the source panel boundary. Mode 137 uses the existing TwoSum
path. Mode 18 uses one K128 panel per rank and preserves the FP32 reduction order.

Run the independent projection and cache cases and the MLA composition
on one Device. The MLA case checks the independence of the QA/Query and
KV branches using the recorded dependencies.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/{window_qkv,window_cache,mla_prolog} \
    --platform wsesim --runtime host_build_graph --device 0 --max-parallel 1 --require-pto-isa --manual include
```

## WQ-B projection modes

Entry 17 always runs the standard projection and adds each K128 panel
to the previous FP32 sum. Entry 137 always runs the TwoSum compensated
projection over the ten panels before BF16 conversion and RoPE. L0, L2,
and L3 select entry 17. L20, L24, L25, and the resident chain select
entry 137, which is also the standalone default. Entry 18 runs KV with
one K128 panel per rank.
