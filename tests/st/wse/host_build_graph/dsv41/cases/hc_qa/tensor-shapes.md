# Source tensor contract: hc_qa (D80–D83)

The [normalization stage](../../operators/hc_qa/kernels/incore/norm.cpp) and [projection stage](../../operators/hc_qa/kernels/incore/kernel.cpp) share the [HC QA deployment](../../operators/hc_qa/kernels/orchestration/deploy.h). The [case](application.py) checks the results against the [CPU reference](golden.py).

The independent program and MLA Prolog use the same normalization and QA projection stages. MLA consumes the normalized shards as soon as they are ready.

## Core partitioning

In the 144-Core runtime, logical blocks 0–79 execute D80–D84, with 4 PEs per block. Block `r` uses region `r % 4` and entry `r // 4` in its ordered Core list. Logical block `r` owns hidden-dimension shard `Hᵣ = [64r, 64(r+1))`, covering all 8 tokens and 4 residual branches. The program accepts complete `X [8,4,5120]` and the kernel loads each Core’s `X [8,4,64]` in `[token, residual branch, local hidden channel]` order. Quantization scales are partitioned along the same hidden axis; block `r` corresponds to global MX32 groups `2r` and `2r+1`.

## Operator inputs and outputs

| Compute stage | Global logical input → output | Effective per-Core input → output |
| ------------- | ----------------------------- | --------------------------------- |
| D80 `hc_pre_attn` | **Input** BF16 `X [8,4,5120]`, FP32 `Pre [8,4]`, `Fn [24,4,5120]`, `Scale [3]`, `Base [24]`.; **Output** BF16 `Y [8,5120]`. After coefficient projection and squared-sum reduction, `finalize` writes FP32 `AttnPre [8,4]`, `Post [8,4]`, `Comb [8,4,4]`. | **Input** BF16 `X [8,4,64]`, local `Fn [24,4,64]` (logical FP32), and FP32 copies of `Pre [8,4]`, `Scale [3]`, `Base [24]`.; **Output** BF16 `y [8,64]`, FP32 coefficient-projection partial sums `[8,24]`, and squared sums `[8]` each for `X` and `y`. After finalization, each Core holds complete FP32 `coefficients [8,24]`. |
| D81 `pre_attn_norm` | **Input** BF16 `Y [8,5120]`, `Gamma [5120]`, FP32 full-row `SumSq [8]`.; **Output** BF16 `Xnorm [8,5120]`. | **Input** BF16 `y [8,64]`, `gamma [64]`, reduced FP32 `SumSq [8]`.; **Output** BF16 `norm [8,64]`. The denominator is `sqrt(SumSq / 5120 + rms_epsilon)` and uses statistics over all 5120 columns. |
| D82 `quant_q` | **Input** BF16 `Xnorm [8,5120]`.; **Output** E4M3FN `Xq [8,5120]`, E8M0 `X_scale [8,160]`. | **Input** BF16 `norm [8,64]` rounded by D81.; **Output** E4M3FN `q [8,64]`, E8M0 `qscale [8,2]`, with two MX32 groups per row. |
| D83 `wq_a` | **Input** E4M3FN `Xq [8,5120]`, `Wqa [1280,5120]`, E8M0 `X_scale [8,160]`, `Wqa_scale [1280,160]`.; **Output** FP32 `QA_part [80,8,1280]`, whose first axis is the contributing Core. After D84 aggregation, deliver BF16 `QA [8,1280]`. | **Input** E4M3FN `q [8,64]`, `Wqa [1280,64]`, E8M0 `qscale [8,2]`, `Wqa_scale [1280,2]`.; **Output** FP32 `QA_part [8,1280]`, covering all output channels. After D84 and finalization, each Core receives a complete copy of BF16 `qa [8,1280]`. |

D80 HC Pre and D81 RMSNorm in L1 and L14 use `1e-20`, matching the DeepSeek-V4.1-Flash model configuration used by CANN Recipes.
In standalone runs, D80 HC Pre also uses `1e-20`. D81 RMSNorm uses `1e-6`, which the standalone Recipes replay passes explicitly.

### PE partitioning, layout and reduction

- **D80** mixing and squared sums are partitioned by token. PE `p` handles rows `2p` and `2p+1`. Coefficient projection instead partitions by residual branch. Each PE loads its branch's eight input rows once and reuses them for three N16 weight panels. Flattened `Fn [24,4,5120]` corresponds to `[24,20480]` in the deployment table. Weights are first rounded to HF32, then split into BF16 high parts and remainders, stored per Core as `[4,64,3,2,8]` (residual branch,K,N16 panel,high part/remainder,coefficient). Each PE first adds two 8×8 FP32 subblocks, then publishes its panel to a SharedTile with masked TMOV. All four PEs read the panels into local Tiles and add them in PE order 0–3. Each block has 256 B of valid data, carried in a 1 KiB M32 tile. PE `p` masks writes to only the eight coefficients in rows `2p,2p+1`. Three panels cover 24 columns.
- **D80 statistics**. In each FP32 `statistics` row, slots 0–23 hold coefficient partial sums. Slots 24 and 25 hold squared sums of `X` and BF16 `y`, respectively. PE `p` works on rows `2p` and `2p+1` with a stride of 32 FP32 elements. All 80 participants collect the `[8,32]` FP32 buffer (`1,024 B`) onto logical rank 0 via `wse::gather(80, 1,024 B)`, rank 0 sums all 80 contributions in ascending FP32 rank order, and `wse::broadcast(80, 1,024 B)` distributes the result (preserving the exact `wse_mhc=True` FP32 order). Slots 26–31 remain unused padding. The BF16 `y` remains local.
- **D81/D82** execute consecutively. Each PE handles two tokens and two contiguous 32-column Tiles per row. D81 scales in FP32 and multiplies by Gamma, then rounds to BF16 and writes `norm`. D82 uses that same BF16 Tile to compute E8M0 scales and E4M3FN codes, writing both downstream fields and D83 activation panels.
- **D83** partitions input dimension K across 80 Cores, with K64 per Core. The four PEs synchronize within the Core after publishing A panels. Within the Core, output dimension N is partitioned: PE `p` reads the shared 8 activation rows and computes 320 contiguous output channels `[320p,320(p+1))`, processing 10 N32 panels in order and reusing activation-code and scale Tiles loaded before the loop. The FP32 [8,32] accumulator is written directly to packed with a row stride of 1280. `wqa` is arranged as `[40,64,32]`, with axes N panel,effective K,output column within panel. Per-Core logical `wscale [1280,2]` corresponds to two local K32 groups and is encoded at deployment as E8M0 panels `[40,32,4]`. Each channel in a panel stores `[s0,s1,127,127]`, with 128 contiguous B per panel. The projection kernel loads `wscale` as two bytes per output channel, then writes the scale pair and its two neutral padding bytes in separate Tiles.
- **Cube staging**. The first 1024 bytes of `cube_a` are shared activations `[8,128]`, followed by 4 weight panels ordered by PE, each `[128,32]`. `cube_as` stores only 32 B of activation scales `[8,4]`. The effective K of activation and weight panels is the first 64 elements; the remaining 64 elements use zero codes, and the last two scales use E8M0 unit-scale byte `127`.
- **D84 and finalization**. After column-wise writes to `packed`, the four PEs drain their writes and enter the Group barrier in the AllReduce for two rows per PE, summing 80 FP32 partial sums `packed [8,1280]` (`40,960 B`) in place via `wse::allreduce<float>(80, SUM)`. `finalize` rounds reduced QA to BF16 for two rows per PE and writes coefficients per row as `[AttnPre(4),Post(4),Comb(16)]`, with `Comb` in row-major order. Each PE's two 4×4 FP32 matrices total 128 B and occupy the upper and lower 16 rows of an M32 tile; the four terms within each row and column are added in original order. 20 normalization rounds execute in registers.

## Simpler deployment

Logical rank `r` uses physical Core `cores[r % 4][r // 4]`. The default lists contain the first 20 Cores of each of the four regions on one Device. Deployment uses the same ordered Core list for SRAM binding, task placement and Group members. The Device schedules two 80-Block tasks. `deploy_norm()` submits kernel 201 for local preparation, `wse::gather(80)` + ascending FP32 sum + `wse::broadcast(80)` statistics reduction, normalization and quantization. `deploy_projection()` submits kernel 1 for QA projection, `wse::allreduce<float>(80, SUM)` reduction and finalization. After HC Norm, MLA schedules QA Projection and Hidden Gather in parallel:

```text
K201 → K1
     ↘ K229 → K18
```

K1 occupies the 20 QA Cores and K229 occupies the disjoint 10 KV Cores in each region. KV Projection waits for Hidden Gather. K201 closes its 80-Core Group so every remote BF16 NORM shard is visible before K229 reads it. Both reductions use the shared in-place AllReduce on the 80 SRAM endpoints registered during Host preparation.

[Native arena layout](../../operators/hc_qa/kernels/orchestration/layout.py) · [Native deployment](../../operators/hc_qa/kernels/orchestration/deploy.py)

## Source SRAM writes and handoff

The table below lists Simpler arena offsets for the default standalone case; composed or prebound inputs follow bindings exported by deployment. Offsets start at each Core’s allocated arena base. Fields have the same intra-Core offsets on the physical Cores corresponding to logical blocks 0–79, with valid data in row-major order.

| Field | Per-Core shape and type | Starting byte offset | Bytes | Subsequent reads |
| ----- | ----------------------- | -------------------: | ----: | ---------------- |
| x | BF16 `[8,4,64]` | 0x0 | 4096 | D80,hc_ffn |
| y | BF16 `[8,64]` | 0x2c5c0 | 1024 | D81 |
| norm | BF16 `[8,64]` | 0x2c9c0 | 1024 | D82 uses the corresponding BF16 Tile |
| statistics | FP32 `[8,26]` with row stride 32 | 0x2cdc0 | 1024 reserved, 832 active | Statistics reduction, D81 (slot 25), coefficient finalization (slots 0–24) |
| packed | FP32 `[8,1280]` | 0x2d1c0 | 40960 | D84,QA finalization |
| q | E4M3FN `[8,64]` | 0x371c0 | 512 | D83 uses the corresponding Cube panel |
| qscale | E8M0 `[8,2]` | 0x373c0 | 16 | D83 uses the corresponding Cube panel |
| coefficients | FP32 `[8,24]` | 0x37400 | 768 | hc_ffn reads the local copy |
| qa | BF16 `[8,1280]` | 0x37700 | 20480 | qa_norm selects one complete row from each source Core and computes RMSNorm |

Each HC Core has a 265536-byte frame followed by a 344064-byte collective workspace (total 609600 B, holding `Table<80>` entries for statistics Gather/Broadcast and `packed` AllReduce, notification counters, input exchange plans, and 327680 B scratch/destination staging). Host initialization pads the K64 projection panels to K128 and supplies neutral scale exponents. The last panel of each PE shares the observed Cube input layout.

The complete layer directly binds HC norm, residuals and coefficients. QA source Cores directly produce K128 codes and four scales; Indexer consumes them at the producer Cores' actual addresses. [QA shards](../qa_norm/tensor-shapes.md) · [FFN residual reads](../hc_ffn/tensor-shapes.md)

## Standalone cases

`sharded` validates numerical results on 80 Cores with fixed inputs. `boundary` adds zero rows, MX32 rounding and scale boundaries, and effective K columns on the last Core. Both cases check `y`, `norm`, `coefficients` and `qa`, recompute `q` and `qscale` from the independent CPU reference's BF16 `norm`, and compare them byte for byte. Observed views of codes and scales use U8; `cube_a` and `cube_as` are exported as U8 `[1,17408]` and `[1,32]`, respectively, to check valid activations and K128 padding.

The CPU QA reference accumulates decoded MX dot products in FP64 and
rounds once to FP32 before BF16 conversion, as in the WO reference.

## Output HC normalization

[The output head](../../operators/hc_qa/kernels/incore/head.cpp) runs on the
same 80 interleaved owners. K253 takes separate input views for BF16 X[8,4,64],
FP32 pre_mix[8,4] and BF16 gamma[64]. Each PE owns two rows. The shared HC
math multiplies the four BF16 streams by the FP32 coefficients, adds in
stream order, then rounds the sum h to BF16. The output head skips the
coefficient projection, activation quantization and QA projection.

Each Core produces FP32 SumSq[8] from its h shard. PE 0 issues AllGather
over all 80 Cores. Each PE adds the returned contributions for its two rows
in hidden-rank order. Flash RMSNorm covers all 5120 columns with epsilon
1e-20. The local BF16 h[8,64] and z[8,64] are two independent OUT views.
Draft explicitly writes zero to row 7 of both outputs and contributes zero
to SumSq[7]. All PEs participate in Block barriers. Only the private statistics
workspace is INOUT. K255 reads the 80 z shards after K253 completes.

[The distribution task](../../operators/hc_qa/kernels/incore/distribute.cpp)
uses AllGatherV to deliver z to every [LM owner](../layers/lm_head/tensor-shapes.md).
