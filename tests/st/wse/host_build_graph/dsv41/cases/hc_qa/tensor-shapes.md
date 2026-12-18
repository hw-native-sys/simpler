# Source tensor contract: hc_qa (D80–D83)

The source device compute entry is in `hc_qa/kernel.cpp`; Host sharding is bound by `mla_prolog/deploy.py`. The case directory's `application.py` declares build, run and acceptance entries; `golden.py` generates logical inputs and computes the CPU reference. [Device entry](../../operators/hc_qa/kernels/incore/kernel.cpp) · [Host deployment](../../operators/mla_prolog/kernels/orchestration/deploy.py) · [Case entry](application.py) · [Numerical reference](golden.py)

In wse-kernel-lib, the standalone case launches one 80-Core × 4-PE task as ID 1 `hc_qa_sharded`. The complete layer's ID 16 `hc_qa` reuses the same two compute functions, delivering every pair of HC shards to one KV Core when `norm` is ready.

## Core partitioning

In the 120-Core Runtime, logical blocks 0–79 execute D80–D84, with 4 PEs per block. They map to physical Cores 0–79 by default; when `owners` is specified, use the `owners[r]` mapping. Logical block `r` owns hidden-dimension shard `Hᵣ = [64r, 64(r+1))`, covering all 8 tokens and 4 residual branches. The Host receives complete `X [8,4,5120]` and writes each Core's `X [8,4,64]` in `[token, residual branch, local hidden channel]` order. Quantization scales are partitioned along the same hidden axis; block `r` corresponds to global MX32 groups `2r` and `2r+1`.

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

- **D80** mixing and squared sums are partitioned by token; PE `p` handles rows `2p` and `2p+1`. Coefficient projection instead partitions by residual branch; each PE loads its branch's eight input rows once and reuses them for three N16 weight panels. Flattened `Fn [24,4,5120]` corresponds to `[24,20480]` in the deployment table. Weights are first rounded to HF32, then split into BF16 high parts and remainders, stored per Core as `[4,64,3,2,8]` (residual branch,K,N16 panel,high part/remainder,coefficient). Each PE first adds two 8×8 FP32 subblocks, then publishes its panel to a SharedTile with masked TMOV. All four PEs read the panels into local Tiles and add them in PE order 0–3. Each block has 256 B of valid data, carried in a 1 KiB M32 tile. PE `p` masks writes to only the eight coefficients in rows `2p,2p+1`; three panels cover 24 columns. In each FP32 `statistics [8,32]` row, slots 0–23 hold coefficient partial sums, slots 24 and 25 hold squared sums of `X` and BF16 `y`, respectively, and slots 26–31 are padding. Each PE uses platform AllReduce for an 80-Core SUM of these 32 slots; `y` remains local.
- **D81/D82** execute consecutively. Each PE handles two tokens and two contiguous 32-column Tiles per row. D81 scales in FP32 and multiplies by Gamma, then rounds to BF16 and writes `norm`. D82 uses that same BF16 Tile to compute E8M0 scales and E4M3FN codes, writing both downstream fields and D83 activation panels.
- **D83** partitions input dimension K across 80 Cores, with K64 per Core. The four PEs synchronize within the Core after publishing A panels. Within the Core, output dimension N is partitioned: PE `p` reads the shared 8 activation rows and computes 320 contiguous output channels `[320p,320(p+1))`, processing 10 N32 panels in order and reusing activation-code and scale Tiles loaded before the loop. The FP32 [8,32] accumulator is written directly to packed with a row stride of 1280. `wqa` is arranged as `[40,64,32]`, with axes N panel,effective K,output column within panel. Per-Core logical `wscale [1280,2]` corresponds to two local K32 groups and is encoded at deployment as E8M0 panels `[40,32,4]`. Each channel in a panel stores `[s0,s1,127,127]`, with 128 contiguous B per panel. Prebound weights must provide this physical encoding, with `fn` 24,576 B and `wscale` 5,120 B per Core.
- **Cube staging**. The first 1024 bytes of `cube_a` are shared activations `[8,128]`, followed by 4 weight panels ordered by PE, each `[128,32]`. `cube_as` stores only 32 B of activation scales `[8,4]`. The effective K of activation and weight panels is the first 64 elements; the remaining 64 elements use zero codes, and the last two scales use E8M0 unit-scale byte `127`.
- **D84 and finalization**. After column-wise writes to `packed`, the four PEs synchronize within the Core, then invoke platform AllReduce for two rows per PE, summing 80 FP32 partial sums `packed [8,1280]` in place. `finalize` rounds reduced QA to BF16 for two rows per PE and writes coefficients per row as `[AttnPre(4),Post(4),Comb(16)]`, with `Comb` in row-major order. Each PE's two 4×4 FP32 matrices total 128 B and occupy the upper and lower 16 rows of an M32 tile; the four terms within each row and column are added in original order. 20 normalization rounds execute in registers.

## Simpler deployment

Logical rank `r` uses child `r % 4` and physical Core `cores[r % 4][r // 4]`. The default lists contain Cores 0–19 on each Device. Deployment uses the same ordered Core list for SRAM binding, task placement and Group members. The six HC phases prepare and publish local statistics, reduce statistics, gather statistics and normalize, project and publish local QA partials, reduce QA, and gather QA and finalize. Each PE publishes its own 320 QA columns. Standalone HC uses one grouped submission per phase. MLA Prolog submits all six phases together with the other native tasks. A Device Group barrier makes the normalized shards visible to the hidden gather, which runs alongside QA projection on separate Cores. The next barrier joins both branches before QA reduction.

[Native arena layout](../../operators/hc_qa/kernels/orchestration/layout.py) · [Native deployment](../../operators/hc_qa/kernels/orchestration/deploy.py)

## Source SRAM writes and handoff

The table below lists wse-kernel-lib offsets for the default standalone case; composed or prebound inputs follow bindings exported by deployment. Offsets start at each Core's SRAM base. Fields have the same intra-Core offsets on the physical Cores corresponding to logical blocks 0–79, with valid data in row-major order.

| Field | Per-Core shape and type | Starting byte offset | Bytes | Subsequent reads |
| ----- | ----------------------- | -------------------: | ----: | ---------------- |
| x | BF16 `[8,4,64]` | 0x1080 | 4096 | D80,hc_ffn |
| y | BF16 `[8,64]` | 0x1d500 | 1024 | D81 |
| norm | BF16 `[8,64]` | 0x1d900 | 1024 | D82 uses the corresponding BF16 Tile |
| statistics | FP32 `[8,32]` | 0x23280 | 1024 | Statistics reduction,D81,coefficient finalization |
| packed | FP32 `[8,1280]` | 0x23680 | 40960 | D84,QA finalization |
| q | E4M3FN `[8,64]` | 0x1dd00 | 512 | D83 uses the corresponding Cube panel |
| qscale | E8M0 `[8,2]` | 0x1df00 | 16 | D83 uses the corresponding Cube panel |
| coefficients | FP32 `[8,24]` | 0x22f80 | 768 | hc_ffn reads the local copy |
| qa | BF16 `[8,1280]` | 0x1df80 | 20480 | qa_norm selects one complete row from each source Core and computes RMSNorm |

The complete layer directly binds HC norm, residuals and coefficients. QA source Cores directly produce K128 codes and four scales; Indexer consumes them at the producer Cores' actual addresses. [QA shards](../qa_norm/tensor-shapes.md) · [FFN residual reads](../hc_ffn/tensor-shapes.md)

## Standalone cases

`sharded` validates numerical results on 80 Cores with fixed inputs. `boundary` adds zero rows, MX32 rounding and scale boundaries, and effective K columns on the last Core. Both cases check `y`, `norm`, `coefficients` and `qa`, recompute `q` and `qscale` from the independent CPU reference's BF16 `norm`, and compare them byte for byte. Observed views of codes and scales use U8; `cube_a` and `cube_as` are exported as U8 `[1,17408]` and `[1,32]`, respectively, to check valid activations and K128 padding.
