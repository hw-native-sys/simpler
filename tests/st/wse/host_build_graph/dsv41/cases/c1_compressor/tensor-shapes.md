# c1_compressor tensor contract

The source contract is kernel-lib `905c503cf3446ca451de3b11add676dc61c4757e`,
`examples/dsv41/operators/c1_compressor/{application.py,golden.py,tensor-shapes.md}`.
The native target uses four Devices with 30 Cores and four PEs per Core.

| Field | Logical shape / dtype | Native ownership and storage |
| --- | --- | --- |
| X | `[8,5120]` BF16 | 80 logical ranks, K64 per Core: `[8,64]` |
| Wkv | `[512,5120]` BF16 | K64 per rank, packed `[64,512]`; PE owns N128 and eight N16 matrix blocks |
| Partial | `[8,512]` FP32 per rank | Rank-ordered N32 reduction; logical ranks0–7 retain their corresponding complete FP32 row |
| Gamma | `[512]` FP32 | Same source values on result-row owners; four PE column stripes |
| Query source | `[8,128,17]` U8 logical | Shard s at rank `s%80`, slot `s//80`; each Core reserves two `[8,17]` slots |
| Latent output | `[8,512]` BF16 per rank | Four PEs normalize the owned row, then all80 ranks gather complete replicas |
| Query gather | `[8,2176]` U8 per rank | All80 ranks hold exact complete Q; each PE gathers two token rows |
| Latent observed | `[8,1,512]` FP32 | One row from each logical rank0–7 |

Default physical placement is `Device=r%4`, `Core=r//4`, twenty ranks on each
Device. The source `permuted_two_batches` mapping remains physical owner
`(11+29*r)%120`, mapped to `Device=owner//30`, `Core=owner%30`, with counts
21/20/19/20. The logical K64 partition and rank reduction order are unchanged.

Projection, ordered reduction, result-row collection/RMSNorm publication and
Q/latent collection are four explicit native phases. All four Devices submit
ready work together in each phase. Host completion supplies cross-Device
readiness and consumption boundaries; no Device-local Group is used as a
cross-Device barrier. Common transport encapsulates shared-GM publication,
result addressing and PTO TLOAD/TSTORE. No cross-Device SRAM DMA is assumed.

Each batch has an independent 131072-byte SRAM arena per Core and an independent
common publication region. Batch1 cannot overwrite batch0 observed outputs.
The private offset contract is in the operator's `kernels/orchestration/layout.h`
and `layout.py`. The source main-cache mathematics remains compiled but is not
part of these three standalone cases or their current native production binding.
