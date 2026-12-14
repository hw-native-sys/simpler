# Standard named K postprocess case

The default `signed_permuted` case launches one logical block with four PEs on the caller's explicit physical owner. Additional resident cores stay idle. Configuration requires `blocks=1`, `owners=[owner]` and four threads; this is not K SUM8 or a projection/reduction acceptance.

| Logical tensor | Shape | Dtype / storage | Owner |
| -------------- | ----- | --------------- | ----- |
| reduced | 3×128 | FP32, complete host input rows | selected owner |
| gamma | 128 | BF16 bits | selected owner |
| sine, cosine | 3×64 | FP32, adjacent even/odd RoPE lanes | selected owner |
| ht | 128×128 | BF16, explicit H transpose / B-major matrix | selected owner |
| rope, output | 3×128 | BF16 | selected owner |
| norm | 3×128 | BF16, only named/exported with diagnostics=true | selected owner |
| cube | 3×128 | FP32, Hadamard result only with diagnostics=true | selected owner |
| records | 3×68 | 64B packed FP4 + 4B E8M0 scales per row | selected owner |
| payload | 3×64 | two FP4 E2M1 codes per byte, low nibble first | selected owner |
| scales | 3×4 | E8M0, one group32 scale per byte | selected owner |

No FP8 payload is produced by K: FP4 payload and E8M0 scale are independently compared as bytes. The named output batch dimension is one owner. Host fixtures and mathematical reference live in `golden.py`; deployment only packs these logical tensors and allocates device memory.

The default build is `k_postprocess="single_pe_sram"`. PE0 owns all 128 Norm/RoPE channels in four M32 BF16 tiles (physical 32×2, valid 32×1, 128B allocation each). Reduced FP32 input is rounded to BF16, decoded, squared and reduced with five adjacent FP32 levels per quarter, followed by `(s0+s1)+(s2+s3)`. No GMOV is used. The tree order remains distinct from sequential TROWSUM; [pto-spec #438](https://github.com/PTO-ISA/pto-spec/issues/438) is pending.

Norm stays in Local tiles through BF16 rounding and RoPE. PE0 applies the adjacent even/odd rotations to the final 64 channels with separate FP32 multiply/add/subtract operations and BF16 rounding. Norm/Cube exports require diagnostics; production never reloads Norm snapshots.

To use the locked platform without private gfrun patches, PE0 stores four disjoint 64B RoPE quarters into the existing contiguous 256B SRAM row. All four PEs meet at `block.sync()` before the existing Shared `TLOAD` reads `[1,128]`. This costs 256B write plus 256B logical read per token; it deliberately retains the SRAM bridge. The four PEs then execute the original single K128 Shared Hadamard, each owning 32 output channels. The I11 BF16 quantization bridge remains another 64B write + 64B read per PE (512B/token). SRAM capacities, launch ABI and record layout are unchanged.

The independent entry retains three static block synchronization sites: startup, per-row RoPE publication, and record unpack. Three rows execute five waits per PE. The per-row wait also joins prior-row Hadamard consumers before the Shared input IDs are reused; the last row is joined by the caller/Runtime. Startup initialization is retained pending separate I17 analysis. Shared TMATMUL still requires all four PEs. `k_postprocess="four_pe"` selects the historical GMOV implementation for explicit comparison, with two GMOVs per row; it is no longer the default.

The component-only optional FP32 norm_sum export repeats the full sum in every PE lane and is checked directly against the independent tree. Its guarded buffer and deliberate actual-output corruption check prevent BF16 rounding from masking a sequential-fold regression; it does not add a production WSE ABI/output.

## Deferred direct Shared publication

The earlier `single_pe_shared` experiment required a private gfrun correction for [#1330](https://github.com/LinxISA/SuperScalarModel/issues/1330), so it is archived in Git history rather than exposed as a supported build option. The current SRAM route uses existing TSTORE/Shared TLOAD capabilities; it needs no platform, model or compiler patch. Direct CUBE-to-Shared-ND TMOV remains future work after upstream support. No performance improvement is claimed from the functional workaround.

## Eight-core pipeline cases

The named `pipeline` and `pipeline_cann` cases run real WK→SUM8→K, using eight resident blocks and four PEs per block. Build with `--cores 8 --blocks 8`; the `run_wse.py k --case pipeline` wrapper selects this block count. Inputs are deterministic seed119: BF16 X[8,512], WK[128,512], gamma[128], FP32 trig[8,64], and non-symmetric signed/permuted H.T[128,128]. Ordered members default to [7,6,5,4,3,2,1,0], postprocess owner3; configuration may override these. Rank selects consecutive K64 columns, independently of physical core ID.

The independent reference computes each K64 FP32 partial, accumulates eight partials in rank order, then applies the existing Norm/RoPE/Hadamard/quantization reference. Observed owner tensors are `k_pipeline_partial` FP32[8,128], `k_pipeline_rope` and `k_pipeline_output` BF16[8,128], and `k_pipeline_records` uint8[8,68]. Outputs initialize to zero; no expected result is injected. `pipeline_cann` selects quant mode1. This isolates the actual SUM-column→PE0 full-row publication boundary without requiring a full LI/L20 run.

With an index cache binding, the result core's four PEs each publish 16 code bytes and one E8M0 scale byte per row to every cache owner. The split and combined layouts use separate 128-row page tables. Each 544 B combined block contains 512 B of codes followed by 32 B of scales. The standalone pipeline can also return the 68 B records alone. The pipeline descriptor is 144 B.

`key_midpoints` checks FP4 midpoint and adjacent BF16 values, signed values, and the E8M0 scales at the K output. The [C1 writeback case](../c1_cache_writeback/tensor-shapes.md) checks page placement and immediate device reads.
