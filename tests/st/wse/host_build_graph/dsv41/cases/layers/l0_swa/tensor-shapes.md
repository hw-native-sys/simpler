# L0 SWA full-layer case

The native case retains batch 8, hidden 5120, 64 attention heads, 384 expert
scores and four complete expert-slot outputs. The selected runtime is the
explicit `tests/st/wse/configs/l25_c1_reuse_30core.json` model, four Devices,
30 Cores per Device, four PEs per Core. The shared default remains 36 Cores.

| Observation | Shape including owners | Dtype | Source logical owners |
| ----------- | ---------------------- | ----- | --------------------- |
| slot0_result .. slot3_result | [1,16,5120] each | decoded BF16 as FP32 | 0,30,60,90 |
| window | [80,256,544] | UINT8 | FA_GROUPS in source geometry |
| selected | [8,1,24] | UINT8 | 0..7 |
| weights | [8,1,6] | FP32 | 0..7 |
| slot0_count .. slot2_count | [24,1,8] each | UINT8 | respective EXPERT_UP members |
| slot3_count | [36,1,8] | UINT8 | shared EXPERT_UP members |
| slot0_map .. slot2_map | [1,16,8] each | UINT8 | respective expert root |
| slot0_index_i .. slot2_index_i, i=0..15 | [1,1,4] each | UINT8 | respective expert root |
| slot0_weight_i .. slot2_weight_i, i=0..15 | [1,1,1] each | FP32 | respective expert root |

Source logical rank and physical Core are separate. MLA hidden and WO projection
use balanced rank mappings. SWA retains token/half/lane geometry. Gate and FFN use
the common balanced expert placement with four logical roots on four Devices.
Each of the five output stages accepts its own [Block placement](../../../README.md).
WO Input reads the 16 attention roots in token/half order. The other stages
look up the producer's actual SRAM views before mapping their own Blocks.
Gate and FFN share the full-die Group across their dispatch and expert phases.
Per-expert communication retains its logical rank order.

The basic layer prepares one SRAM binding for MLA, SWA, WO input, WO projection,
HC FFN, Gate and FFN. The native graph joins the independent Query and
updated Window branches at SWA. The public `input_window` and `output_ffn`
functions let other layers run their own attention between these stages.
By default the case observes four complete slots without combine. Explicit
publication uses the existing independent FFN combine interface and requires
real remote expert outputs. No intermediate payload is reconstructed on Host.

Initial operands come from original deterministic seed generators. Set
`DSV41_FIXTURES` to an external input cache. The test runner writes builds,
profiles, captures and evidence only to its externally supplied work directory.

## L1 `with_engram`

The `with_engram` case selects L1. [Engram](../../engram/tensor-shapes.md)
runs K104 on the same 80 dense HC owners as K201. Its 4 Tasks and
80 Blocks are part of the layer's only Run. All four Devices have an
explicit K104 to K201 dependency. Each K104 Block writes the actual HC
residual slot in the enclosing layer batch. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA receives the Engram output and HC FFN reuses the local
residual in the HC frame. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. Owners with an all-zero reference must match exactly. The original `l0_swa` case has no Engram
input or output.

## Basic L0 acceptance

Each invocation uses one Host submission, one NEXT_LEVEL node, four Chip
dispatches and one final wait. Static inputs, weights and peer tables are
initialized in their final SRAM allocations before submission. The runner
decodes actual grouped arguments with the child manifests and checks the
live allocations, branch dependencies and physical ownership. QA and Query
projection stay independent of KV projection and cache preparation through
K20. Both branches may feed Query delivery at K216. An active Engram stage precedes HC QA in
that same invocation. When requested, K136 follows FFN Down in the layer
graph and produces the residual shards for the next layer.

To compare two complete captures, run the following from the repository root.
Keep the case, input, placement, model and ordered Device list identical.
Each basic run records successful Host calls, transfers and per-Core SRAM
high-water marks in `measurement.json` alongside `evidence.json`,
`expected.npz` and the `capture` tree.
Missing evidence is reported as unverified.

```bash
python -m tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts \
  "$BEFORE" "$AFTER" --output "$WORK/comparison"
```

The runner archives the original numerical checks, actual and expected
arrays, intermediate observations, dispatch counts, physical checks and
dependency evidence. The default, reordered Device and remapped stage
cases require all 110 Golden checks to pass.

The changed-input test first replays the unchanged binding without uploads.
It then prepares BF16(x * 0.875 + 0.0625) at the same input addresses and
reuses the registered callable. The runner checks all 110 arrays against
a fresh Worker exactly. Both executions report their independent Golden
results. Four expert slot results on this perturbation have known pointwise
discrepancies. The test bounds them by their original counts and NRMS,
and requires all other checks to pass.

## Precision and standalone replay

The CPU reference runs the pre-attention and pre-FFN RMSNorm
with epsilon `1e-20`. The mHC mixing epsilon is `1e-6`. The five SWA
lanes share one 128-key tile peak including the sink. Local routed rows
use round-up MX scales. The remote requests carry prequantized rows,
and the shared slot uses OCP. Gate and Up round to BF16 before SwiGLU.

WSE checks and Recipes replay use the same CPU reference. The SWA
layers compute attention mHC coefficients from the dense HF32 weights
and the four input streams. The reference uses the FP32 coefficients
from HcPreV2 directly in HC FFN after WO. The 80 K64 partitions used
by the WSE kernel do not determine the reference reduction order.
L1 applies Engram once before this projection.

Run each case with its own fresh output directory. The CPU mode records
the input and output digests and the stage tensors without a device.

```bash
export DSV41_FIXTURES="$work/fixtures"
python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.recipes \
    --cpu-only --case l0_swa --out "$work/l0-cpu"
```

For A5 replay use the pinned cann-recipes-infer checkout
`2239704f489094605cf6db9bf9d5837841754c1c` as the working directory.
Make the Simpler checkout importable and select one visible NPU.
The default backend requires the 544-byte Decode operator. The DSL
backend uses the installed transformer wheel and Recipes extension.

```bash
PYTHONPATH="$SIMPLER_REPO:$PWD" python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.recipes \
    --case with_engram --out "$work/l1-a5" --swa-backend dsl-wheel \
    --custom-ops-library "$CUSTOM_OPS_LIBRARY" --compat-unused-indexer-imports
```

Both modes accept `l0_swa` and `with_engram`. CPU-only mode records
`passed: null`. For a completed A5 replay, every entry in the `results`
section of `report.json` must pass for exit status 0. A failed comparison
returns 1. These checks cover the window, routing IDs and weights, slot
counts and maps, dispatch rows, codes and scales, expert outputs and
the optional Engram output. Each active expert row has its own budget.
The host derives slot counts, maps, indices and row weights from the
device Top-K and fixed external requests. The A5 result contains compact
expert rows. The WSE check also observes the full physical slot buffers.

The `stages` and `wse_diagnostic` sections are diagnostic only. In
particular, the query and KV projection checks and the errors reported
for mHC, RMSNorm, SWA and WO help locate the first difference. A tensor
also listed in `results` contributes through its `results` check.

`custom_opp_path_set`
records whether `ASCEND_CUSTOM_OPP_PATH` was nonempty at startup.
CANN versions come from package manifests and do not identify which
operator implementations the runtime loaded.

### Scope of the comparison

The WSE check compares the deployed layer with the CPU reference through
the four local expert slots. The A5 replay independently checks that same
boundary and the dispatch rows, codes and scales. Neither check covers
cross-rank combine or the next layer's hidden state.

A successful WSE check does not imply CANN agreement. With the pinned
fixtures, A5 replay still fails on the L0 shared expert and on L1 dispatch
codes, scales and expert outputs. Keep these failures visible. To isolate
an upstream difference, compare the quantized inputs and scales of each
projection before comparing its BF16 output. Matching the attention
projection alone does not establish shared expert agreement.
