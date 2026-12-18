# L0 SWA full-layer case

The fixed source is kernel-lib `3dcca34cac0e97a68cbc91cf02455c5d02729108`.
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
use balanced rank mappings; SWA retains token/half/lane geometry. Gate and FFN use
the common balanced expert placement with four logical roots on four Devices.
All bindings and ordered group membership follow the same operator contract.

The public outline is `input_window -> SWA -> output_ffn`.
`input_window` invokes MLA, retaining its independent Q and KV branches.
`output_ffn` calls WO input, WO projection, HC FFN, Gate and FFN in source order.
By default the case observes four complete slots without combine. Explicit
publication uses the existing independent FFN combine interface and requires
real remote expert outputs. No intermediate payload is reconstructed on Host.

Initial operands come from original deterministic seed generators. Set
`DSV41_FIXTURES` to an external input cache. The test runner writes builds,
profiles, captures and evidence only to its externally supplied work directory.

## L1 `with_engram`

The `with_engram` case selects L1. [Engram](../../engram/tensor-shapes.md)
uses the 80 dense HC owners. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA and HC FFN both consume the same local residual
addresses. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. The original `l0_swa` case has no Engram
input or output.

## Precision and standalone replay

The single CPU reference runs the pre-attention and pre-FFN RMSNorm
with epsilon `1e-20`. The mHC mixing epsilon is `1e-6`. The five SWA
lanes share one 128-key tile peak including the sink. Local routed rows
use round-up MX scales. The remote requests carry prequantized rows,
and the shared slot uses OCP. Gate and Up round to BF16 before SwiGLU.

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

Both modes accept `l0_swa` and `with_engram`. For A5, inspect
`report.json` and the exit status. Active expert rows are checked
individually and padding must match exactly. The WSE diagnostics in
the report are independent of the A5 verdict.
