# L0 SWA full-layer case

The fixed source is kernel-lib `7ac79f42060231d9b320d50587ae83337497b235`.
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
publication schedules FFN Down, shared-GM publication and 80-Core Combine
in a single Run. Combine gathers local and foreign inputs before computing the
output. It requires real remote expert outputs. No intermediate payload is reconstructed on Host.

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
