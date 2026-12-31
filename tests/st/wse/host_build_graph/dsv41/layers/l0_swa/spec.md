# L0 and L1 sliding-window attention

The layer runs eight tokens, 64 attention heads, hidden width 5120 and four
expert slots. One L2 Worker owns a single Device. The default deployment
uses 30 physical Cores in each of four regions, with four PEs per Core.

## Independent submission

Call `build(build_dir=..., with_engram=...)` for the selected kernel set.
`deploy(worker, inputs, built=...)` prepares and submits one graph and
waits for local expert results. Read the endpoint tuples in
`binding.outputs` before closing `binding.batch`. The caller owns the
Worker. A failed wait publishes no results. A timeout retries the same Run
and an unconfirmed close keeps the binding and registration on the Worker
until teardown. `reclamation_pending(worker)` identifies these retained
resources. `quarantined(worker)` also covers a lost unregister acknowledgement.
Both states block further SWA preparation and execution on that Worker.
Cleanup preserves the original execution error and never retries an
uncertain unregister.

The short and 128K signatures each use 2026 tensor arguments and zero
scalars. Tensor order is identical for both. Window rows store 512 bytes
of FP8 and 32 bytes of BF16 scales. Each request supplies eight physical
update slots and an 8 by 128 table of visible slots. The 128K test checks
the final 128 positions of lengths 131065 through 131072 modulo 256.

| Slots | Fields |
| ----- | ------ |
| 0–79 | Private read/write windows on the 80 FA receivers |
| 80–199 | Per-Core writable workspaces |
| 200–799 | Compact queries, slot storage, masks, HC frames, QA packets, Q/KV, window shards, hidden and QR |
| 800–1263 | WO pack, local and reduction storage, attention, HC post, XFFN and coefficients |
| 1264–1519 | Input residual, pre-mix and rotation |
| 1520–1639 | Per-Core read-only model weights and constants |
| 1640–1769 | Gate requests, external rows, selection, pair, dispatch and expert results |
| 1770–2025 | Sixteen attention outputs, 80 metadata records, 80 masks and 80 INT32 position vectors |

Each Core packs nonempty model and workspace segments in MLA, attention,
WO/HC, expert and optional Engram order with 128-byte alignment.
K201 feeds K229 and K1 independently. K134 waits for K216 and K221.
The two halves each split 128 positions into 26, 26, 26, 25 and 25.
K26 reads FA roots in token and half order. K234 still reads the residual
and coefficients from the original front-end ranks. The standalone groups
are 2, 4 and 7 for MLA, 1 for attention, 0 for WO input, 5 for projection,
6 for HC, 3 for Gate scores and 4 for dispatch and experts.

The `with_engram` request selects L1 and appends 104 input tensors.
[Engram](../../operators/engram/spec.md) runs K104 before K201. It writes
4096 bytes of BF16 residual per dense owner in the HC frame. Both K201
and K234 read the published value. The observed `engram_y` shape is
[80,8,256]. The original per-owner tolerances are 0.002 absolute, 0.016
relative and 0.008 maximum NRMS. Zero references require an exact match. A fully masked L1 request skips
K104 and returns the original input shards for `engram_y`.

The `remapped_output_stages` request places the first K26 block on Core
119 (swapped with Core 0 in `wo_input`) and stores its 65536-byte workspace
in Core 119's `layer_workspace`. Core 0 receives
its packet in the 347136-byte local WO arena. For this deployment only,
send-only blocks share the K26 and K101 signatures. Rotation is allocated
as UINT8[2048] with the FP32 encoding, and WO attention as UINT8[1024]
with the BF16 encoding. Projection, HC, Gate and
FFN rotate the first 4, 8, 2 and 3 entries of their own Core lists left
by one position, respectively.

## Nested execution

`graph_fields(inputs)` returns request rows, per-stage resource plans,
query and KV placement. The parent supplies pack owners and binds the
graph pool. It connects L0 to the first activation and L1 to the L0
Combine output, including pre-mix. It calls `validate_private_windows`
before submitting any task. The parent supplies the groups for nested
execution and sets `row.engram` for active L1 requests. Fully masked
requests skip the lookup. The parent submits K136 with the packed expert
views and owns the resulting activation until its last
reader. The three transfers from the packed-row owner Core to the K136
receiver Core each carry 1024 bytes.

## Observations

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
python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.golden \
    --cpu-only --case l0_swa --out "$work/l0-cpu"
```

For A5 replay use the pinned cann-recipes-infer checkout
`2239704f489094605cf6db9bf9d5837841754c1c` as the working directory.
Make the Simpler checkout importable and select one visible NPU.
The default backend requires the 544-byte Decode operator. The DSL
backend uses the installed transformer wheel and Recipes extension.

```bash
PYTHONPATH="$SIMPLER_REPO:$PWD" python -m tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.golden \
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
