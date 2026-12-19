# Source tensor contract: gate

## Source 120-Core deployment

Each Core has input Xffn [8,64]. 80 Cores partition K, with 96 columns per PE, generating FP32 logits partial sums [8,384]. After SUM, each of the 8 query roots selects 6 experts and delivers IDs and weights; 4 slot roots organize complete activations by actual token.

The four PEs stage the eight Xffn rows from Host-encoded GM or resident HC
shards before the score Group rendezvous. The same SRAM tile supplies the
partial product and the later root gather. Weight tiles, bias, route requests
and prequantized external rows come directly from GM. Routed roots pack into
their final input buffers and publish them to the other slot members. Roots
clear unused map and pair rows. Routed roots and each shared member clear
their unused input rows. Inactive owners publish empty resident views.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Gate partial sums | Xffn BF16[8,5120], W BF16[384,5120] | Cores 0–79 each hold [8,64] and K64×384 weights, with N96 per PE across four PEs | SUM 80 FP32[8,384] partial sums; 8 query roots add bias and select Top-6, publishing I32 IDs and FP32 weights, each [1,6] |
| Expert dispatch | 8 rows of local activations, external EP requests, IDs and weights | Slot roots 0,30,60,90 construct row maps in this invocation's routing order. The routed capacity is the longest preset row count plus at most 8 locally appended rows, at least 8 rows and rounded up to M8 alignment | count U64; each slot has input FP8[cap,5120], E8M0[cap,160]; routed roots also store U32[cap,2] source rank/token, I32 choice and FP32 weight, reading only the first count rows |

`fixed_batch` uses the routing and dispatch Golden from Recipes `2239704f` in place. Routing IDs, source rows and quantized payloads are compared exactly; weights use `atol=1e-3, rtol=1e-2`. NPU replay runs from the pinned Recipes checkout.

```bash
PYTHONPATH="$WSE_REPO:$PWD" python -m examples.dsv41.operators.gate.recipes fixed_batch --out "$RECIPES_OUT" --compat-unused-indexer-imports
```

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.
The `placement` rows map the logical owners on each Worker child to 30
distinct physical Core IDs. The 80 score owners synchronize on their own
Group. The 120 dispatch owners synchronize before and after the roots gather
from the 91-member directory, then again around the expert input exchange.

| Final-state tensor | Observed shape per owner | dtype | Logical owner |
| ------------------ | ------------------------ | ----- | ------------- |
| `selected` | `[1, 24]` | u8 | 0–7 |
| `weights` | `[1, 6]` | fp32 | 0–7 |
| `slot0_slot_count` | `[1, 8]` | u8 | 0–23 |
| `slot0_expert_input_q` | `[16, 5120]` | u8 | 0–23 |
| `slot0_expert_input_s` | `[16, 160]` | u8 | 0–23 |
| `slot0_map` | `[16, 8]` | u8 | 0 |
| `slot0_index_[i]` | `[1, 4]` | u8 | 0 |
| `slot0_weight_[i]` | `[1, 1]` | fp32 | 0 |
| `slot1_slot_count` | `[1, 8]` | u8 | 30–53 |
| `slot1_expert_input_q` | `[16, 5120]` | u8 | 30–53 |
| `slot1_expert_input_s` | `[16, 160]` | u8 | 30–53 |
| `slot1_map` | `[16, 8]` | u8 | 30 |
| `slot1_index_[i]` | `[1, 4]` | u8 | 30 |
| `slot1_weight_[i]` | `[1, 1]` | fp32 | 30 |
| `slot2_slot_count` | `[1, 8]` | u8 | 60–83 |
| `slot2_expert_input_q` | `[16, 5120]` | u8 | 60–83 |
| `slot2_expert_input_s` | `[16, 160]` | u8 | 60–83 |
| `slot2_map` | `[16, 8]` | u8 | 60 |
| `slot2_index_[i]` | `[1, 4]` | u8 | 60 |
| `slot2_weight_[i]` | `[1, 1]` | fp32 | 60 |
| `slot3_slot_count` | `[1, 8]` | u8 | 24–25,54–55,84–85,90–119 |
| `slot3_expert_input_q` | `[16, 5120]` | u8 | 24–25,54–55,84–85,90–119 |
| `slot3_expert_input_s` | `[16, 160]` | u8 | 24–25,54–55,84–85,90–119 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/gate/kernels/orchestration/deploy.py)

Local activations are partitioned into 40 MX32 groups per PE. Each iteration reads 8×32 BF16 values (512 B) from SRAM, generates an independent scale per row in an M16 Tile, and writes 256 B of codes and 8 B of E8M0; each PE performs five iterations in total. Already encoded remote routed payloads are moved directly using the same grouping.
