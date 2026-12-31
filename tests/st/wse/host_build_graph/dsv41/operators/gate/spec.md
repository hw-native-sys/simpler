# Gate on one Device

## 120-Core deployment

One synchronous Task handles scoring and dispatch. The standalone
`gate_fields_entry` accepts 406 tensors and 15 packed placement words,
followed by ten source words for resident inputs only. The final scalar
encodes `score + 8 * dispatch`. Pass two distinct group IDs in 0 through 7
via `prepare_fields(..., group_ids=(0, 1))`.
The roots are 120 workspaces, 80 model records, 80 Xffn shards, seven
request columns, eight selections, three pair records and 108 dispatch
buffers. For standalone inputs, ranks 0 through 79 score in rank order.
In the default C2 tail the 80 score ranks follow the HC Xffn producers. Each
reads its own 1024-byte shard. Both variants use distinct score and
dispatch groups. Remapping a standalone rank moves its operands together.

Each model record is read-only and contains 49152 bytes of BF16 weights.
The first eight score ranks also read 1536 bytes of FP32 bias. Xffn,
requests, outputs and workspace live outside model storage. The three
routed roots read two, two and one requests respectively. Encoded remote
inputs have separate code and scale tensors on roots zero and one.
A logical request occupies eight bytes in little-endian U32 order.

Each Block has nine Tensor arguments and nine Scalars. Publishing the
three selection replicas for Combine adds one Tensor argument per Block.
The fields vary by role. Ranks with fewer fields receive disjoint slices
of the control words for input transfer, gathers and broadcast. Ranks
with no data role read only these controls. Each dispatch column holds
84616 bytes at capacity 16. Its codes, scales, count and origin rows
begin at offsets 0, 81920, 84480 and 84488.

The 80 score Cores each consume Xffn [8,64] and BF16 weights [64,384].
Four PEs split 384 columns, giving FP32 partial logits [8,384]. After SUM,
eight query roots select six experts each. Score ownership follows HC
across all 120 physical positions. The requested expert rows map dispatch
ranks independently of the score ranks. Host input shards and weights
are initialized directly in consumer SRAM.

Distribution uses a separate rank map. Each of four roots gathers 20 X shards
of 1024 bytes and exchanges its 20480-byte result with the other roots.
A root outside its shard set adds a dummy source at position zero.
The first routed root gathers eight selection rows and broadcasts all
384 bytes to the three routed roots. Each routed root reads
its own requests and prequantized external rows, computes the count and
packs the dispatch buffer. This buffer stores codes, scales, count and
origins in that order. Unused routed rows are cleared using the actual
count. The shared slot has a fixed permutation of eight local rows. Its
members receive the permutation, count and padding through H2D and
quantize the gathered activations locally. Only routed roots store pairs.
Inactive distribution ranks participate in the barriers. A score owner
without an Up slot still sends its X shard.

For resident HC inputs, the standalone entry takes ten additional words
with eight source Core IDs each. The caller holds the 80 original X
allocations through the Gate Run. Both this entry and the FFN tail assign
local scores first, then place missing shards on free ranks in rank order.
Each source outside the owner set adds a send-only Block in ascending
Core order. Its 1024-byte transfer lands at the end of the score owner's
workspace before the dispatch barrier. Only the 120 owners join that
barrier. The eight selection rows follow the resulting score order.

Standalone execution waits for K238 before reading any result. In
`ffn::orchestrate_experts`, K244 reads the dispatch replicas written by
K238 through tracked tensor views. K244 exchanges missing counts in slot order
from roots 0, 30, 60 and 90 before the Up projection. The transfer starts
at byte 84480 and covers eight count bytes plus 128 origin bytes when
publishing. K136 then consumes the retained selections and packed rows.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Gate partial sums | Xffn BF16[8,5120], W BF16[384,5120] | Score ranks 0–79 each hold [8,64] and K64×384 weights, with N96 per PE across four PEs | SUM 80 FP32[8,384] partial sums; 8 query roots add bias and select Top-6, publishing I32 IDs and FP32 weights, each [1,6] |
| Expert dispatch | 8 rows of local activations, external EP requests, IDs and weights | Roots 0,30,60 construct routed maps at capacity 16. Shared root 90 and its peers use the host's eight-row map | count U64; each slot has input FP8[cap,5120], E8M0[cap,160]; routed roots also store U32[cap,2] source rank/token, I32 choice and FP32 weight, reading only the first count rows |

`fixed_batch` uses the routing and dispatch Golden from Recipes `2239704f` in place. Routing IDs, source rows and quantized payloads are compared exactly; weights use `atol=1e-3, rtol=1e-2`. NPU replay runs from the pinned Recipes checkout.

```bash
PYTHONPATH="$WSE_REPO:$PWD" python -m tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden fixed_batch --out "$RECIPES_OUT" --compat-unused-indexer-imports
```

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.
The `placement` tuple maps 120 logical owners to distinct physical Cores on one Device. The 80 score owners synchronize on their own
Group. The 120 dispatch owners synchronize before and after the roots gather
through the X and selection tables, then again around the expert input exchange.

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

[Physical coordinates, data types and address lookup](../../README.md) · [Deployment](program.py)

Local activations are partitioned into 40 MX32 groups per PE. Each iteration reads 8×32 BF16 values (512 B) from SRAM, generates an independent scale per row in an M16 Tile, and writes 256 B of codes and 8 B of E8M0; each PE performs five iterations in total. Already encoded remote routed payloads are moved directly using the same grouping.

## Draft EP128

Each Draft layer runs K238, K244 and K136 on 80 interleaved hidden owners.
The [Draft binding](../ffn/program.py) uses the same ordered physical
placement for SRAM allocation, Block launches and collective membership.
The standalone root carries ten packed Core ID words and two business scalars,
the local expert ID and request count.

K238 reads the HC FFN output BF16 xffn [8,64], BF16 weights [64,128],
FP32 bias [128] and one optional encoded MX32 request. One PE per Core issues
the FP32 AllReduce of [8,128] logits and the AllGather of xffn. Ranks 0
through 6 perform four-PE radix selection on the complete rows. Bias affects
only the order. The three unbiased scores sum to 1.5 after normalization.
Rank 7 supplies three IDs of -1 and zero weights. AllGatherV distributes
eight 24-byte selections. Each contains three INT32 IDs and three FP32 weights.
The Target Top6 path uses its own larger records.

The local routed expert receives at most one prequantized external request,
then zero to seven local hits. Dispatch stores a UINT64 count and INT32
row map [8] with -1 for nonlocal and PAD rows. Every PE gathers four H64
slices directly into eight 32-element BF16 groups. Ranks 0 through 23 write
upward-rounded MX32 panels for routed rows. Ranks 24 through 59 use OCP MX32
for all seven shared rows in input order. Each panel holds UINT8 [8,5120]
codes and [8,160] scales. The last 20 ranks publish a zero 64-byte empty
panel and participate in all five Block synchronizations.

K238 writes selected, dispatch and packed as separate output views. Its
private read/write workspace holds the collective tables, counters and
intermediates. K244 reads dispatch and packed, and K136 reads selected and
dispatch. The Host checks each layer's selections against the EP returns
after the final wait. See the [FFN handoff](../ffn/spec.md#draft-ep128).

## Resident backbone

In the backbone, the Host supplies the eight shared source rows once in
request order. Gate prepares the local dispatch frames in C++ before
submission. The C1 observation entry retains its readable dispatch rows.
