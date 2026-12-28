# Source tensor contract: gate

## Source 120-Core deployment

The 80 score Cores each consume Xffn [8,64] and BF16 weights [64,384].
Four PEs split 384 columns, giving FP32 partial logits [8,384]. After SUM,
eight query roots select six experts each. Score ownership follows HC
across all 120 physical positions. The requested expert rows map dispatch
ranks independently of the score ranks. A missing X shard arrives
via a peer transfer before the score barrier. Host input shards and weights
are initialized directly in consumer SRAM.

Distribution uses a separate rank map. All four roots gather 80 X shards.
Three routed roots also gather eight selection rows. Each routed root reads
its own requests and prequantized external rows, computes the count and
packs the dispatch buffer. This buffer stores codes, scales, count and
origins in that order. Unused routed rows are cleared using the actual
count. The shared slot has a fixed permutation of eight local rows. Its
members receive the permutation, count and padding through H2D and
quantize the gathered activations locally. Only routed roots store pairs.
Inactive distribution ranks participate in the barriers.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Gate partial sums | Xffn BF16[8,5120], W BF16[384,5120] | Score ranks 0–79 each hold [8,64] and K64×384 weights, with N96 per PE across four PEs | SUM 80 FP32[8,384] partial sums; 8 query roots add bias and select Top-6, publishing I32 IDs and FP32 weights, each [1,6] |
| Expert dispatch | 8 rows of local activations, external EP requests, IDs and weights | Slot roots 0,30,60,90 construct row maps in this invocation's routing order. The routed capacity is the longest preset row count plus at most 8 locally appended rows, at least 8 rows and rounded up to M8 alignment | count U64; each slot has input FP8[cap,5120], E8M0[cap,160]; routed roots also store U32[cap,2] source rank/token, I32 choice and FP32 weight, reading only the first count rows |

`fixed_batch` uses the routing and dispatch Golden from Recipes `2239704f` in place. Routing IDs, source rows and quantized payloads are compared exactly; weights use `atol=1e-3, rtol=1e-2`. NPU replay runs from the pinned Recipes checkout.

```bash
PYTHONPATH="$WSE_REPO:$PWD" python -m tests.st.wse.host_build_graph.dsv41.cases.gate.recipes fixed_batch --out "$RECIPES_OUT" --compat-unused-indexer-imports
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

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/gate/kernels/orchestration/deploy.py)

Local activations are partitioned into 40 MX32 groups per PE. Each iteration reads 8×32 BF16 values (512 B) from SRAM, generates an independent scale per row in an M16 Tile, and writes 256 B of codes and 8 B of E8M0; each PE performs five iterations in total. Already encoded remote routed payloads are moved directly using the same grouping.

## Draft EP128

Each Draft layer runs K238, K244 and K136 on 80 interleaved hidden owners.
The [binding](../../layers/dspark_swa/moe.py) uses the same ordered physical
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
after the final wait. See the [FFN handoff](../ffn/tensor-shapes.md#draft-ep128).
