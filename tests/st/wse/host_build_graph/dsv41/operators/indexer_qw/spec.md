# Indexer query and head weights

An independent invocation takes eight BF16 X rows of width 5120, 32
BF16 weight rows of width 5120, quantized QR codes and scales of shapes
[8,1280] and [8,40], 32 MXFP8 projection heads and FP32 RoPE coefficients.
One submission runs W and QB independently and then Post. All 120 stripes
receive a record and a weight row. A permutation selects the physical sites
in logical owner order. K131 retains its own placement. Replaying a binding
keeps its original panels, QR replicas, notification state and output roots.

In a layer, W follows HC normalization and QB follows K226.
`orchestrate_with_query` submits MLA Query Gather once. The 64 local
Query inputs determine when Gather can run. Post consumes W and QB directly.
The QR allocation stays live through both Query and QB. Scan waits for
Post and the relevant cache publication. L24 consumes the candidate
selection and cache from L20. Neither the projection nor Scan may release
the borrowed fields until the last reader finishes.

## Fields

The caller concatenates W and QB panels in each Core's read-only model
storage. Workspace is a separate allocation. The following byte columns use ascending
physical Core order in standalone layers and the C1 observation graph. Post Blocks instead follow
the ordered active (token, stripe) sequence chosen by Scan.

| Column | Bytes per Core | Direction | Readers or writers |
| ------ | -------------: | --------- | ------------------ |
| Indexer.QB.sine | 4096 | Input | C1 odd ranks |
| Indexer.QB.cosine | 4096 | Input | C1 odd ranks |
| Indexer.Post.angles | 512 | Input | C2 active receivers |
| Indexer.Post.record | 2176 | Single-layer output | All active receivers |
| Indexer.W.result | 512 | Single-layer or C1 observation output | W reduction owner |
| Indexer.Post.wrow | 64 | Single-layer or C1 observation output | Active receivers away from the W owner |

Each column is UINT8 with byte stride one. Single-layer C2 at start 1 uses 24 slots.
The pinned short placement uses stripe 14 on local columns 26 and 29,
so all eight receivers need a separate weight row and the count becomes
25. C2 at start 1023 or 131064 uses 360 slots. C1 uses 96 at start 8
and 304 with all stripes active. The owner borrows its row from W.result
when it also receives a record.

## Resident graphs

The layer reserves each active K138 query destination before Post
(K130 or K249) writes it. The backbone also reserves a separate weight
row for each remote receiver. Indexer allocates the K131 reduction
result inside its remaining workspace. Local Scan reads its token's
64-byte slice directly. The C1 observation program supplies external
weight destinations to compare the received rows with the reduction.
The independent QW program exposes both records and weights.

The backbone supplies a single FP32[8,32,2] `Indexer.cs` input on Core 0
per producing layer, with cosine followed by sine. The C++ binder
prepares two padded FP32[16,64] tiles on each odd C1 QR rank or a
pair of FP32[64] vectors on each active C2 Post Core. The backbone
uses direct quantization. The separate Hadamard Post path with
tag 771 supplies its own normalization factor.

Resident budgets include the Scan destinations. A sender-only Core
gets 21 KiB. A receiver with and without W projection gets 54 and
35 KiB respectively for direct C1, or 64 and 44 KiB for C2 or Hadamard.
For the backbone's raw inputs, the C1 odd QR budgets are 62 KiB with
a receiver and 29 KiB otherwise. C2 receivers get 65 or 45 KiB
according to W projection placement.
Each core's private workspace begins on a 128-byte boundary. A short
range fails during binding. Post and Scan share the same targets,
which stay live through the final Scan read.

## Transform

The history basis identifies direct post-RoPE quantization or the exact
BF16 transpose used for normalized Hadamard. C1 checks the basis before
reusing packed history. Fused C2 requires direct quantization.

A fixed Hadamard extends each active Post model panel by 32768 bytes.
A request transpose adds an independent read-only matrix per actual
reader Core. L20 includes the K reader on Core 0. On full coverage that
matrix also feeds Post. The matrix is BF16[128,128] with strides [128,1].
Only the 16 short C1 Post receivers use UINT8[32768] for this request,
with identical little-endian BF16 bytes, 256-byte row pitch and 64-byte
base alignment. Their sender-only peers read UINT8 half-heads in the same
Block slot. The short L20 Core 0 K input remains BF16. Matrix roots live
through all their K and Post reads.
