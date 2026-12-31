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
storage. Workspace is a separate allocation. Each of the following
columns uses ascending physical Core order. Post Blocks instead follow
the ordered active (token, stripe) sequence chosen by Scan.

| Column | Bytes per Core | Direction | Readers or writers |
| ------ | -------------: | --------- | ------------------ |
| Indexer.QB.sine | 4096 | Input | C1 odd ranks |
| Indexer.QB.cosine | 4096 | Input | C1 odd ranks |
| Indexer.Post.angles | 512 | Input | C2 active receivers |
| Indexer.Post.record | 2176 | Existing output | All active receivers |
| Indexer.W.result | 512 | Existing output | W reduction owner |
| Indexer.Post.wrow | 64 | Existing output | Active receivers away from the W owner |

Each column is UINT8 with byte stride one. C2 at start 1 uses 24 slots.
The pinned short placement uses stripe 14 on local columns 26 and 29,
so all eight receivers need a separate weight row and the count becomes
25. C2 at start 1023 or 131064 uses 360 slots. C1 uses 96 at start 8
and 304 with all stripes active. The owner borrows its row from W.result
when it also receives a record.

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
