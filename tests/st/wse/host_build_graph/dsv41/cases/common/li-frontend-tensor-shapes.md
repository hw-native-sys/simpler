# Indexer Q, K and Weights tensor contracts

The [Indexer case](../indexer_qw/tensor-shapes.md) exercises Q and Weights.
The [LI chain](../li_chain/tensor-shapes.md) connects QR, normalized X and
latent producers to the three native operators. Layers use these same
operators with their own placement and live cache bindings.

## Q

The QA normalization entry publishes 80 source shards,
each E4M3[1,128]+E8M0[1,4], forming [8,1280]+[8,40]. Q consumes them directly. See the [input contract](../q/tensor-shapes.md#qr-and-projection)
and [real-producer composition](https://github.com/zhusy54/wse-kernel-lib/blob/7ac79f42060231d9b320d50587ae83337497b235/examples/dsv41/cases/qa_norm_indexer_q/tensor-shapes.md).

Let Q be query_count (1..8), R be qr_width (128 or 1280), H be heads (1..32),
D=128 and N=H*D. `cases/q/golden.py` creates seeded logical inputs. Numerical
references are in `cases/common/golden/q_reference.py`.

| Tensor | Type | Logical / physical format |
| ------ | ---- | ------------------------- |
| QR (fixture) | BF16 | [Q,R]; production Q consumes the upstream quantized fields below |
| Quantized QR | E4M3 + E8M0 | Logical [Q,R] + [Q,R/32]; gather directly produces [64,R] + [64,R/32] |
| Q_b weights | E4M3 + E8M0 | B-major [N,R] + [N,R/32], N64 task panels |
| Projection | FP32 | Logical [Q,N]; M64 Cube result stays on its producing PE in contiguous M16 token rows |
| RoPE output | BF16 | [Q,H,128]; first 64 channels/head pass through, last 64 rotate; direct final source store |
| Sine / cosine | FP32 | Physical [64,64], unused rows zero; sine[8,0] carries normalization metadata |
| Hadamard input | BF16 | [H,128] per query, each query independently padded to [64,128] by direct gather |
| Hadamard matrix | BF16 | Explicit B-major [128,128], no symmetry assumed |
| Hadamard accumulator | FP32 | M64 result remains on producing Cube PE, contiguous M16 head rows |
| Normalized values | BF16 | [H,128], retained in local tiles before group32 quantization |
| Final Q records | bytes | [Q,H,68]: 64 B FP4 E2M1 payload + 4 B E8M0 scales |

The Q_b epilogue keeps 16 token rows per PE. The first 64 channels of
each head pass through unchanged. Adjacent RoPE rotates the remaining 64
in FP32 before BF16 rounding. The default path directly packs each group
of 32 values with MXFP4 RNE. Explicit normalized Hadamard uses a BF16
transpose, FP32 normalization and BF16 rounding before encoding.
The default cache tag is `rope-mxfp4-rne-v1`. An explicit Hadamard tag
includes the SHA-256 of the exact BF16 transpose.

`source`/`destination` have four guarded phases sharing the same `phase_stride`.
Each body starts at `phase*phase_stride+64`; stride is rounded up to 512 B after
adding 128 B guards to the maximum of all logical exchange sizes, QR physical
`64*R+64*R/32` bytes, and `Q*64*128*2` Hadamard bytes. Source bodies retain logical
layout. Destination phase0 payload starts at body offset 0 and scales at
`64*R`; padded payload is zero and padded scales are 127. Destination phase1
places query q at body offset `q*64*128*2`, with unused head rows zero. Gathers
split segments at physical discontinuities. Phases2/3 retain logical routing.
The checker observes all padding and guards. The six scratch ABI slots
`qb_input`, `projection`, `rope`, `had_input`, `had_output`, `normalized` are
unused reserved 128 B buffers.

The Plan describes logical fragments and receivers; deployment binds public
platform segment-gather tasks with physical source IDs and explicit offsets.
All resident cores, including zero-payload receivers, enter each gather. The
other two phases test K input and weights delivery using seeded data; they do
not execute those numerical producers in the Q image.

## K component

The K pipeline projects eight K64 shards to 128 channels on the first
eight Cores of child zero. The ordered FP32 sum feeds BF16 rounding,
RMSNorm with epsilon `1e-20`, and RoPE with BF16-rounded sine and cosine
expanded to FP32. Both K postprocessing paths preserve signed zero in
nearest-even E2M1 encoding, including explicit Hadamard transforms.
K and Q share the transform and quantization basis. L20 supplies eight latent
rows and C2 supplies four. The K entry pads the physical operand while
only valid rows produce 68-byte records. The publisher writes both
layouts on each of eight owners. The [K case](../k/tensor-shapes.md)
also exercises standalone postprocessing on three rows.

## weights80

The numerical pipeline has 80 ordered contributors and a configurable result
owner. Each contributor receives logical BF16 X[8,64] and W[64,32]. X uses the first eight rows of a zero-padded
BF16 [64,64] tile, and W is stored transposed as [32,64]. Each of the four
PEs computes 16 consecutive M rows. PE0 owns the eight valid rows and
stores them directly into the [8,32] FP32 SUM buffer.

PE0 on each member participates in the ordered 80-member SUM. On the
configured output owner it scales by 1/64 and rounds to BF16. Both standalone
cases and the LI handoff use this single [8,32] weights view (512 B).
