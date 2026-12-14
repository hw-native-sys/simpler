# Source LI frontend tensor and byte contracts

Q, K and weights are independent acceptance entries. They do not constitute an
integrated model layer or a CANN receipt signoff. Python references and seeded
inputs live in this examples directory; model code owns task/ABI/SRAM binding.
All dimensions below are logical unless explicitly marked physical.

## Q

Production QR quantization is reused from PR12 quant_q_b: 80 source owners,
each E4M3[1,128]+E8M0[1,4], form [8,1280]+[8,40]. Q no longer schedules
its own QR quantization task. See the [input contract](../q/tensor-shapes.md#pr12-quant_q_b-input)
and [real-producer composition](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/qa_norm_indexer_q/tensor-shapes.md).

Let Q be query_count (1..8), R be qr_width (128 or 1280), H be heads (1..32),
D=128 and N=H*D. `operators/q/golden.py` creates seeded logical inputs. Numerical
references are in `golden/q_reference.py`.

| Tensor | Type | Logical / physical format |
| ------ | ---- | ------------------------- |
| QR (fixture / historical component only) | BF16 | [Q,R]; production Q consumes the upstream quantized fields below |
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

The fused Q_b epilogue preserves natural Cube ownership: each PE owns 16
contiguous token rows. M16 `TPERMUTE` swaps FP32 even/odd pairs, followed by
separate FP32 multiply/add/subtract and exactly one BF16 RNE conversion before
storing the final RoPE source. Row-split tasks preserve their explicit valid
row range; non-prefix rows are selected with M16 `TSHUF`. Valid-row bounds are
published by the final `TCVT` metadata. Narrowing an ordinary C++ tile alias
does not change the runtime `TSTORE` source valid shape; this bound handling
adds no numerical conversion boundary or SRAM copy. The non-prefix-row path
uses `TCI_ROW(begin-row)` and a single M16 `TSHUF` to shift the complete contiguous
row interval. Final `TCVT` publishes its actual runtime count
`min(end,row+16)-begin`, without per-row extraction or a volatile bound. Testing
found that the current compiler omits constant `B.DIM row=1`, causing `TCVT` to
inherit 16 valid rows; the earlier per-row loop also retained compiler-generated
PHI `TMOV`. The final interval path avoids those source patterns. Compiler
lowering and the valid-shape ISA contract remain follow-up risks, distinct from
functional acceptance. Scalar control instructions are not claimed absent.

Hadamard, FP32 normalization, BF16 RNE, and group32 FP4 quantization remain on
the same producing Cube PE, which directly stores final records. Full H=32
has effective head rows on PE0/1; PE2/3 have padded rows. standalone/mega rules
remain separate modes. The Q kernel has zero explicit `block.sync` calls.
Separate legacy component helpers remain diagnostics, including their M32
quantization path; they do not describe the fused runtime. The fused path adds
neither inline assembly nor RowMajor Local tiles.

`source`/`destination` have four guarded phases sharing the same `phase_stride`.
Each body starts at `phase*phase_stride+64`; stride is rounded up to 512 B after
adding 128 B guards to the maximum of all logical exchange sizes, QR physical
`64*R+64*R/32` bytes, and `Q*64*128*2` Hadamard bytes. Source bodies retain logical
layout. Destination phase0 payload starts at body offset 0 and scales at
`64*R`; padded payload is zero and padded scales are 127. Destination phase1
places query q at body offset `q*64*128*2`, with unused head rows zero. Gathers
split segments at physical discontinuities. Phases2/3 retain logical routing.
The checker observes all padding and guards. The six former scratch ABI slots
`qb_input`, `projection`, `rope`, `had_input`, `had_output`, `normalized` are
unused reserved 128 B buffers.

The Plan describes logical fragments and receivers; deployment binds public
platform segment-gather tasks with physical source IDs and explicit offsets.
All resident cores, including zero-payload receivers, enter each gather. The
other two phases test K input and weights delivery using seeded data; they do
not execute those numerical producers in the Q image.

The fused 8-core Q8 run passed 2,859,840 compared bytes, the 16-core full-size
Q16 run passed 26,306,816 bytes, and the additional 8-core `remapped_row_q`
row-split configuration passed 2,927,936 bytes. An 8-core Q=8/H=17 case with
Q_b row intervals [0,3)/[3,8) passed 11,465,216 bytes, covering a multirow
shift and PE1 head tail. Each has execution, protocol,
application, and overall PASS. Q120/Q128 complete numerical acceptance remains
unverified. No performance conclusion follows from these
functional checks.

## K component

The component uses three rows, Kslice=64 or128, output width128. Its projection
input is physical BF16 [128,Kslice], weights B-major BF16 [128,Kslice], and
projection output FP32 [128,128]. Valid rows and padding are explicit inputs.

The separately supplied `reduced` is FP32 [3,128]. It is rounded to BF16 before
full-row RMSNorm with BF16 gamma[128] and explicit epsilon. Norm and RoPE outputs
are BF16 [3,128]; sine/cosine are FP32 [3,64]. An explicit BF16 H-transpose
[128,128] produces FP32 [3,128], scaled and rounded to BF16. Each final record
is 64 B FP4 E2M1 payload plus four E8M0 scales. All output arrays have guards.

KSUM8 is not connected in this frontend. Passing this component does not prove
that projection partials have been reduced across eight cores. The optional
FP32 cube diagnostic is [3,128], 512 B per token; production disables it. The
remaining BF16 column-to-row quantization bridge writes and reloads 64 B/PE,
512 B total per token, with no additional BF16 rounding.

## weights80

The numerical pipeline has 80 ordered contributors and a configurable result
owner. Each contributor receives logical BF16 X[8,64] and W[64,32]. X uses the first eight rows of a zero-padded
BF16 [64,64] tile, and W is stored transposed as [32,64]. Each of the four
PEs computes 16 consecutive M rows. PE0 owns the eight valid rows and
stores them directly into the [8,32] FP32 SUM buffer.

PE0 on each member participates in the ordered 80-member SUM. On the
configured output owner it scales by 1/64 and rounds to BF16. Both standalone
cases and the LI handoff use this single [8,32] weights view (512 B).
