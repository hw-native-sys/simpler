# Q tensor contract

See the [model tensor shapes](../common/li-frontend-tensor-shapes.md#q) for logical shapes,
physical offsets, padding, guards, precision boundaries, and acceptance scope.

Q uses four PEs per resident core. QR and Q_b task owners and LI receivers are
independently configurable physical cores; the receiver owns final [Q,H,68]
records. Tasks can split token rows, including nonzero row_begin and empty
channel ranges.

## PR12 quant_q_b input

The producer publishes a `qr_source` descriptor with logical codes/scale
shapes, its completed task index and ten shards per token. Each shard carries
its physical owner, token row, first column, 128 E4M3 code bytes and four
group32 E8M0 scale bytes in separate SRAM buffers. Offsets are relative to
that physical owner. A smaller Q consumer gathers the requested token prefix.

Eighty sources form logical `[8,1280]` codes and `[8,40]` scales on each Q_b
receiver. Gather writes directly to the matmul TLOAD source, `destination+64`;
scales land at `destination+64+64*1280`. M64 padding stays code0/scale127.
No extra copy, conversion, quantization task or synchronization is added.
`qb_input_payload`/`qb_input_scale` expose the logical tensors as U8 bytes;
`config['frontend_q_input']` records shape, offsets, receivers and upstream
completion task index. The previous producer Runtime task must complete before
consumption; a single PE store does not establish completion of all fields.

Standalone fixtures now supply prequantized codes/scales using PR12's OCP
E4M3 rule, replacing the former ceil_pow2(max/448) QR rule. Zero/underflow groups
retain producer scale byte0 and zero codes. Historical QR quant helpers remain
component diagnostics; the production entry has no call or stage0 task.
`FrontendPlan.qr_tasks`/`qr_quant` labels remain for legacy fixture placement;
Header.qr_tasks is zero. Caller-provided Q_b weights and downstream arithmetic
are unchanged. Composition callers register the Q/gather exports using available
IDs and pass `kernel_id`/`gather_kernel_id` (standalone defaults 0/1).

The [16-core composition](https://github.com/zhusy54/wse-kernel-lib/blob/905c503cf3446ca451de3b11add676dc61c4757e/examples/dsv41/cases/qa_norm_indexer_q/tensor-shapes.md) runs
the unmodified upstream producer, ten shards for token0 and the Q consumer.
The complete 80-shard/8-token route is checked on Host; full 120-core layer
execution is not claimed.

Pending communication performance check: the pinned public `gather_segments`
splits each 128B payload across four PEs (32B each), and each 4B scale into
one byte per PE. Its `copy_bytes` TileOP fast path requires 128B, so these
particular small segments currently use the platform's scalar byte copy path.
This adapter adds no scalar numerical kernel, but this communication is not
an all-TileOP implementation. Coalescing/PE ownership belongs to a future
public-gather optimization; no bandwidth or performance acceptance is claimed.

QR gather directly builds padded M64 E4M3 input and E8M0 scales (scale offset
64*R). Q_b projection and RoPE share each Cube PE's contiguous 16 token rows;
M16 TPERMUTE swaps FP32 pairs, separate FP32 multiply/add/subtract precedes one
BF16 conversion and final source store. Non-prefix rows use M16 TSHUF. Final
TCVT metadata publishes valid-row bounds: a C++ alias alone cannot narrow the
runtime TSTORE source descriptor. No extra numerical conversion boundary or SRAM copy is added.
The non-prefix-row branch generates `TCI_ROW(begin-row)` controls and applies
one M16 `TSHUF` to move the complete contiguous row interval. Final `TCVT` uses
the actual runtime count `min(end,row+16)-begin`; there is no per-row extraction
loop or volatile bound. Tests exposed the current compiler dropping constant
`B.DIM row=1`, after which `TCVT` inherited 16 valid rows; the earlier per-row
approach also retained compiler-generated PHI `TMOV`. The final interval path
avoids those source patterns. Compiler lowering and valid-shape ISA contract
still require follow-up review; functional checks do not settle those risks.
This description does not claim absence of scalar control instructions.

The next gather directly builds a separate zero-padded [64,128] BF16 block per
query. Hadamard, normalization, BF16 conversion, and group32 FP4 quantization
stay on each Cube PE's contiguous 16 head rows and write final records. H=32
has effective rows on PE0/1. `kernel.cpp` has zero explicit block.sync calls;
no inline assembly or RowMajor Local tiles are introduced. Legacy component
helpers and their M32 quantization remain separate diagnostics.

Both exchange buffers use the enlarged physical-size phase_stride, with 64 B
leading/trailing guards per phase; source fragments retain logical offsets.
All destination padding and guards are checked. Six obsolete scratch ABI
buffers remain unused 128 B reservations: qb_input, projection, rope, had_input,
had_output, normalized. Retired qr_input is also an unused 128B reservation. Sine/cosine are padded [64,64] FP32; sine[8,0] retains
normalization metadata.

Before the PR12 input change, the fused runs passed all four statuses: 8-core Q8 compared 2,859,840 bytes,
16-core full-size Q16 compared 26,306,816 bytes, and the additional 8-core
`remapped_row_q` row-split configuration compared 2,927,936 bytes. Another
8-core case with Q=8, H=17 and row intervals [0,3)/[3,8) compared 11,465,216
bytes, covering a multirow shift and PE1 head tail. Q120/Q128
complete numerical acceptance remains unverified.
