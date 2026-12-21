# Q projection and encoding

Standalone `routes_small` and `q_small` use eight logical Cores.
`routes_default` uses 120 owners on four 30-Core Devices. Each Core runs four
PEs. The default eight query rows follow the 8×15 LI groups: each query owns
three adjacent columns, and stripe rank walks down a column before the next
column. The 120-Core Indexer uses the caller's ordered owner permutation.
Physical owner `o` maps to child and Core `divmod(o, 30)` so Scan can
consume its local packet. Smaller scopes use `(o % 4, o // 4)`.
The selected child indexes the caller's actual Device list.

## QR and projection

Each token has 1,280 prequantized E4M3 codes and 40 E8M0 scales in
the full-size case. The resident QR producer exports ten 128 B code
and 4 B scale slices per token. A standalone Q reader waits once for an
external QR Run before acquiring its SRAM batch. The in-graph QA and
fixture producers use their native dependencies instead.
Host arithmetic inputs are placed directly
in the projected input panel.
Resident inputs and the route fixtures use the same bounded SRAM exchange.
An active receiver holds an ordered table of source and destination
Endpoints. The four PEs divide whole segments, splitting a short list by
byte range. Empty participants join both Group barriers without allocating
a directory. The pure route fixtures execute the four observed exchanges
and have no projection or postprocessing tasks.

The M64 operand starts at `destination + 64`. Scales start at
`destination + 64 + 64 * qr_width`. Padding uses code 0 and scale 127.
A projection task handles 64 output channels. The MX matmul uses K128
panels and keeps the FP32 accumulator across panels. Each PE owns 16 rows.
The second 64 channels of each 128-channel head rotate adjacent pairs
using FP32 sine and cosine. A single BF16 conversion follows RoPE.
A row shuffle handles non-prefix intervals before the bounded store.

## Packets and handoff

The RoPE gather sends each query only to its assigned scan recipients.
Each recipient assembles its zero-padded BF16 `[64,128]` block at the
original token offset. With eight queries, 32 heads and 15 recipients
per query, this moves 983,040 bytes in total. Only the live slices of each
phase are transferred. The two Hadamard column tiles share
one input load. Mode 2 assigns heads `pe, pe+4, ...` and encodes four groups of 32
per head with E2M1 nearest-even rounding. Explicit Hadamard modes 0 and 1
apply the supplied BF16 transform and FP32 scaling before encoding.
Each head occupies 64 code bytes followed by four E8M0 bytes.
After FP4 conversion the producing PE uses `TUNPACK` to select all
four bytes of each word in logical channel order. The even channel
occupies the low nibble. A U8 store writes all 16 bytes of each group
without reading the previous contents. Mode 2 writes one M32 row at
a time. Modes 0 and 1 write up to 16 active M16 rows at a 68-byte pitch.
The store skips inactive rows and leaves all four scale bytes untouched.

Each standalone route owner reserves 64 guard bytes on both sides of its records.
For 32 heads, token `t` starts at `records + 64 + 2176*t`. The default
scan receives one local token on each of 15 Cores. Standalone checks
cover the padded inputs, guards and records.
All roles of one public call share one grouped invocation. The 120-row
Indexer uses Q 130 for projection and postprocessing. Its postprocessing
reads the missing half-heads from their producers. LI uses Q 0 and
exchange 1. The independent route cases expose all ten physical fields,
including unused rows and guards. Their layout is separate from the
compact packet output used by the composed callers.

## Precision checks

`common.frontend_plan.make_q_inputs` and `q_core_count` supply the
standalone plans and owner counts. The example checks every physical
buffer against the seeded reference. Route cases compare those resident
buffers directly. Projection cases check the first receiver of each
token against independently packed FP4 records.
The byte budget is 0.01 per token. Dequantized values use absolute
tolerance 0.01, relative tolerance 1/128 and an error fraction of 0.005.
