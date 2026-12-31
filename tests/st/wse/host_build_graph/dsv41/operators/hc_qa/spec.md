# HC normalization and QA projection

The independent program uses `build` and `prepare`. One submission binds
80 writable frames followed by 80 read-only model records, 80 x shards and
80 pre_mix copies. Each column uses rank order. Rank r runs on local core
floor(r/4) in region r%4 unless the supplied placement maps that owner elsewhere.
The 13 scalar words hold the group, RMS epsilon bits, resident mask and ten
packed core words. The batch owns allocations through wait and readback.
Borrowed operands must remain live until the last reader finishes.

MLA supplies the same four fields through `hc_qa::Fields` and calls
`orchestrate_norm` and `orchestrate_projection` in its graph. Both tasks use
80 blocks of four PEs with synchronous start. Projection depends on Norm.
Hidden delivery can consume Norm without waiting for projection.

## Read-only model storage

Each physical QA core holds a 193920-byte record. K201 takes bytes [0,24704)
as its fourth tensor. FN occupies the first 24576 bytes, followed by 64 BF16
gamma values. K1 takes [24704,193856) as its second tensor. All offsets below
are bytes from the start of this second view.

| Field | Offset | Consumer |
| ----- | -----: | -------- |
| scales | 0 | K1 `write_coefficients` |
| base | 64 | K1 `write_coefficients` |
| WQA panels 0 through 8 | 192 | K1 panel index 9 × PE + panel |
| WSCALE | 147648 | K1 offset 128 × (10 × PE + panel) within the scale field |
| WQA panel 9 | 152768 | K1 offset 4096 × PE within the last field |

Every PE reads ten 4096-byte panels in order. Each panel has 64 valid rows and
64 zero rows. Each scale row ends with two bytes of value 127. The final 64
record bytes are alignment padding. Both weight views end their lifetime
as task inputs at their respective task completion. The model allocation
remains read-only across repeated runs.

## Workspace and handoff

The 215040-byte UINT8 frame is private to one rank. The first 4096 bytes
receive x and the next 128 bytes receive pre_mix when the corresponding
resident mask bit is set. K201 uses alltoallv for remote operands and local
loads and stores for same-core operands. Clear bits read the input views
directly. An active Engram producer may write the first 4096 bytes as the
x input. In that case K201 binds [4096,215040) for writes and [0,4096)
for x reads. K201 measures the table and output offsets from this shorter
view, with its temporary area at 83968. K1 binds [6272,215040) starting at the
statistics, leaving Norm available to independent readers. Its temporary area
starts at 81792 within this view. All blocks use the same dtype in each slot.

K201 synchronizes the 80 ranks before its four PEs clear the local arrival and
target words starting at 71744. A second group barrier publishes the reset before
any input exchange, Gather or Broadcast. K201 and K1 share counters for
41 rounds per launch. HC QA orchestration writes the current placement's
tables and input masks before submitting K201, without reading old frame data.

K201 gathers and broadcasts eight FP32 rows at 6272. The 1024-byte
workspace contains 26 values per 32-float row (832 bytes of statistics)
and six zeros per row. K201 uses slot 25 for Norm at 5248 and publishes
the local CUBE rows at 70592 and scales at 71616. HC QA orchestration
fills the unused half of each 128-byte row with zeros and the two unused
scale bytes per row with 127. It leaves Engram's input prefix untouched.

K1 writes 768 bytes of coefficients at 48832 from slots 0–24 before
reusing the entire 1024-byte statistics buffer for QA. For each of 40
chunks, rank zero gathers all 80 FP32 shards, adds them in ascending rank
order across four PEs and broadcasts the result. K1 then converts the
projection to 20480 bytes of BF16 QA at 49600. The frame remains live
through the last consumers of residual, Norm, QA and coefficients.
Temporary storage occupies 126976 bytes starting at 88064.
The resident MLA graph reserves the frame in its local workspace. K229
reads the exact Norm shard, which remains available for post-Run checks.
The standalone HC QA program retains its named observation views.

## Draft and resident readers

Draft supplies both activations to K201 as resident inputs. Mask 3 keeps
the input transfers and block barrier before normalization. TensorMap
tracks both producers. K1 and K229 each depend on K201. A standalone
normalization publication names its Worker, completion and 80 actual
endpoints. A replacement launch invalidates the preceding publication.
The producer retains the allocation until the final consumer releases it.

The vocabulary head uses K253 on 80 cores followed by K255 on 120.
K253 PE 0 collects statistics before summing in rank order. K255 PE 0
collects hidden shards and the four PEs transpose them for local K2.
