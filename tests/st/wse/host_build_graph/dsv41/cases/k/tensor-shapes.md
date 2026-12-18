# K postprocessing and projection

## Standalone postprocessing

The single-Core entry uses four PEs. Each of its three FP32 input rows
has 128 channels. Inputs include BF16 gamma `[128]`, FP32 sine and cosine
`[3,64]` and a BF16 transposed Hadamard matrix `[128,128]`.
The result owner exports BF16 RoPE and transform values, packed records,
payloads and scales. Diagnostics can also expose BF16 Norm and FP32 Cube
results.

Reduced values round to BF16 before squaring in FP32. Each 32-channel
quarter uses five adjacent tree levels. The four sums combine as
`(s0+s1)+(s2+s3)`. RMSNorm uses epsilon `1e-20`. Sine and cosine
round to BF16, then expand to FP32. The last 64 channels rotate adjacent
pairs with separate FP32 operations, then round to BF16.
The default `single_pe_sram` build places Norm and RoPE on PE0.
The `four_pe` build distributes the quarters over four PEs. Each PE
publishes its FP32 partial once using a masked TMOV to a shared M32 tile.
Each PE reads the four partials, forms the XOR-1 pairs and adds the pair
rooted at its XOR-2 neighbor. A Block
barrier publishes each row before the four PEs read their assigned data.

## Eight-Core pipeline

Ordered rank `r` owns K64 columns `[64*r,64*(r+1))` of BF16 X and WK.
All eight ranks use Cores 0–7 on child 0, with a separate Group for each
PE lane. X has 1–8 valid rows padded with zeros to `[128,64]`. WK has
shape `[128,64]`. The projection generates FP32 `[128,128]` partials.
Each lane reduces 32 columns of each live row in increasing rank order
and delivers the reduced rows only to the result owner. A reducer keeps
its own row in place. All eight members participate in the synchronization.
The postprocessing kernel loads each gamma slice once for all live rows.
Mode 2 skips the Hadamard matrix upload.

Resident delivery gathers either 128 bytes per normalized C1 row and
rank or one contiguous live slice per C2 shard. C2 supplies four rows,
so each gather reads 512 of the producer's 1,024 allocated bytes. Each
of the eight `input_k64` observations includes the full zero tail.
External X bindings cover the complete padded tensor. The same segment
gather reads only the live rows from each K64 shard. The destination
allocation supplies the zero-filled tail.

The result owner exports FP32 partials, BF16 RoPE and output views,
and `[rows,68]` U8 records. In Indexer mode 2, output aliases RoPE.
Each PE quantizes its own 32 channels directly with nearest-even FP4.
Modes 0 and 1 apply the explicit Hadamard transform and scale.
All modes encode signed zero and round ties to the even E2M1 code.
An E8M0 exponent of 254 uses the subnormal reciprocal `2^-127`.
Standalone `key_midpoints` checks the tie behavior and adjacent values.
The C2 writeback case separately checks direct RoPE midpoints.

## Cache publication

For cache-bound launches, the final Block barrier joins four record
writers on the result owner. A dependent native transfer fans out each
row's 64 code bytes and four E8M0 bytes to every replica. Each source
interval is read directly by every visible consumer. Only cross-domain
readers need an explicitly granted GM publication.
The split and combined layouts use independent 128-row page maps.
Each combined block stores eight code rows followed by eight scale rows
in 544 bytes. Every destination write completes before consumers read
the new records or a later batch reuses storage.

## Precision checks

Each run first checks every exposed tensor exactly. The five postprocess
or four pipeline observations then share one independent Recipes CPU
check. RoPE, transformed outputs and dequantized records
use absolute tolerance 0.01, relative tolerance 1/128 and a 0.005 error
fraction. Packed records and standalone payloads have separate 0.01
byte budgets. Standalone scales are exact. The pipeline partial uses
absolute and relative tolerances of 0.001 with no failing elements.
