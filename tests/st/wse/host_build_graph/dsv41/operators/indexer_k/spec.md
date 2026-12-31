# K postprocessing and projection

## Standalone postprocessing

The single-Core entry uses four PEs. Each of its three FP32 input rows
has 128 channels. Inputs include BF16 gamma `[128]`, FP32 sine and cosine
`[3,64]` and a BF16 transposed Hadamard matrix `[128,128]`.
The result owner exports BF16 RoPE and transform values, packed records,
payloads and scales. All five fields are outputs. Each internal read of
RoPE, transformed data or a record follows its write within this task.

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
L2 places all eight ranks on Cores 0–7 of child 0. Standalone calls
preserve explicit placements or select eight Cores from that child's
thirty Cores using live input and replica traffic. One local Group
covers all 32 PEs in rank and PE order. X has 1–8 valid rows padded with zeros to `[128,64]`. WK has
shape `[128,64]`. The projection generates FP32 `[128,128]` partials.
The owner gathers the eight sets of partials, restores logical rank order
and adds 32 columns per PE in FP32. All eight members participate in the synchronization.
The postprocessing kernel loads each gamma slice once for all live rows.
Mode 2 skips the Hadamard matrix upload.

Resident delivery gathers either 128 bytes per normalized C1 row and
rank or one contiguous live slice per C2 shard. C2 supplies four rows,
so each gather reads 512 of the producer's 1,024 allocated bytes. Each
of the eight `input_k64` observations includes the full zero tail.
K verifies the original C2 publication and its ordered endpoint identities
before uploading metadata. It rechecks the same image before submission
and holds the live prefixes through the final consumer. A replacement
publication requires a new K binding.
A complete external BF16 X tile on the consuming Core supplies the
original 16,384 bytes in place. Every other source must cover the
aligned live prefix of 128 bytes per row. Only this prefix travels
to a local tile, where the binding initializes the zero-filled tail.
The original source spans and the transfer directories retain their
content generation through completion. Replacing either invalidates
the prepared binding. In a composed graph the final
compressor writes four or eight live rows into the K tile itself.
Only the remaining 124 or 120 rows receive a static zero fill.

The result owner exports FP32 partials, BF16 RoPE and output views,
and `[rows,68]` U8 records. In Indexer mode 2, output aliases RoPE.
Each PE quantizes its own 32 channels directly with nearest-even FP4.
Modes 0 and 1 apply the explicit Hadamard transform and scale.
Standalone and C1 preserve signed zero and round ties to even. Fused C2 keeps the smaller magnitude at a tie.
For each row, PE `p` keeps the converted M32 group local and selects
all four bytes of each word with `TUNPACK`. The even channel occupies
the low nibble. One U8 store writes the 16 bytes at record offset
`16*p` without reading old data. The scale has its own store at `64+p`.
An E8M0 exponent of 254 uses the subnormal reciprocal `2^-127`.
Standalone `key_midpoints` checks the tie behavior and adjacent values.
The C2 writeback case separately checks direct RoPE midpoints.

## Cache publication

For cache-bound launches, the owner broadcasts the records after all four PEs
complete their stores. Each replica writes both layouts before K132 completes.
Scan waits for that entire task and the Q Post task. A standalone K with external
cache owners instead delivers each row's 64 code bytes and four E8M0 bytes
through an exchange in the same graph. Each receiver stores both formats from
that load. A direct local input needs no delivery task.

Full K uses 12 tensor arguments and eight scalars per Block. The first four
views identify the workspace, padded X, read-only weights and the broadcast
record. The K.X transfer record spans 16,384 bytes. Each of its
128 rows contains 64 BF16 values in their original order. C1 publishes the
first 1,024 bytes and C2 the first 512 bytes. The rest is initialized to zero.
Standalone delivery and the cache writeback cases use the native BF16 tile.
Both forms read all 128 rows from the same root as the prefix writer.

Eight output views cover exactly the split codes, split scales, grouped
codes and grouped scales. Each pair of runs splits at the next eight-row
boundary when crossed, otherwise at the midpoint. Neither run crosses a
page. The last replica completes its stores before the dependent task starts.

Standalone K has six scalars per Block and uses the same twelve slots for
in-place writeback. Without local replicas it uses four tensors. The fourth
slot is the owner's record output or a peer's communication region.
An optional delivery writes live X rows and an external publication reads
the owner's records through views of those same roots. The weight slice contains 16,384 bytes of WK per Core and
256 bytes of BF16 gamma on the owner. Direct C1 and C2 use no matrix. The C1
Hadamard variant reserves a further 2,048 bytes of owner output. A fixed matrix
adds 32,768 bytes of model data on Core 0. A request matrix uses the same
BF16[128,128] root as Indexer Post on Core 0 when Post runs there.
Fused C2 rejects Hadamard.

Scan reads the same little-endian split page words at byte offsets `4*i` on Cores
0–7. Only C1 Core 6 shares a main page map with the FA reader. These shared maps
are contiguous UINT8 inputs aligned to four bytes. All other main maps and every
combined map use UINT32. Cross-page updates decode each endpoint independently.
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

## Resident backbone

The resident entry grants a 17 KiB UINT8 `K.workspace` on each of Cores 0-7.
C++ takes the first 16,384 bytes as the K projection input and clears
only its padding. Compressor slot 6 publishes a 1,024-byte C1 or 512-byte
C2 prefix of this same view. K reads the full tile in slot 1.
The independent Full layer supplies a zeroed UINT8 `K.X` directly.
The initial C2 append uses fresh local pages and C++-allocated broadcast
records. C1 consumes the supplied split and combined cache histories.

K reads the original FP32 rotation pairs of its own compressor in
logical row order. The backbone grants a separate FP32 workspace
of 4 KiB per Full layer on Core 0. C++ repeats each component twice
and supplies exactly four or eight rows of 64 floats per component.
The query rotations belong to Indexer. Standalone layers and the C1
observation graph retain their explicit sine and cosine inputs.
