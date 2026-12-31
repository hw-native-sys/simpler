# WO input

One WSEsim Device runs K26 with four PEs per Block. The 64 head
owners span four Regions. Each external sender adds one Block to the
same Task. The independent entry takes 64 I/O frames, 64 workspaces,
64 rotation records and zero, one or sixteen attention roots. A
preloaded frame is INOUT. Its eight U8[1024] row inputs are disjoint
from its output at [8192,41984). In C2 the full U8[41984] frame is
an output and FA provides sixteen U8[32768] roots. Rotation uses
FP32[8,32,2] in default C2 and U8[2048] with identical encoding in
the preloaded case. Each standalone owner reserves 65536 bytes of
workspace. A single
external FA source needs 524288 more bytes on the first pack owner
for the relay before row distribution.
C2 reserves 65536 bytes per K26 owner in layer_workspace.
Its twelve scalars encode the Group, root count, local packet flag,
remote rotation mask and eight packed Core words. Standalone SWA
uses one pack group. Paged attention uses four local groups only when
all rotation records and sixteen FA outputs are resident on the pack
owners. A sender outside that group binds disjoint byte slices of its
own source. In remapped SWA, remapped L2 and the backbone, rotation is an input
U8[2048] with the same FP32 encoding.

Block i owns head 32 × ((i % 16) / 8) + 8 × (i / 16) + i % 8 using
integer division. Each PE handles two of eight tokens. The input is
either preloaded BF16[8,512] per head, BF16[16,32,512] or sixteen
BF16[32,512] roots. Rotation uses FP32[8,32,2] forward coefficients.
The local packet mode requires sixteen local roots and local rotation.
A remote rotation or attention row follows the planned relay and
notification sequence before consumption.

In resident graphs the layer provides the sixteen K134 or K251 result
views from its Workspace. For head `r` and token `t`, K26 slot `3+t`
reads the 1024 bytes at row `r % 32` of the producer's slot 7 on
block `5 * (2*t + r/32)` with integer division. The send plan uses
the physical address of that view, including its parent offset.

Inverse rotation of the last 64 channels rounds to BF16 before MX32
quantization. PE 0 AllGathers eight packets of 4224 bytes in head
order. All four PEs unpack the replicated results. The U8 frame holds
8192 bytes of heads, E4M3 codes at 8192 and E8M0 scales at 40960.
Each owner publishes U8[8,4096] and U8[8,128] to WO projection.
Keep both views live until the projection consumes them. Each workspace
requires layout::REQUIRED aligned to 64 bytes including exchange state.
The leaf takes 11 tensors and 14 scalars.

The standalone fixed batch compares every code and scale byte including
nonfinite sentinels. The external rotation case uses Core 29 and
checks the extra sender. The sender reports eleven contiguous input
slices of the original rotation record. It sends the original 2048
bytes once. Only the main Blocks participate in the pack Group.
