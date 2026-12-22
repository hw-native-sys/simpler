# Source tensor contract: wo_input

## Source 120-Core deployment

Each of 16 FA group roots delivers [32,512] for one query. 64 head owners perform inverse rotation and quantization, with two queries per PE; each group of eight heads gathers codes [8,4096] and scales [8,128].

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| Inverse rotation and quantization | 16 group roots deliver O BF16[8,64,512], cos/sin FP32[8,32,2] | Each head owner receives [8,512]; each PE handles two rows, inversely rotates the last 64 channels and quantizes every 32 values along the channel axis | Each head produces U8[8,512] E4M3 codes and U8[8,16] E8M0 scales |
| Grouped gathering | 8 consecutive heads form a group, with 8 groups×8 Cores | Each group gathers eight packets in head order, then arranges them by token,head,channel | Each owner has codes[8,4096], scales[8,128] for its group's WO-A |

`pack_wo_head` starts from the BF16 data delivered by 16 FA group roots and performs inverse rotation using the same cos/sin table as Q/K. The last 64 channels are rounded to BF16 in the Tile and immediately undergo MX32; only the resulting FP8 and E8M0 values enter SRAM. Each head is packed into 4224 B. After the eight-head AllGather, each owner exposes its local codes and scales to `wo_projection`.

Standalone Host preparation places the eight BF16 rows directly on each head owner. A resident source uses the shared row gather from 16 ordered roots or one complete SRAM tensor. Each Core reuses a local FP32 rotation replica when present. Preparation initializes only missing tables when the Host values are available. For a resident-only table on another Core, four PEs each copy 512 bytes through the shared exchange primitive into the future codes area. A Block barrier precedes rotation, and the packet barrier protects that scratch through its last read.

The packed control at scalar 7 contains a 16-bit rotation transfer mask.
Bit 16 selects a Device-local packet Group when all sixteen attention
roots have completed a shared publication barrier and every rotation is
local. The eight packet sources for each head group belong to its Device.
Other launches keep their original 64-owner readiness Group.

Each active Core reserves 46,208 bytes for heads, packet, codes and scales, plus 2,048 bytes only for a missing table supplied by the Host. The 14 inactive Cores per Device reserve no WO-input frame.

`fixed_batch` aligns with Recipes BF16 angle inputs. The Host reads D96 cos and inverse-rotation sin, restores sin to the forward coefficient, rounds both to BF16 using round-to-nearest-even, then expands them to FP32 and distributes them interleaved as `[token, pair, (cos, sin)]`. L0, L2, L3, L20, L24 and L25 round forward coefficients to BF16 during Q/KV projection deployment; WO directly reuses this FP32-stored table for inverse rotation. The six layers' CPU Golden also computes Q, KV and WO from the same forward logical inputs.

RoPE and MX32 pass each group of 32 channels in the same M32 column layout, with one valid element per row. The FP32, BF16 and FP8 physical shapes are `32×1`, `32×2` and `32×4`, respectively, with effective shape `32×1` in all cases. Inverse rotation exchanges adjacent rows in registers, taking `a*cos + b*sin` for even rows and `b*cos - a*sin` for odd rows. Each group writes only 32 B of codes and 1 B of scales.

`fixed_batch` alternates adjacent channel pairs of token 0 between quarter-turn and identity angles. Column 447 of head 0 and the two MX32 groups beginning at columns 448 and 480 check the rotation start, even/odd direction, grouped scales and rounding boundaries. The remaining tokens use D96 angles; the sample also covers zeros, NaN and Inf. Codes and scales from all 64 owners are compared byte for byte with the CPU reference.

The following device final-state views are for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `codes` | `[8, 4096]` | u8 | 0–63 |
| `scales` | `[8, 128]` | u8 | 0–63 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [Deployment](../../operators/wo_input/kernels/orchestration/deploy.py)

## Recipes replay

[The replay](recipes.py) runs inverse RoPE and dynamic MX quantization
from `Attention.attn_post` at cann-recipes-infer revision `2239704f`.
It checks the rotated values and decoded MX values using `PARTIAL_ROPE`
and `MXFP8_DEQUANT`. Only the replay excludes the two MX32 groups with
non-finite inputs. WSE still checks their sentinel bytes exactly.
