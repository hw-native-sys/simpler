# Source tensor contract: 80-Core routed, 40-Core shared FFN

R is the actual row count, C is the M8-aligned capacity, D=5120 and F=2304. There are 120 resident Cores, with four PEs per Core; Up still directly reuses the public groups of 24/24/24/36 Cores, matching Gate.

| Tensor | Per-Core routed expert | Per-Core shared expert | dtype and handoff |
| ------ | ---------------------- | ---------------------- | ----------------- |
| Up input codes/scales | [C,5120]/[C,160] | Same | FP8 E4M3/E8M0, K32 scales |
| Gate/Up weights | [5120,96], scales [96,160] | [5120,64], scales [64,160] | Routed FP4/shared FP8, E8M0 scales |
| Projection and activation Tile | M8×N32, FP32 1 KiB per value or residual | Same | Local Cube Tile, without SRAM writes |
| Local H codes/scales | [C,96]/[C,3] | [C,64]/[C,2] | FP8/E8M0, written out for platform gathering |
| Down complete H codes/scales | [C,2304]/[C,72] per expert, three experts per Core | One expert [C,2304]/[C,72] | Separate SRAM buffers, FP8/E8M0 |
| Down weights | [2304,64] per expert, scales [64,72] | [2304,128], scales [128,72] | Routed FP4/shared FP8, E8M0 scales |
| Down compute Tile | M8×N16 per PE | M8×N32 per PE | K128×18, FP32 accumulation, direct conversion to BF16 |
| Down shards | [C,64] per expert | [C,128] | BF16; written out only for final gathering |
| Final expert output | [C,5120] | Same | BF16; roots are 0/30/60/90 |

Down: logical Cores 0–79 each compute three routed experts, while 80–119 compute the shared expert. Within-group column order is determined by `DOWN_GROUPS` in `_down.py`. Each expert group places its output root first and the remaining members in ascending order; the lane determines the contiguous output-column interval. Physical owners can follow the caller's mapping.

H gathering reuses the platform gather_rows. Members are the original ordered Up members followed by Down consumers not already present; non-producers have zero prefix width. The four groups have 80/80/84/44 members and all members receive data; the actual Down consumer counts are 80/80/80/40. Separate expert buffers let the same Core consume three routed experts; gathering preserves the original H column order. Final outputs are also gathered to each group's rank 0 through platform gather_rows, without cross-Core summation.

All four stage synchronizations cover 480 PEs, and observe_sync checks epoch=4. The root Core's four PEs take turns zeroing tail rows with a 1×256 BF16 zero Tile (512B). External observation still retains complete H views on the original first 20 Up Cores of each expert to reuse the existing exact reference; this does not mean Down uses only 20 Cores.

The six named local scenarios and six backbone layers share the [caller-specific projection modes](README.md#gate-and-up-projection). Numerical accuracy thresholds, output shapes of the four experts, dtypes and root Cores remain unchanged.
