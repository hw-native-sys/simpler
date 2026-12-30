# c1_cache_writeback

One single-Device invocation composes K60 compression, K132 projection and K62 writeback with a real probe.
The 80 compression Cores use Group 3. Each of eight row owners supplies one complete normalized
row. Eight K receivers on the Device own the final 8-row prefixes and 120 zero tail rows.
Logical K owner 3 uses physical Core 11, shared with replica 44. Group 4 covers the full
120-Core cache publication and immediate read. The second K projection waits for the previous
probe to finish. Both sets of K inputs, source rows, records and probe results remain live through
the final Host check. The case compares the unrotated BF16 rows, all eight gathered K operands including 120 zero rows each, and every published record against the independent CPU reference.

| Output | Local shape | Owners |
| ------ | ----------- | ------ |
| `normalized_*` | [1, 1024] u8 | First eight row owners |
| `k_input_*` | [128, 64] BF16 | Eight split-K owners in logical block order |
| `records_*` | [8, 68] u8 | Logical K owner 3 |
| `latest_*` | [16, 68] u8 | Logical reader 114, one split and one combined record per target |
| `compressed_pool` | [384, 320] u8 | Device GM |
| `split_k`, `split_s` | [384, 64], [384, 4] u8 | Cache owners 2, 5, 18, 26, 44, 65, 89, 110 |
| `combined_k` | [48, 544] u8 | Same cache owners |

`single_page` starts at logical position 8. `cross_page` writes eight rows starting at 125. `cross_page_two_batches` also appends eight rows at 133 to the same allocations. Three different page permutations map logical positions to the main, split and combined caches. After each K task, a device gather reads the last new record from both layouts on every target. All published bytes and untouched cache bytes are compared exactly.

`key_midpoints` starts at logical position 8. Its compressor emits unit latent
rows, and the connected K projection supplies FP4 midpoint, neighboring BF16,
and signed-zero inputs. The case checks both packed cache layouts, the scale
bytes, and the immediate reads from all replicas.
