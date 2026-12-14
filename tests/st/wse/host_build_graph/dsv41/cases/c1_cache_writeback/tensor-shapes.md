# c1_cache_writeback

The 120-core scenario composes the C1 Compressor and K pipeline. It compares the unrotated BF16 rows with both the CPU reference and the standalone Task 69 applied to the same FP32 projection. That standalone stage only writes its own reference buffers.

| Output | Local shape | Owners |
| ------ | ----------- | ------ |
| `normalized_*`, `baseline_norm_*` | [1, 1024] u8 | First eight row owners |
| `records_*` | [8, 68] u8 | K result core 3 |
| `latest_*` | [16, 68] u8 | Reader core 114, one split and one combined record per target |
| `compressed_pool` | [384, 320] u8 | Bailu |
| `split_k`, `split_s` | [384, 64], [384, 4] u8 | Cache owners 2, 5, 18, 26, 44, 65, 89, 110 |
| `combined_k` | [48, 544] u8 | Same cache owners |

`single_page` starts at logical position 8. `cross_page_two_batches` starts at 125 and appends at 133 to the same allocations. Three different page permutations map logical positions to the main, split and combined caches. After each K task, a device gather reads the last new record from both layouts on every target. All published bytes and untouched cache bytes are compared exactly.
