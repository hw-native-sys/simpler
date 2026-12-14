# C2 cache writeback cases

| Case | Device validation scope |
| ---- | ----------------------- |
| `single_page` | Pooling from an odd token start, normalization, main KV writeback, and index K writeback |
| `cross_page_two_batches` | Token starts 251 and 259, compressed positions 125–132. The Compressor carries the first batch's state within one task and writes both batches to the main KV cache. K appends each batch to the same index pages |
| `key_midpoints` | K receives an already normalized latent filled with ones, covering exact FP4 midpoints and adjacent BF16 values |

The main pool, split pages, and combined pages use three independently permuted
page tables. Each of eight noncontiguous cache owners holds its own index
pages. The Host independently computes the entire cache and compares the
current batch's records, history, and untouched slots byte for byte. After each
K batch completes, a device Gather immediately reads the batch's last 68 B
record from both layouts on every owner.

| Output | Shape per owner | Dtype |
| ------ | --------------- | ----- |
| `compressed_pool` | `[384,320]` | u8 |
| `split_k`, `split_s` | `[384,64]`, `[384,4]` | u8 |
| `combined_k` | `[48,544]` | u8 |
| `records_<batch>` | `[1,68]`, one copy on each of four row-owning cores | u8 |
| `latest_<batch>` | `[16,68]`, two records per cache owner | u8 |
