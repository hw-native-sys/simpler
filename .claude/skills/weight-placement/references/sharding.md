# Sharding and physical ownership

Use the graph convention explicitly. For Y = X Wᵀ with W[N,K], N indexes outputs and K inputs. Choose against per-owner capacity, local input availability, packing and the next consumer.

| Choice | Local operand and downstream effect |
| ------ | ----------------------------------- |
| Replicate | Complete small vectors at each reader. Charge each copy. |
| N split | Each owner reads its required K extent and produces distinct output channels. Account for any input broadcast. |
| K split | Owners reuse local input segments and produce partial sums. State reduction group, output owners, precision and rounding. |
| 2D tiles | Partition both axes. Identify row broadcasts, column reductions and replicated inputs. |
| Heads, groups or experts | Partition within explicit owner lists. Account for grouped sharing, dispatch, uneven routes and the combine path. |

For ordered owners O and tile unit u, when u divides extent n, rank j holds [u floor(j(n/u)/|O|), u floor((j+1)(n/u)/|O|)). Explain the tail and every rank that receives no elements. If n is not divisible by u, explicitly handle the final valid interval and its physical padding. Never derive rank by sorting physical Core IDs.

For adjacent projections, test matching the first N split to the second K split. For example, eight groups of eight owners projecting 1024 channels per group give 128 local channels. Rank j in group g owns local rows starting at 128j and global input columns starting at 1024g + 128j. Quantization groups must still align. The second projection reduces partial results.

Distinguish storage owner, reader, producer and reduction owner. A Core with no newly stored bytes can participate in a reduction. State communication volume using actual batch, dtype, destinations and collective semantics. Flag unknown bandwidth and contention. Compare plausible alternatives using the same units.

## Explain the choice at the call site

Write the step reason in terms of the actual consumer. Identify which ranks read each input band, where partial results go and which owner finishes normalization, residual addition or cache writes. For an uneven cut, connect the boundary to verified tile, rounding, communication or locality constraints. Explain which operands share a slice and why that helps. Keep unsupported motivations explicit as hypotheses. Check nonuniform tails against the per-owner bytes and retain shard order inside each displayed group.
