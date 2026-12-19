# a5 — `tensormap_and_ringbuffer` examples

Kernels written against the `@scene_test` framework for the a5 architecture and
the `tensormap_and_ringbuffer` runtime.

The orchestration model is the same as on a2a3 — the orchestration function
runs on the AICPU, TensorMap discovers dependencies from tensor overlap, task
memory comes from ring buffers. That is written up once, under a2a3:
[`examples/a2a3/tensormap_and_ringbuffer/docs/INCORE_ORCHESTRATION_GUIDE.md`](../../a2a3/tensormap_and_ringbuffer/docs/INCORE_ORCHESTRATION_GUIDE.md).

For the `Worker` API underneath the framework, see
[`examples/workers/`](../../workers/README.md).

## Start here

| Example | What it teaches |
| ------- | --------------- |
| [`vector_example/`](vector_example/) | The smallest complete kernel: `f = (a+b+1)*(a+b+2) + (a+b)`. Runs on sim. |
| [`bgemm/`](bgemm/) | Batched tiled matmul `C = A @ B` over a fixed 4×4×4 grid of 64×64 tiles. **One source in `kernels/mix/`, compiled twice** — cube half `TPUSH`es the intermediate into `VEC_FIFO`, vector half `TPOP`s it, so the matmul product never round-trips through GM. Runs on sim. |

## Paged attention

| Example | What it teaches |
| ------- | --------------- |
| [`paged_attention/`](paged_attention/) | Online softmax with mixed AIC/AIV execution, bfloat16, at production scale. Onboard only. |
| [`paged_attention_manual_scope/`](paged_attention_manual_scope/) | The same computation with explicit scope control — all four kernels byte-identical to the baseline's, only the orchestration differs (52 lines of 288). See [`docs/manual-scope.md`](../../../docs/manual-scope.md). Also runs on sim. |
| [`paged_attention_unroll_manual_scope/`](paged_attention_unroll_manual_scope/) | A second implementation, not a patch on the baseline: KV blocks batched into groups of `N_UNROLL`, four tasks per group instead of per block, with the kernels rewritten to match. Onboard only. |

## Local prefetch on a5sim

[`prefetch_async_demo/`](prefetch_async_demo/) and its [HBG counterpart](../host_build_graph/prefetch_async_demo/)
share the same kernel and orchestration. The simulator supplies inert SDMA
scratch. Each block checks the workspace and copies 128 FP32 elements.
On A5 hardware, the Worker provisions its local SDMA workspace at initialization.

## Asynchronous completion and cross-card transfer

These two-die examples register asynchronous transfers with TMR so dependent
tasks and host-side checks can observe the completed data.

These mechanism-focused examples use the scene-test lifecycle. For a complete
direct `Worker` communication-domain walkthrough from construction through
`close()`, see [`examples/workers/l3/allreduce/`](../../workers/l3/allreduce/).

| Example | Mechanism |
| ------- | --------- |
| [`sdma_async_completion_demo/`](sdma_async_completion_demo/) | `send_request_entry(async_ctx, SdmaTget(...))` submits an asynchronous SDMA GET from a peer's window slot and registers completion internally. Enabled by default on a5 onboard; A5 PUT uses a synchronous fallback (see the demo's GET/PUT comparison). |
| [`urma_deferred_completion_demo/`](urma_deferred_completion_demo/) | The same protocol over **URMA** — `kernel_consumer.cpp` is byte-identical to the SDMA demo's, so the transport is the only variable. The two overlays are **mutually exclusive in one build**, so comparing them means rebuilding. |
| [`rdma_deferred_completion_demo/`](rdma_deferred_completion_demo/) | One AIV per rank posts a 256-byte RDMA PUT and GET. After both ranks finish, the host checks each destination against the corresponding peer source. |

The cross-architecture notification-counter and deferred-notify watchdogs live
under [`tests/st/worker/comm_domain/`](../../../tests/st/worker/comm_domain/).

## Running

```bash
# Everything that runs on the simulator
pytest examples/a5/tensormap_and_ringbuffer --platform a5sim

# One example, on hardware
pytest examples/a5/tensormap_and_ringbuffer/bgemm --platform a5 --device 0 --manual include
```

The prefetch example runs only on `a5sim`. To run it directly, use
`pytest examples/a5/tensormap_and_ringbuffer/prefetch_async_demo --platform a5sim`.
For other examples, check the platforms listed in each test's `CASES`.

Wrap hardware runs in `task-submit` on a shared box; see
[`.claude/rules/running-onboard.md`](../../../.claude/rules/running-onboard.md).
Check the box's silicon first — `.claude/skills/onboard-arch-precheck/check.sh a5`
refuses a wrong-arch invocation before any device lock is taken.

## Relationship to `examples/a2a3/`

Several examples have an [A2/A3 counterpart](../../a2a3/tensormap_and_ringbuffer/),
including `prefetch_async_demo` and `sdma_async_completion_demo`. When changing
one, check whether its sibling needs the same change.

`qwen3_14b_decode/` is an **a5 port in progress** (a2a3 source → a5). It
compiles and runs on a5 after the a2a3→a5 kernel diffs
(dropped `pipe_barrier(PIPE_V/MTE1/FIX)` that
a5's `pipe_barrier` rejects, AIC Left-tile `RowMajor`→`ColMajor` fractal,
`ring_dep_pool=65536`), but the fused-attention extern still deadlocks at its
in-kernel `SyncAll` — see the example's README "Status" and the open question
of whether simpler's a5 runtime wires FFTS/intra-block sync for `SyncAll`-based
MIX tasks. `spmd_multiblock_mix` is the working a5 MIX-SPMD reference (it
avoids `SyncAll`).
