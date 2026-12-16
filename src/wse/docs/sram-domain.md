# Same-domain SRAM addressing

The memory domain is determined by the **physical** Device ID divided by four,
independently of the L3 child order. Each L2 context maps all four application
SRAM slots in its domain and its home GM. Sparse startup retains the missing
Device slots. Each Device still executes its configured number of local Cores;
remote regions do not add execution Cores or share Device Group IDs 0–7.

The simulation requires page-aligned Core capacities and runtime reserves for
shared mappings; allocation alignment remains 128 bytes.

In a device-group session, the native backend agrees on numeric addresses under
a file lock and maps the same sparse SRAM backing in every L2. Existing unrelated
mappings are never replaced. An occupied address, incompatible model or missing
backing fails startup. Runtime reserves are private anonymous mappings, inaccessible
on peer slots; sync SRAM remains private to each Device. Auxiliary native contexts
must attach to the same session before using its addresses. Unrelated Workers,
including standalone L2 Workers, have isolated storage.

Select an L2 view, then identify the physical source Device and its local Core:

```python
memory = worker.device_memory(worker_id=1)
source = memory.get_base_addr(deviceid=0, coreid=3) + 128
input_tensor = source.tensor(shapes=(128,), dtype=DataType.FLOAT32)
```

Omitting `deviceid` selects that L2's own Device. Same-domain SRAM views retain
one source identity within their owning Worker. A consumer can receive the original
Tensor and issue PTO `TLOAD` directly from that SRAM address. No payload is copied
to GM or a local input mirror. Cross-domain SRAM queries and dispatches are refused.
This extends PTO addressability; it does **not** extend DMA's supported source domains.
Different domains can use the same numeric address. Source identity and allocation
records are keyed by session and physical Device/Core, never address equality alone.
Task dependencies must still order production, all consumers and buffer reuse.

`memory.alloc_local(cores, shape=..., dtype=..., deviceid=...)` atomically reserves
one 128-byte-aligned allocation per Core and returns bounded `FixedMemoryAddress`
objects in Core order. Views share allocation records, not separate bump cursors.
`memory.bind_input(tensor, shape=..., dtype=..., strides=...)` validates a native
Tensor and returns that same object. It performs no upload or readiness wait.
Bind all existing live input ranges before allocating other storage. Raw window
bindings conservatively protect their ranges until Worker close; allocated inputs
remain reserved until `free_local(addresses)`. Free refuses in-flight consumers,
revokes old identities and permits subsequent reuse with a fresh identity. Raw
window arithmetic remains caller-managed and must not overwrite live inputs.
The program performs any Host encoding and upload explicitly.

The ordinary `wse_sram.json` diagnostic lists execution Cores separately from
`sram_domain_windows`, including each source Device/Core and application extent.
`tests/st/wse/host_build_graph/shared_sram/program.py` compiles and registers the
native graph, prepares its storage and uploads one complete `[8,128]` input per
Device. `register(worker, platform)` returns the native entry handle;
`prepare(worker, inputs)` returns the input/output address binding;
`submit(worker, entry, binding, run_id=..., config=...)` returns a root run handle
without waiting. The caller owns the Worker and waits before reusing a binding
with the next consecutive run ID. The test supplies inputs and checks results.
The C++ orchestration takes views of rows 0–3 and 4–7,
places producers on Core0/Core29 and consumers on Core29, and constructs both
exchange rounds. Python prepares storage and submits the four Device graphs once;
it does not slice computation inputs or submit individual Core tasks.
Explicit local task dependencies and two test-private shared-GM counters order
production, all four consumers and source-buffer reuse. These counters occupy
16 bytes, use release/acquire atomics, and consume no Group IDs. Exchange payload
stays in producer SRAM; the independent GM payload checks are separate.
`test_shared_sram.py` checks all four PEs, repeated runs and native calendar dependencies.
`test_domain_attachment.py` covers sparse slots, native attachment,
address/model conflicts, session isolation and refusal before kernel launch.
