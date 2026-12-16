# Independent orchestration counters

WSE orchestration allocates counters independently of Device-local Groups.
Counters consume no Group IDs, member tables or leases. A counter counts calls,
not unique PEs or Devices. Its caller defines the contribution and threshold
protocol. The current backend supports one Worker, including Devices in different GM domains. Counter control storage
is independent of application GM and does not extend data address visibility.

```cpp
auto ready = rt_alloc_wse_counter(
    "ready", {.initial_value = 0, .device_ids = {0, 1, 2, 3}});
WseLaunchSpec launch;
launch.placement = {{2, {1, 3}}};
launch.counters = {ready};
rt_submit_wse_task(kernel_id, task, launch);
```

Each participating Device declares the same key, initial value, visible Device
set and timeout. Empty `device_ids` selects the executing Device. Declaration
is idempotent within the submission. All declarations join before launch;
initialization occurs once. Keys identify counters across this Worker submission;
use different keys for private counters on different Devices. Keys are nonempty and at most 128 bytes. The
default wait timeout is 15000 milliseconds; `wait_timeout_ms` selects an explicit
positive budget. The immutable launch image owns its keys and binding tables.

In-core code binds the launch-local slot and uses ordinary counter operations:

```cpp
auto ready = wse::init_counter(args, 0);
pipe_sync();
auto previous = wse::arrive(ready);
auto observed = wse::wait_until(ready, expected);
```

`arrive` atomically increments a 64-bit unsigned value and returns its previous
value. `wait_until` waits for `value >= expected` and returns the observed value.
A zero or already-satisfied threshold returns immediately. The native backend
uses process-shared locking and wakeups for release/acquire visibility. It does
not sleep or yield on the dispatch path. Complete PTO operations before
publication and explicitly wait for outstanding DMA.

Use cumulative thresholds within a submission; do not reset counters from a
kernel. A reusable producer buffer requires both publication readiness and
consumer acknowledgement, for example separate `ready` and `consumed` counters.
A completed readiness wait alone does not establish that consumption finished.
Scheduling must allow producers to execute: a waiter cannot occupy the only PE
on which its pending producer must run.

Bindings belong to the current native invocation. Reinitializing a handle does
not reset the value. A later submission obtains a fresh generation and initial
value; stale bindings reject. Storage survives until all participating runs
drain. Overflow, wait timeout or cancellation fails waiting operations instead
of manufacturing a successful threshold. Timeout checks use a monotonic clock
and recheck the condition under the lock. No peer SRAM mapping or DMA capability
is added by a counter.

## Producer-consumer example

The native scene test lives in `tests/st/wse/host_build_graph/arrive_wait/`:

```text
orchestration.cpp          # Allocates counters and submits two native tasks.
kernels/producer.cpp       # Produces and publishes one whole [8,32] tile per round.
kernels/consumer.cpp       # Reads ready tiles, sums them, and acknowledges consumption.
common/transport.h         # Whole-tile PTO publication and SRAM/GM source selection.
test_producer_consumer.py  # Exact results, routes, reuse, concurrency, and trace checks.
```

One Host submission launches both tasks on each participating Device. The producer
runs on Core 2 / PE 1; the consumer runs on Core 6 / PE 3. Separate Cores allow
both tasks to remain active while either waits. This example contains no layer
or multi-operator composition.

Each producer owns a private `[8,32]` uint32 SRAM tile. In each of three rounds,
it reads its seed, adds `1000 * round` with PTO instructions, stores the tile,
and publishes it to its own shared-GM slot when other Devices participate.
After completing the stores, it calls `arrive(ready)`. Each consumer waits for
`round * device_count`, reads every producer's tile in rank order, and stores
the sum in its own SRAM. It directly `TLOAD`s its Device's producer-Core SRAM;
only other Devices' contributions are loaded from shared GM. The single-Device
case never publishes to GM, whose sentinel remains unchanged.

After completing its output store, each consumer calls `arrive(consumed)`.
Every producer waits for `round * device_count` acknowledgements before reusing
its SRAM tile or GM slot. Counters are cumulative across rounds and fresh on
each submission. At the native task boundary, shared payload arguments use
`add_no_dep`: the explicit counter protocol orders their accesses. A whole-task
producer-to-consumer dependency would deadlock because the producer itself waits
for consumer acknowledgement. The root invocation still declares these buffers
as INOUT for ordering with other invocations.

Four-Device payloads require one shared GM domain, which orchestration checks.
This is a restriction of the sample's data route, not of Worker-wide counters.
Physical Device order is deliberately permuted; ranks are not Device IDs.
The late-consumer case uses a third counter to hold the last consumer until all
other consumers acknowledge. It uses no sleeps or timing assumptions and checks
that producers cannot overwrite data before that final acknowledgement.

Run the single-Device, four-Device and late-consumer cases:

```bash
.venv/bin/python -m pytest tests/st/wse/host_build_graph/arrive_wait/test_producer_consumer.py \
  --platform wsesim --device 0-3 --max-parallel 1 --pto-session-timeout 300
```

Each case performs two submissions, with exact checks of every round's output,
final producer SRAM, published GM and actual load addresses. Bounded route
records distinguish peer-Core SRAM from GM; they are not a full memory capture.
Counter evidence verifies acknowledgements before buffer reuse. Kernel intervals
verify that the two native tasks overlap; no Group barrier is allocated.
The test output includes `producer_consumer_results.json` and a
`counters.perfetto.json` timeline for each submission.

Primitive counter regressions live separately in
`tests/st/wse/host_build_graph/counter/test_counter_primitives.py`, with
`counter_primitives.cpp` and `counter_primitives_orchestration.cpp` under
that directory's `kernels/`.
With `--enable-sync-trace`, dispatch-owned records retain counter key,
generation, value, threshold, kernel and physical Device/Core/PE. The existing
barrier converter renders arrival instants and separate `wait_until` intervals;
missing releases or mismatched kernels invalidate the evidence. These timestamps
measure functional simulation Host elapsed time, not hardware cycles.

The application-managed SRAM-counter tests remain independent in
`tests/st/wse/host_build_graph/counter/test_counter.py`.
